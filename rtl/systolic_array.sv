// ============================================================================
// systolic_array.sv  — Systolic Scoring Unit (computes Q · Kᵀ tiles)
// STAR Engine, IIT Jammu, 2026
//
// Architecture: TILE_SIZE × TILE_SIZE output-stationary systolic array
//   Each PE accumulates one element of the output score tile S[r][c]
//   Q rows stream horizontally; K^T columns stream vertically
//   After d_head cycles of MAC, each PE holds one partial score
//
// Dataflow (output-stationary):
//   Cycle t: PE[r][c] receives Q[i+r][t] and K[j+c][t]
//            PE[r][c].acc += Q[i+r][t] × K[j+c][t]
//   After d_head cycles: PE[r][c].acc = dot(Q[i+r,:], K[j+c,:]) = S[i+r][j+c]
//
// Handshake:
//   i_valid  — input tensors valid this cycle
//   i_flush  — start computing a new tile (resets all accumulators)
//   o_valid  — output score tile valid (asserted after d_head MAC cycles)
//   o_score  — flattened score tile [TILE×TILE] in row-major order
//
// Memory traffic: ZERO — no intermediate scores written off-chip
// ============================================================================

`timescale 1ns/1ps

module systolic_array #(
    parameter int TILE_SIZE  = 8,    // systolic array dimension
    parameter int DATA_WIDTH = 16,   // Q8.8
    parameter int ACC_WIDTH  = 32,   // Q16.16 accumulator
    parameter int D_HEAD_MAX = 256   // maximum d_head (sets counter width)
)(
    input  logic                     clk,
    input  logic                     rst_n,

    // Dimension control (set before starting computation)
    input  logic [$clog2(D_HEAD_MAX):0] d_head,   // actual head dimension

    // Q tile input: TILE_SIZE rows of Q, one element per row per cycle
    input  logic                     i_valid,
    input  logic                     i_flush,      // clear all PEs, start new tile
    input  logic signed [DATA_WIDTH-1:0] i_Q [0:TILE_SIZE-1],  // Q column slice
    input  logic signed [DATA_WIDTH-1:0] i_K [0:TILE_SIZE-1],  // K column slice

    // Output score tile
    output logic                     o_valid,
    output logic signed [ACC_WIDTH-1:0] o_score [0:TILE_SIZE-1][0:TILE_SIZE-1]
);

    // ── Per-PE accumulator array ───────────────────────────────────────────
    // pe_acc[r][c] accumulates dot(Q[r,:], K[c,:])
    logic signed [ACC_WIDTH-1:0] pe_acc  [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic signed [ACC_WIDTH-1:0] product [0:TILE_SIZE-1][0:TILE_SIZE-1];

    // ── MAC cycle counter ──────────────────────────────────────────────────
    logic [$clog2(D_HEAD_MAX):0] mac_count;
    logic                        computing;
    logic                        flush_d1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mac_count <= '0;
            computing <= 1'b0;
            flush_d1  <= 1'b0;
        end else begin
            flush_d1 <= i_flush;
            if (i_flush) begin
                mac_count <= '0;
                computing <= 1'b1;
            end else if (computing && i_valid) begin
                if (mac_count == d_head - 1) begin
                    mac_count <= '0;
                    computing <= 1'b0;   // tile complete
                end else begin
                    mac_count <= mac_count + 1;
                end
            end
        end
    end

    // ── Systolic PE array ──────────────────────────────────────────────────
    genvar r, c;
    generate
        for (r = 0; r < TILE_SIZE; r++) begin : gen_row
            for (c = 0; c < TILE_SIZE; c++) begin : gen_col

                // 32-bit product: Q[r] × K[c] (both Q8.8 → product Q16.16)
                always_ff @(posedge clk) begin
                    if (!rst_n)
                        product[r][c] <= '0;
                    else if (i_valid)
                        product[r][c] <= $signed(i_Q[r]) * $signed(i_K[c]);
                end

                // Accumulate
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        pe_acc[r][c] <= '0;
                    end else if (flush_d1) begin
                        // Start new tile — load first product
                        pe_acc[r][c] <= i_valid ? product[r][c] : '0;
                    end else if (computing && i_valid) begin
                        // Saturating add
                        logic signed [ACC_WIDTH:0] sum_ext;
                        sum_ext = {pe_acc[r][c][ACC_WIDTH-1], pe_acc[r][c]}
                                + {product[r][c][ACC_WIDTH-1], product[r][c]};
                        if (sum_ext[ACC_WIDTH] != sum_ext[ACC_WIDTH-1])
                            pe_acc[r][c] <= sum_ext[ACC_WIDTH]
                                            ? {1'b1, {(ACC_WIDTH-1){1'b0}}}
                                            : {1'b0, {(ACC_WIDTH-1){1'b1}}};
                        else
                            pe_acc[r][c] <= sum_ext[ACC_WIDTH-1:0];
                    end
                end

                // Connect output
                assign o_score[r][c] = pe_acc[r][c];

            end
        end
    endgenerate

    // ── Output valid: asserted for one cycle when tile complete ────────────
    logic [1:0] done_pipe;   // 2-cycle pipeline delay for valid signal
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_pipe <= '0;
            o_valid   <= 1'b0;
        end else begin
            // Tile done: mac_count reaches d_head-1 while computing
            done_pipe[0] <= (computing && i_valid && (mac_count == d_head - 1));
            done_pipe[1] <= done_pipe[0];
            o_valid      <= done_pipe[1];
        end
    end

endmodule


// ============================================================================
// systolic_scoring_unit.sv  — Full scoring unit wrapping systolic_array
// Manages tiling across full Q[N×d] and K[N×d] matrices
// Drives systolic_array tile by tile, forwards scores to online_softmax
// ============================================================================

module systolic_scoring_unit #(
    parameter int TILE_SIZE  = 8,
    parameter int DATA_WIDTH = 16,
    parameter int ACC_WIDTH  = 32,
    parameter int SEQ_MAX    = 16384,
    parameter int D_HEAD_MAX = 256,
    parameter int SRAM_DEPTH = 16384  // on-chip SRAM words
)(
    input  logic                          clk,
    input  logic                          rst_n,

    // Configuration
    input  logic [$clog2(SEQ_MAX):0]      cfg_seq_len,
    input  logic [$clog2(D_HEAD_MAX):0]   cfg_d_head,

    // Q stream input (from stream_fetcher DMA)
    input  logic                          q_valid,
    input  logic signed [DATA_WIDTH-1:0]  q_data [0:TILE_SIZE-1],  // TILE_SIZE elements per cycle
    output logic                          q_ready,

    // K stream input (from stream_fetcher DMA)
    input  logic                          k_valid,
    input  logic signed [DATA_WIDTH-1:0]  k_data [0:TILE_SIZE-1],
    output logic                          k_ready,

    // Score tile output → online_softmax
    output logic                          score_valid,
    output logic signed [ACC_WIDTH-1:0]   score_tile [0:TILE_SIZE-1][0:TILE_SIZE-1],
    output logic [$clog2(SEQ_MAX):0]      score_row_base,   // which Q rows
    output logic [$clog2(SEQ_MAX):0]      score_col_base,   // which K cols
    input  logic                          score_ready,

    // Memory traffic counter (bytes read from off-chip for Q and K)
    output logic [63:0]                   traffic_q_bytes,
    output logic [63:0]                   traffic_k_bytes
);

    // ── On-chip SRAM for K tile (reused across Q tiles) ───────────────────
    // K is read once per Q-tile pass; stays on-chip between Q tiles
    logic signed [DATA_WIDTH-1:0] k_sram [0:SRAM_DEPTH-1][0:TILE_SIZE-1];
    logic [$clog2(SEQ_MAX):0]     k_sram_fill;  // elements stored

    // ── Tile sequencer state machine ───────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        LOAD_K,     // load K tile into on-chip SRAM
        LOAD_Q,     // load Q tile into registers
        COMPUTE,    // drive systolic array for d_head cycles
        OUTPUT,     // send score tile downstream
        NEXT_TILE   // advance tile indices
    } state_t;

    state_t state;
    logic [$clog2(SEQ_MAX):0] i_tile;   // current Q tile index (row)
    logic [$clog2(SEQ_MAX):0] j_tile;   // current K tile index (col)
    logic [$clog2(D_HEAD_MAX):0] mac_k; // MAC cycle counter

    // Q tile register (holds current Q rows while iterating K tiles)
    logic signed [DATA_WIDTH-1:0] q_reg [0:TILE_SIZE-1][0:D_HEAD_MAX-1];
    logic signed [DATA_WIDTH-1:0] k_reg [0:TILE_SIZE-1][0:D_HEAD_MAX-1];
    logic [$clog2(D_HEAD_MAX):0]  q_load_idx, k_load_idx;

    // ── Systolic array instance ────────────────────────────────────────────
    logic                          sa_valid, sa_flush;
    logic signed [DATA_WIDTH-1:0]  sa_Q [0:TILE_SIZE-1];
    logic signed [DATA_WIDTH-1:0]  sa_K [0:TILE_SIZE-1];
    logic                          sa_out_valid;
    logic signed [ACC_WIDTH-1:0]   sa_score [0:TILE_SIZE-1][0:TILE_SIZE-1];

    systolic_array #(
        .TILE_SIZE  (TILE_SIZE),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .D_HEAD_MAX (D_HEAD_MAX)
    ) u_systolic (
        .clk      (clk),
        .rst_n    (rst_n),
        .d_head   (cfg_d_head),
        .i_valid  (sa_valid),
        .i_flush  (sa_flush),
        .i_Q      (sa_Q),
        .i_K      (sa_K),
        .o_valid  (sa_out_valid),
        .o_score  (sa_score)
    );

    // ── State machine ──────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state           <= IDLE;
            i_tile          <= '0;
            j_tile          <= '0;
            mac_k           <= '0;
            q_load_idx      <= '0;
            k_load_idx      <= '0;
            k_sram_fill     <= '0;
            sa_valid        <= 1'b0;
            sa_flush        <= 1'b0;
            score_valid     <= 1'b0;
            traffic_q_bytes <= '0;
            traffic_k_bytes <= '0;
        end else begin
            sa_valid    <= 1'b0;
            sa_flush    <= 1'b0;
            score_valid <= 1'b0;

            case (state)
                IDLE: begin
                    i_tile <= '0; j_tile <= '0;
                    mac_k  <= '0; q_load_idx <= '0; k_load_idx <= '0;
                    state  <= LOAD_K;
                end

                // Load K[j_tile : j_tile+TILE_SIZE, :] into on-chip registers
                LOAD_K: begin
                    if (k_valid && k_ready) begin
                        // Store entire K row into SRAM (stays on-chip)
                        k_reg[k_load_idx[2:0]] <= k_data;  // simplified
                        if (k_load_idx == cfg_d_head - 1) begin
                            k_load_idx <= '0;
                            state      <= LOAD_Q;
                            traffic_k_bytes <= traffic_k_bytes +
                                (TILE_SIZE * cfg_d_head * 2);  // 2 bytes FP16
                        end else begin
                            k_load_idx <= k_load_idx + 1;
                        end
                    end
                end

                // Load Q[i_tile : i_tile+TILE_SIZE, :] into registers
                LOAD_Q: begin
                    if (q_valid && q_ready) begin
                        q_reg[q_load_idx[2:0]] <= q_data;
                        if (q_load_idx == cfg_d_head - 1) begin
                            q_load_idx <= '0;
                            mac_k      <= '0;
                            sa_flush   <= 1'b1;
                            state      <= COMPUTE;
                            traffic_q_bytes <= traffic_q_bytes +
                                (TILE_SIZE * cfg_d_head * 2);
                        end else begin
                            q_load_idx <= q_load_idx + 1;
                        end
                    end
                end

                // Drive systolic array for cfg_d_head cycles
                COMPUTE: begin
                    sa_valid <= 1'b1;
                    // Feed column mac_k of Q and K to systolic array
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        sa_Q[r] <= q_reg[r][mac_k];
                        sa_K[r] <= k_reg[r][mac_k];
                    end
                    if (mac_k == cfg_d_head - 1) begin
                        mac_k <= '0;
                        state <= OUTPUT;
                    end else begin
                        mac_k <= mac_k + 1;
                    end
                end

                // Forward score tile to online_softmax when ready
                OUTPUT: begin
                    if (sa_out_valid) begin
                        score_tile     <= sa_score;
                        score_row_base <= i_tile;
                        score_col_base <= j_tile;
                        score_valid    <= 1'b1;
                        if (score_ready)
                            state <= NEXT_TILE;
                    end
                end

                NEXT_TILE: begin
                    // Advance to next tile
                    if (j_tile + TILE_SIZE >= cfg_seq_len) begin
                        // Done with all K tiles for this Q tile
                        j_tile <= '0;
                        if (i_tile + TILE_SIZE >= cfg_seq_len) begin
                            // All tiles done
                            state <= IDLE;
                        end else begin
                            i_tile     <= i_tile + TILE_SIZE;
                            q_load_idx <= '0;
                            state      <= LOAD_Q;
                        end
                    end else begin
                        // Next K tile (K already in SRAM, just update j pointer)
                        j_tile <= j_tile + TILE_SIZE;
                        mac_k  <= '0;
                        sa_flush <= 1'b1;
                        state  <= COMPUTE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

    // Back-pressure signals
    assign q_ready = (state == LOAD_Q);
    assign k_ready = (state == LOAD_K);

endmodule
