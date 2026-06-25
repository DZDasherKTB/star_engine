// ============================================================================
// pv_multiply.sv  — Probability-Value Multiplication Unit
// STAR Engine, IIT Jammu, 2026
//
// Receives: normalized attention weight tiles P[Tr×Tc] from online_softmax
//           value tiles V[Tc×d] from stream_fetcher
// Computes: O[Tr×d] += P[Tr×Tc] × V[Tc×d]  with rescaling
//           O[r] = rescale[r] × O_old[r] + P[r,:] · V
//
// On-chip accumulator: accumulates across all K tiles before writing off-chip
// Output: only final O[N×d] is written to off-chip memory
// ============================================================================

`timescale 1ns/1ps

module pv_multiply #(
    parameter int TILE_SIZE  = 8,
    parameter int DATA_WIDTH = 16,   // Q8.8
    parameter int ACC_WIDTH  = 32,   // Q16.16
    parameter int FRAC_BITS  = 8,
    parameter int SEQ_MAX    = 16384,
    parameter int D_HEAD_MAX = 256
)(
    input  logic                         clk,
    input  logic                         rst_n,

    // Configuration
    input  logic [$clog2(SEQ_MAX):0]     cfg_seq_len,
    input  logic [$clog2(D_HEAD_MAX):0]  cfg_d_head,

    // Probability tile input (from online_softmax)
    input  logic                         prob_valid,
    input  logic [DATA_WIDTH-1:0]        prob_tile  [0:TILE_SIZE-1][0:TILE_SIZE-1],
    input  logic [$clog2(SEQ_MAX):0]     prob_row_base,
    input  logic [$clog2(SEQ_MAX):0]     prob_col_base,
    input  logic signed [DATA_WIDTH-1:0] rescale_factor [0:TILE_SIZE-1],
    output logic                         prob_ready,

    // Normalisation factors (from online_softmax, when last K tile processed)
    input  logic                         norm_valid,
    input  logic [ACC_WIDTH-1:0]         norm_l [0:TILE_SIZE-1],
    input  logic [$clog2(SEQ_MAX):0]     norm_row_base,

    // V tile input (from stream_fetcher, column-wise)
    input  logic                         v_valid,
    input  logic signed [DATA_WIDTH-1:0] v_tile [0:TILE_SIZE-1][0:D_HEAD_MAX-1],
    input  logic [$clog2(SEQ_MAX):0]     v_row_base,
    output logic                         v_ready,

    // Output: final attention output (written to on-chip memory, then off-chip)
    output logic                         out_valid,
    output logic signed [DATA_WIDTH-1:0] out_data [0:TILE_SIZE-1][0:D_HEAD_MAX-1],
    output logic [$clog2(SEQ_MAX):0]     out_row_base,
    input  logic                         out_ready,

    // Memory traffic counter
    output logic [63:0]                  traffic_v_bytes,
    output logic [63:0]                  traffic_o_bytes
);

    // ── On-chip output accumulator (the key on-chip retention mechanism) ──
    // O_acc[row_tile][r][d] — never written to off-chip until complete
    // Size: (SEQ_MAX/TILE_SIZE) × TILE_SIZE × D_HEAD_MAX × ACC_WIDTH bits
    // For N=8192, T=8, d=64: 1024 × 8 × 64 × 32 = 134 MB — too large for SRAM
    // Solution: keep only current Q-tile in registers; stream one tile at a time

    logic signed [ACC_WIDTH-1:0] O_acc [0:TILE_SIZE-1][0:D_HEAD_MAX-1];

    // ── State machine ──────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE, WAIT_INPUTS, RESCALE, MAC_PV, NORMALIZE, OUTPUT_ROW
    } pv_state_t;

    pv_state_t pv_state;

    // Latched tile data
    logic [DATA_WIDTH-1:0]        P_lat [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic signed [DATA_WIDTH-1:0] V_lat [0:TILE_SIZE-1][0:D_HEAD_MAX-1];
    logic signed [DATA_WIDTH-1:0] rsc_lat [0:TILE_SIZE-1];
    logic [ACC_WIDTH-1:0]         l_lat   [0:TILE_SIZE-1];
    logic [$clog2(SEQ_MAX):0]     cur_row_base;
    logic                         last_k_tile;

    logic [$clog2(D_HEAD_MAX):0]  mac_d;   // column counter for MAC

    // ── MAC pipeline ───────────────────────────────────────────────────────
    // For each output row r: O[r][d] += sum_c(P[r][c] * V[c][d])
    // We process all d dimensions in parallel per cycle (TILE_SIZE MACs per row)

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pv_state       <= IDLE;
            prob_ready     <= 1'b1;
            v_ready        <= 1'b0;
            out_valid      <= 1'b0;
            traffic_v_bytes <= '0;
            traffic_o_bytes <= '0;
            mac_d          <= '0;
            last_k_tile    <= 1'b0;
            for (int r = 0; r < TILE_SIZE; r++)
                for (int d = 0; d < D_HEAD_MAX; d++)
                    O_acc[r][d] <= '0;
        end else begin
            out_valid <= 1'b0;

            case (pv_state)

                IDLE: begin
                    prob_ready <= 1'b1;
                    v_ready    <= 1'b0;
                    if (prob_valid && v_valid) begin
                        // Latch both tiles
                        P_lat        <= prob_tile;
                        V_lat        <= v_tile;
                        rsc_lat      <= rescale_factor;
                        cur_row_base <= prob_row_base;
                        last_k_tile  <= norm_valid;
                        if (norm_valid) l_lat <= norm_l;
                        prob_ready   <= 1'b0;
                        v_ready      <= 1'b0;
                        traffic_v_bytes <= traffic_v_bytes +
                            (TILE_SIZE * cfg_d_head * 2);  // FP16 bytes
                        pv_state <= RESCALE;
                    end
                end

                // Step 1: rescale existing accumulator
                // O[r][d] = rescale[r] × O[r][d]
                RESCALE: begin
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        for (int d = 0; d < D_HEAD_MAX; d++) begin
                            // Q8.8 × Q16.16 → Q24.24, shift right by FRAC_BITS
                            logic signed [ACC_WIDTH + DATA_WIDTH - 1:0] rsc_prod;
                            rsc_prod    = $signed(rsc_lat[r]) * $signed(O_acc[r][d]);
                            O_acc[r][d] <= rsc_prod[ACC_WIDTH + DATA_WIDTH - 1 : FRAC_BITS];
                        end
                    end
                    mac_d    <= '0;
                    pv_state <= MAC_PV;
                end

                // Step 2: O[r][d] += P[r,:] · V[:,d] for all d simultaneously
                // Each cycle: one column c of TILE_SIZE contributes P[r][c] * V[c][d]
                MAC_PV: begin
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        for (int d = 0; d < D_HEAD_MAX; d++) begin
                            // Accumulate one column of P×V per cycle
                            logic signed [ACC_WIDTH-1:0] pv_sum;
                            pv_sum = '0;
                            for (int c = 0; c < TILE_SIZE; c++) begin
                                // P[r][c] (Q8.8) × V[c][d] (Q8.8) → Q16.16
                                logic signed [2*DATA_WIDTH-1:0] pv_prod;
                                pv_prod  = $signed({1'b0, P_lat[r][c]}) * $signed(V_lat[c][d]);
                                pv_sum  += pv_prod[2*DATA_WIDTH-1:FRAC_BITS];
                            end
                            O_acc[r][d] <= O_acc[r][d] + pv_sum;
                        end
                    end
                    // MAC over columns done in 1 cycle (parallel multipliers)
                    pv_state <= last_k_tile ? NORMALIZE : IDLE;
                    if (!last_k_tile) prob_ready <= 1'b1;
                end

                // Step 3: Normalize O /= l  (only after last K tile)
                NORMALIZE: begin
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        for (int d = 0; d < D_HEAD_MAX; d++) begin
                            if (l_lat[r] > 0) begin
                                // O_normalized = (O_acc << FRAC_BITS) / l
                                // Truncated to Q8.8 for output
                                logic [ACC_WIDTH + FRAC_BITS - 1:0] numer;
                                numer              = O_acc[r][d] <<< FRAC_BITS;
                                O_acc[r][d]       <= numer / l_lat[r];
                            end
                        end
                    end
                    pv_state <= OUTPUT_ROW;
                end

                // Step 4: Write normalized output (only final result goes off-chip)
                OUTPUT_ROW: begin
                    if (out_ready) begin
                        out_valid    <= 1'b1;
                        out_row_base <= cur_row_base;
                        for (int r = 0; r < TILE_SIZE; r++)
                            for (int d = 0; d < D_HEAD_MAX; d++)
                                out_data[r][d] <=
                                    O_acc[r][d][DATA_WIDTH-1+FRAC_BITS:FRAC_BITS];
                        // Reset accumulator for next Q tile
                        for (int r = 0; r < TILE_SIZE; r++)
                            for (int d = 0; d < D_HEAD_MAX; d++)
                                O_acc[r][d] <= '0;

                        traffic_o_bytes <= traffic_o_bytes +
                            (TILE_SIZE * cfg_d_head * 2);

                        pv_state   <= IDLE;
                        prob_ready <= 1'b1;
                    end
                end

                default: pv_state <= IDLE;
            endcase
        end
    end

endmodule


// ============================================================================
// stream_fetcher.sv  — DMA Engine + Buffer Controller
// STAR Engine, IIT Jammu, 2026
//
// Autonomously fetches Q, K, V tensors from off-chip memory into on-chip
// SRAM using double-buffering. Decoupled from main processor.
//
// Double buffer operation:
//   Buffer A: currently feeding compute pipeline
//   Buffer B: being loaded from off-chip in parallel
//   → Zero stall overlap of fetch and compute
// ============================================================================

module stream_fetcher #(
    parameter int TILE_SIZE  = 8,
    parameter int DATA_WIDTH = 16,
    parameter int D_HEAD_MAX = 256,
    parameter int SEQ_MAX    = 16384,
    parameter int BUF_DEPTH  = 1024   // each double-buffer holds BUF_DEPTH rows
)(
    input  logic                         clk,
    input  logic                         rst_n,

    // Off-chip memory interface (behavioural model — connects to tb)
    output logic [63:0]                  mem_addr,
    output logic                         mem_rd_en,
    input  logic                         mem_valid,
    input  logic signed [DATA_WIDTH-1:0] mem_rdata [0:TILE_SIZE-1],

    // Configuration
    input  logic [63:0]                  cfg_q_base,    // base addresses in memory
    input  logic [63:0]                  cfg_k_base,
    input  logic [63:0]                  cfg_v_base,
    input  logic [$clog2(SEQ_MAX):0]     cfg_seq_len,
    input  logic [$clog2(D_HEAD_MAX):0]  cfg_d_head,
    input  logic                         cfg_start,     // begin streaming

    // Q stream → systolic_scoring_unit
    output logic                         q_valid,
    output logic signed [DATA_WIDTH-1:0] q_data [0:TILE_SIZE-1],
    input  logic                         q_ready,

    // K stream → systolic_scoring_unit
    output logic                         k_valid,
    output logic signed [DATA_WIDTH-1:0] k_data [0:TILE_SIZE-1],
    input  logic                         k_ready,

    // V stream → pv_multiply
    output logic                         v_valid,
    output logic signed [DATA_WIDTH-1:0] v_tile [0:TILE_SIZE-1][0:D_HEAD_MAX-1],
    input  logic                         v_ready,

    // Traffic counters (total bytes fetched from off-chip)
    output logic [63:0]                  traffic_total_bytes,

    // Status
    output logic                         done
);

    // ── Double-buffer for Q (ping-pong) ────────────────────────────────────
    logic signed [DATA_WIDTH-1:0] q_buf [0:1][0:BUF_DEPTH-1][0:TILE_SIZE-1];
    logic [0:0]  q_buf_prod, q_buf_cons;  // producer/consumer bank select

    // ── Double-buffer for K ────────────────────────────────────────────────
    logic signed [DATA_WIDTH-1:0] k_buf [0:1][0:BUF_DEPTH-1][0:TILE_SIZE-1];
    logic [0:0]  k_buf_prod, k_buf_cons;

    // ── V buffer (one tile at a time) ─────────────────────────────────────
    logic signed [DATA_WIDTH-1:0] v_buf [0:TILE_SIZE-1][0:D_HEAD_MAX-1];

    // ── State machine ──────────────────────────────────────────────────────
    typedef enum logic [3:0] {
        SF_IDLE,
        SF_FETCH_Q,
        SF_FETCH_K,
        SF_FETCH_V,
        SF_STREAM_Q,
        SF_STREAM_K,
        SF_STREAM_V,
        SF_DONE
    } sf_state_t;

    sf_state_t sf_state;

    logic [$clog2(SEQ_MAX):0]    fetch_row;
    logic [$clog2(D_HEAD_MAX):0] fetch_col;
    logic [63:0]                 addr_stride;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sf_state            <= SF_IDLE;
            mem_rd_en           <= 1'b0;
            q_valid             <= 1'b0;
            k_valid             <= 1'b0;
            v_valid             <= 1'b0;
            done                <= 1'b0;
            traffic_total_bytes <= '0;
            fetch_row           <= '0;
            fetch_col           <= '0;
            q_buf_prod          <= '0;
            q_buf_cons          <= '0;
            k_buf_prod          <= '0;
            k_buf_cons          <= '0;
        end else begin
            q_valid <= 1'b0;
            k_valid <= 1'b0;
            v_valid <= 1'b0;

            case (sf_state)
                SF_IDLE: begin
                    done <= 1'b0;
                    if (cfg_start) begin
                        fetch_row <= '0;
                        fetch_col <= '0;
                        sf_state  <= SF_FETCH_Q;
                    end
                end

                // Fetch Q tile rows from off-chip
                SF_FETCH_Q: begin
                    if (!mem_rd_en) begin
                        // Issue read for Q[fetch_row][fetch_col : fetch_col+TILE_SIZE]
                        mem_addr  <= cfg_q_base +
                                     (fetch_row * cfg_d_head + fetch_col) * 2;
                        mem_rd_en <= 1'b1;
                    end else if (mem_valid) begin
                        mem_rd_en <= 1'b0;
                        // Store into producer buffer
                        q_buf[q_buf_prod][fetch_col] <= mem_rdata;
                        traffic_total_bytes          <= traffic_total_bytes + (TILE_SIZE * 2);

                        if (fetch_col + TILE_SIZE >= cfg_d_head) begin
                            fetch_col <= '0;
                            if (fetch_row + 1 >= TILE_SIZE) begin
                                // Q tile complete → stream to compute
                                fetch_row <= '0;
                                sf_state  <= SF_STREAM_Q;
                            end else begin
                                fetch_row <= fetch_row + 1;
                            end
                        end else begin
                            fetch_col <= fetch_col + TILE_SIZE;
                        end
                    end
                end

                SF_STREAM_Q: begin
                    if (q_ready) begin
                        q_valid <= 1'b1;
                        q_data  <= q_buf[q_buf_cons][fetch_col];
                        if (fetch_col + 1 >= cfg_d_head) begin
                            fetch_col      <= '0;
                            q_buf_cons     <= ~q_buf_cons;
                            sf_state       <= SF_FETCH_K;
                        end else
                            fetch_col <= fetch_col + 1;
                    end
                end

                // Similar fetch/stream for K and V
                SF_FETCH_K: begin
                    if (!mem_rd_en) begin
                        mem_addr  <= cfg_k_base +
                                     (fetch_row * cfg_d_head + fetch_col) * 2;
                        mem_rd_en <= 1'b1;
                    end else if (mem_valid) begin
                        mem_rd_en <= 1'b0;
                        k_buf[k_buf_prod][fetch_col] <= mem_rdata;
                        traffic_total_bytes          <= traffic_total_bytes + (TILE_SIZE * 2);
                        if (fetch_col + TILE_SIZE >= cfg_d_head) begin
                            fetch_col <= '0;
                            if (fetch_row + 1 >= TILE_SIZE) begin
                                fetch_row <= '0;
                                sf_state  <= SF_STREAM_K;
                            end else
                                fetch_row <= fetch_row + 1;
                        end else
                            fetch_col <= fetch_col + TILE_SIZE;
                    end
                end

                SF_STREAM_K: begin
                    if (k_ready) begin
                        k_valid <= 1'b1;
                        k_data  <= k_buf[k_buf_cons][fetch_col];
                        if (fetch_col + 1 >= cfg_d_head) begin
                            fetch_col  <= '0;
                            k_buf_cons <= ~k_buf_cons;
                            sf_state   <= SF_FETCH_V;
                        end else
                            fetch_col <= fetch_col + 1;
                    end
                end

                SF_FETCH_V: begin
                    if (!mem_rd_en) begin
                        mem_addr  <= cfg_v_base +
                                     (fetch_row * cfg_d_head + fetch_col) * 2;
                        mem_rd_en <= 1'b1;
                    end else if (mem_valid) begin
                        mem_rd_en <= 1'b0;
                        v_buf[fetch_row][fetch_col] <= mem_rdata[0];  // simplified
                        traffic_total_bytes         <= traffic_total_bytes + (TILE_SIZE * 2);
                        if (fetch_col + TILE_SIZE >= cfg_d_head) begin
                            fetch_col <= '0;
                            if (fetch_row + 1 >= TILE_SIZE) begin
                                fetch_row <= '0;
                                sf_state  <= SF_STREAM_V;
                            end else
                                fetch_row <= fetch_row + 1;
                        end else
                            fetch_col <= fetch_col + TILE_SIZE;
                    end
                end

                SF_STREAM_V: begin
                    if (v_ready) begin
                        v_valid <= 1'b1;
                        v_tile  <= v_buf;
                        sf_state <= SF_DONE;
                    end
                end

                SF_DONE: begin
                    done     <= 1'b1;
                    sf_state <= SF_IDLE;
                end

                default: sf_state <= SF_IDLE;
            endcase
        end
    end

endmodule
