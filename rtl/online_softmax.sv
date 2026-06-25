// ============================================================================
// exp_unit.sv  — Piecewise-Linear Exponential Approximation
// STAR Engine, IIT Jammu, 2026
//
// Implements exp(x) for x in [-8, 0] using 256-entry lookup table
// with linear interpolation between entries.
//
// Format: Q8.8 fixed-point input and output
//   Input  range: [-8.0, 0.0]  → clamped to this range
//   Output range: [e^-8, 1.0] ≈ [0.000335, 1.0] in Q8.8
//
// Latency: 2 cycles (registered LUT read + interpolation)
// ============================================================================

`timescale 1ns/1ps

module exp_unit #(
    parameter int DATA_WIDTH = 16,   // Q8.8
    parameter int FRAC_BITS  = 8,
    parameter int LUT_ENTRIES = 256  // 256 segments over [-8, 0]
)(
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          i_valid,
    input  logic signed [DATA_WIDTH-1:0]  i_x,     // Q8.8, expected in [-8,0]
    output logic                          o_valid,
    output logic [DATA_WIDTH-1:0]         o_exp_x  // Q8.8, always non-negative
);

    // ── LUT generation ─────────────────────────────────────────────────────
    // 256 entries covering [-8.0, 0.0] uniformly
    // Entry k: exp(-8.0 + k * (8.0/256)) scaled to Q8.8
    // Computed at elaboration time (synthesis unrolls to constants)

    localparam int LUT_W = DATA_WIDTH;
    logic [LUT_W-1:0] exp_lut [0:LUT_ENTRIES-1];

    // Initialize LUT with precomputed exp values
    // In synthesis: this becomes a ROM. In simulation: init block.
    integer lut_init_i;
    initial begin
        for (lut_init_i = 0; lut_init_i < LUT_ENTRIES; lut_init_i++) begin
            // x = -8.0 + lut_init_i * (8.0 / LUT_ENTRIES)
            // exp_lut[i] = round(exp(x) * 2^FRAC_BITS)
            // Precomputed: hand-unrolled for synthesis clarity
            // Using real arithmetic during simulation init
            automatic real x_real, exp_val;
            x_real  = -8.0 + lut_init_i * (8.0 / LUT_ENTRIES);
            exp_val = $exp(x_real) * (1 << FRAC_BITS);
            exp_lut[lut_init_i] = LUT_W'(int'($round(exp_val)));
        end
    end

    // ── Stage 1: clamp input and compute LUT index ─────────────────────────
    // Input x in Q8.8: integer part is x[15:8], frac part is x[7:0]
    // LUT index = (x + 8) * (256/8) = (x + 8) * 32
    //           = (x_Q8.8 + 8<<8) >> (8 - 5) = (x_Q8.8 + 2048) >> 3

    localparam signed [DATA_WIDTH-1:0] X_MIN_FP = -16'd2048;  // -8.0 in Q8.8
    localparam signed [DATA_WIDTH-1:0] X_MAX_FP =  16'd0;     //  0.0 in Q8.8

    logic signed [DATA_WIDTH-1:0] x_clamped_s1;
    logic [7:0]                   lut_idx_s1;
    logic [FRAC_BITS-1:0]         frac_s1;     // fractional offset within segment
    logic                         valid_s1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            x_clamped_s1 <= '0;
            lut_idx_s1   <= '0;
            frac_s1      <= '0;
            valid_s1     <= 1'b0;
        end else begin
            valid_s1 <= i_valid;
            // Clamp to [-8, 0]
            if ($signed(i_x) < X_MIN_FP)
                x_clamped_s1 <= X_MIN_FP;
            else if ($signed(i_x) > X_MAX_FP)
                x_clamped_s1 <= X_MAX_FP;
            else
                x_clamped_s1 <= i_x;

            // LUT index: offset from -8, scaled to [0, 255]
            // (x_clamped + 8<<8) >> 3  — maps [-8,0] → [0,255]
            begin
                logic [DATA_WIDTH-1:0] offset;
                offset     = x_clamped_s1 + DATA_WIDTH'(2048);  // x + 8.0 in Q8.8
                lut_idx_s1 <= offset[10:3];   // top 8 bits after removing 3 frac bits
                frac_s1    <= offset[2:0];     // 3 sub-segment frac bits
            end
        end
    end

    // ── Stage 2: LUT read + linear interpolation ───────────────────────────
    logic [LUT_W-1:0] lut_lo_s2, lut_hi_s2;
    logic [LUT_W-1:0] interp_s2;
    logic             valid_s2;
    logic [2:0]       frac_s2;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lut_lo_s2 <= '0;
            lut_hi_s2 <= '0;
            frac_s2   <= '0;
            valid_s2  <= 1'b0;
        end else begin
            valid_s2  <= valid_s1;
            frac_s2   <= frac_s1[2:0];
            lut_lo_s2 <= exp_lut[lut_idx_s1];
            lut_hi_s2 <= (lut_idx_s1 == 8'hFF) ? exp_lut[255]
                                                 : exp_lut[lut_idx_s1 + 1];
        end
    end

    // Linear interpolation: out = lo + (hi - lo) * frac / 8
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            o_exp_x <= '0;
            o_valid <= 1'b0;
        end else begin
            o_valid <= valid_s2;
            begin
                logic signed [LUT_W:0] delta;
                logic [LUT_W+2:0]      interp_full;
                delta        = $signed({1'b0, lut_hi_s2}) - $signed({1'b0, lut_lo_s2});
                interp_full  = lut_lo_s2 + ((delta * $signed({1'b0, frac_s2})) >>> 3);
                o_exp_x     <= interp_full[LUT_W-1:0];
            end
        end
    end

endmodule


// ============================================================================
// online_softmax.sv  — Online Softmax Logic Unit
// STAR Engine, IIT Jammu, 2026
//
// Implements single-pass softmax normalization using running max & sum.
// Receives score tiles from systolic_array; outputs normalized attention
// weights (probability tile) directly to pv_multiply — no off-chip write.
//
// Algorithm (per query row, iterating K tiles):
//   For each K tile j:
//     1. Compute tile max: m_new = max(m_old, max(S_ij))
//     2. Rescale old sum:  l_new = exp(m_old - m_new) * l_old + sum(exp(S_ij - m_new))
//     3. Rescale old acc:  O_new = exp(m_old - m_new) * O_old + P_ij · V_j
//   Final: normalize O by l
//
// This unit handles steps 1 and 2 (softmax); pv_multiply handles step 3.
// ============================================================================

module online_softmax #(
    parameter int TILE_SIZE  = 8,
    parameter int DATA_WIDTH = 16,    // Q8.8
    parameter int ACC_WIDTH  = 32,    // Q16.16
    parameter int FRAC_BITS  = 8,
    parameter int SEQ_MAX    = 16384,
    parameter int D_HEAD_MAX = 256
)(
    input  logic                         clk,
    input  logic                         rst_n,

    // Configuration
    input  logic [$clog2(SEQ_MAX):0]     cfg_seq_len,

    // Score tile input (from systolic_scoring_unit)
    input  logic                         score_valid,
    input  logic signed [ACC_WIDTH-1:0]  score_tile [0:TILE_SIZE-1][0:TILE_SIZE-1],
    input  logic [$clog2(SEQ_MAX):0]     score_row_base,
    input  logic [$clog2(SEQ_MAX):0]     score_col_base,
    output logic                         score_ready,

    // Normalized weight tile output (→ pv_multiply)
    output logic                         prob_valid,
    output logic [DATA_WIDTH-1:0]        prob_tile  [0:TILE_SIZE-1][0:TILE_SIZE-1],
    output logic [$clog2(SEQ_MAX):0]     prob_row_base,
    output logic [$clog2(SEQ_MAX):0]     prob_col_base,
    output logic signed [DATA_WIDTH-1:0] rescale_factor [0:TILE_SIZE-1], // for O rescaling
    input  logic                         prob_ready,

    // Final normalization factors output (after all K tiles processed)
    output logic                         norm_valid,
    output logic [ACC_WIDTH-1:0]         norm_l [0:TILE_SIZE-1],  // running sum l
    output logic [$clog2(SEQ_MAX):0]     norm_row_base
);

    localparam int ONE_FP = (1 << FRAC_BITS);  // 1.0 in Q8.8 = 256

    // ── Running state (per query row, on-chip) ─────────────────────────────
    // m_reg[r]: running max for query row (i_tile*TILE + r), Q16.16
    // l_reg[r]: running sum for query row, Q8.8
    logic signed [ACC_WIDTH-1:0] m_reg [0:SEQ_MAX/TILE_SIZE-1][0:TILE_SIZE-1];
    logic        [ACC_WIDTH-1:0] l_reg [0:SEQ_MAX/TILE_SIZE-1][0:TILE_SIZE-1];

    // ── Tile row max computation ───────────────────────────────────────────
    logic signed [ACC_WIDTH-1:0] tile_row_max [0:TILE_SIZE-1];
    integer r_idx, c_idx;

    always_comb begin
        for (r_idx = 0; r_idx < TILE_SIZE; r_idx++) begin
            tile_row_max[r_idx] = score_tile[r_idx][0];
            for (c_idx = 1; c_idx < TILE_SIZE; c_idx++) begin
                if ($signed(score_tile[r_idx][c_idx]) > $signed(tile_row_max[r_idx]))
                    tile_row_max[r_idx] = score_tile[r_idx][c_idx];
            end
        end
    end

    // ── Exp units: one per row of TILE_SIZE ────────────────────────────────
    // exp_score[r][c]: exp(S[r][c] - m_new[r])  for probability
    // exp_rescale[r]:  exp(m_old[r] - m_new[r]) for l rescaling
    logic signed [DATA_WIDTH-1:0] score_minus_max [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic signed [DATA_WIDTH-1:0] m_old_minus_new [0:TILE_SIZE-1];

    logic [DATA_WIDTH-1:0] exp_score   [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic [DATA_WIDTH-1:0] exp_rescale [0:TILE_SIZE-1];

    logic exp_score_valid   [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic exp_rescale_valid [0:TILE_SIZE-1];

    // ── Processing state machine ───────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE, COMPUTE_MAX, EXP_LAUNCH, EXP_WAIT, UPDATE_STATE, OUTPUT_PROB
    } sm_state_t;

    sm_state_t sm_state;
    logic [$clog2(SEQ_MAX):0] cur_row_base, cur_col_base;
    logic signed [ACC_WIDTH-1:0] m_new [0:TILE_SIZE-1];
    logic [3:0] exp_wait_cnt;

    genvar gr, gc;
    generate
        // Score exp units: exp(S[r][c] - m_new[r])
        for (gr = 0; gr < TILE_SIZE; gr++) begin : gen_exp_row
            for (gc = 0; gc < TILE_SIZE; gc++) begin : gen_exp_col
                exp_unit #(.DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS)) u_exp_score (
                    .clk    (clk),
                    .rst_n  (rst_n),
                    .i_valid(sm_state == EXP_LAUNCH),
                    .i_x    (score_minus_max[gr][gc]),
                    .o_valid(exp_score_valid[gr][gc]),
                    .o_exp_x(exp_score[gr][gc])
                );
            end

            // Rescale exp unit: exp(m_old - m_new)
            exp_unit #(.DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS)) u_exp_resc (
                .clk    (clk),
                .rst_n  (rst_n),
                .i_valid(sm_state == EXP_LAUNCH),
                .i_x    (m_old_minus_new[gr]),
                .o_valid(exp_rescale_valid[gr]),
                .o_exp_x(exp_rescale[gr])
            );
        end
    endgenerate

    // ── Main state machine ─────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sm_state     <= IDLE;
            score_ready  <= 1'b1;
            prob_valid   <= 1'b0;
            norm_valid   <= 1'b0;
            exp_wait_cnt <= '0;
            // Initialize running state
            for (int i = 0; i < SEQ_MAX/TILE_SIZE; i++) begin
                for (int r = 0; r < TILE_SIZE; r++) begin
                    m_reg[i][r] <= 32'h8000_0000;  // -inf (min signed 32-bit)
                    l_reg[i][r] <= '0;
                end
            end
        end else begin
            prob_valid <= 1'b0;
            norm_valid <= 1'b0;

            case (sm_state)
                IDLE: begin
                    score_ready <= 1'b1;
                    if (score_valid) begin
                        cur_row_base <= score_row_base;
                        cur_col_base <= score_col_base;
                        score_ready  <= 1'b0;
                        sm_state     <= COMPUTE_MAX;
                    end
                end

                COMPUTE_MAX: begin
                    // Compute m_new[r] = max(m_old[r], max(S[r,:]))
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        automatic logic [$clog2(SEQ_MAX)-$clog2(TILE_SIZE)-1:0] tile_idx;
                        tile_idx = cur_row_base[$clog2(SEQ_MAX)-1:$clog2(TILE_SIZE)];

                        if ($signed(m_reg[tile_idx][r]) > $signed(tile_row_max[r]))
                            m_new[r] <= m_reg[tile_idx][r];
                        else
                            m_new[r] <= tile_row_max[r];

                        // Compute inputs for exp units
                        m_old_minus_new[r] <= m_reg[tile_idx][r][DATA_WIDTH-1+FRAC_BITS:FRAC_BITS]
                                              - m_new[r][DATA_WIDTH-1+FRAC_BITS:FRAC_BITS];

                        for (int c = 0; c < TILE_SIZE; c++) begin
                            // S[r][c] - m_new[r], truncated to Q8.8
                            score_minus_max[r][c] <=
                                score_tile[r][c][ACC_WIDTH-1:FRAC_BITS] - // Q8.8 from Q16.16
                                m_new[r][DATA_WIDTH-1+FRAC_BITS:FRAC_BITS];
                        end
                    end
                    sm_state <= EXP_LAUNCH;
                end

                EXP_LAUNCH: begin
                    exp_wait_cnt <= '0;
                    sm_state     <= EXP_WAIT;
                end

                EXP_WAIT: begin
                    exp_wait_cnt <= exp_wait_cnt + 1;
                    if (exp_wait_cnt == 3) begin   // exp_unit latency = 3 cycles
                        sm_state <= UPDATE_STATE;
                    end
                end

                UPDATE_STATE: begin
                    for (int r = 0; r < TILE_SIZE; r++) begin
                        automatic logic [$clog2(SEQ_MAX)-$clog2(TILE_SIZE)-1:0] tile_idx;
                        tile_idx = cur_row_base[$clog2(SEQ_MAX)-1:$clog2(TILE_SIZE)];

                        // l_new = rescale * l_old + sum(exp_score[r,:])
                        automatic logic [ACC_WIDTH-1:0] sum_pij;
                        sum_pij = '0;
                        for (int c = 0; c < TILE_SIZE; c++)
                            sum_pij += exp_score[r][c];

                        l_reg[tile_idx][r] <=
                            ((exp_rescale[r] * l_reg[tile_idx][r]) >> FRAC_BITS) + sum_pij;

                        // Update running max
                        m_reg[tile_idx][r] <= m_new[r];

                        // Rescale factor for output accumulator in pv_multiply
                        rescale_factor[r] <= exp_rescale[r];
                    end
                    sm_state <= OUTPUT_PROB;
                end

                OUTPUT_PROB: begin
                    if (prob_ready) begin
                        prob_valid    <= 1'b1;
                        prob_row_base <= cur_row_base;
                        prob_col_base <= cur_col_base;

                        for (int r = 0; r < TILE_SIZE; r++)
                            for (int c = 0; c < TILE_SIZE; c++)
                                prob_tile[r][c] <= exp_score[r][c];

                        // If this is the last K tile, emit normalisation factors
                        if (cur_col_base + TILE_SIZE >= cfg_seq_len) begin
                            norm_valid    <= 1'b1;
                            norm_row_base <= cur_row_base;
                            for (int r = 0; r < TILE_SIZE; r++) begin
                                automatic logic [$clog2(SEQ_MAX)-$clog2(TILE_SIZE)-1:0] ti;
                                ti = cur_row_base[$clog2(SEQ_MAX)-1:$clog2(TILE_SIZE)];
                                norm_l[r] <= l_reg[ti][r];
                            end
                        end

                        sm_state    <= IDLE;
                        score_ready <= 1'b1;
                    end
                end

                default: sm_state <= IDLE;
            endcase
        end
    end

endmodule
