// exp_lut.sv — Piecewise-linear exp(x) for x in [-8,0], Q8.8 in/out
// 256-entry ROM initialized from parameter array (Verilator-safe)
// Latency: 2 cycles
`timescale 1ns/1ps
module exp_lut #(
    parameter int DATA_W   = 16,
    parameter int FRAC     = 8,
    parameter int N_ENTRIES = 256
)(
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      i_valid,
    input  logic signed [DATA_W-1:0]  i_x,       // Q8.8, clamped to [-8,0]
    output logic                      o_valid,
    output logic        [DATA_W-1:0]  o_exp      // Q8.8 [0, 256]
);
    // LUT stored as 16-bit unsigned Q8.8
    // exp(-8 + k*8/256) * 256, k=0..255
    // Values precomputed: exp(-8)=0.000335->0, exp(0)=1.0->256
    logic [DATA_W-1:0] lut [0:N_ENTRIES-1];

    // Initialize ROM — Verilator reads initial blocks
    // Using $exp is supported in Verilator simulation mode
    integer k;
    initial begin
        for (k = 0; k < N_ENTRIES; k = k + 1) begin
            // x = -8.0 + k*(8.0/256)
            // lut[k] = round(exp(x) * 256)
            // Approximated inline using integer arithmetic:
            // We'll use a precomputed approach that Verilator handles via $exp
            lut[k] = DATA_W'(integer'($floor($exp(-8.0 + k * (8.0/256.0)) * 256.0 + 0.5)));
        end
    end

    // Stage 1: compute LUT index from Q8.8 input
    // Input range [-8,0] maps to index [0,255]
    // index = (x_q8 + 2048) >> 3   (x_q8 is Q8.8 integer, -8.0==-2048)
    logic [7:0]  idx_s1;
    logic [2:0]  frac_s1;
    logic        valid_s1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin idx_s1 <= '0; frac_s1 <= '0; valid_s1 <= 0; end
        else begin
            valid_s1 <= i_valid;
            begin
                logic signed [DATA_W-1:0] x_clamp;
                logic [DATA_W-1:0]        offset;
                x_clamp = ($signed(i_x) < -16'sd2048) ? -16'sd2048 :
                           ($signed(i_x) >  16'sd0)    ?  16'sd0    : i_x;
                offset  = DATA_W'(x_clamp + 16'sd2048); // [0, 2048] in Q8.8 units
                idx_s1  <= offset[10:3];   // top 8 bits
                frac_s1 <= offset[2:0];    // 3 sub-bits for interpolation
            end
        end
    end

    // Stage 2: LUT read + linear interpolation
    logic [DATA_W-1:0] lo, hi;
    always_ff @(posedge clk) begin
        if (!rst_n) begin o_exp <= '0; o_valid <= 0; end
        else begin
            o_valid <= valid_s1;
            lo = lut[idx_s1];
            hi = (idx_s1 == 8'hFF) ? lut[255] : lut[idx_s1 + 1];
            // interp = lo + (hi-lo)*frac/8  (frac in [0,7])
            begin
                logic signed [DATA_W:0] delta;
                delta  = $signed({1'b0, hi}) - $signed({1'b0, lo});
                o_exp <= DATA_W'($signed({1'b0, lo}) + (delta * $signed({1'b0, frac_s1})) / 8);
            end
        end
    end
endmodule
