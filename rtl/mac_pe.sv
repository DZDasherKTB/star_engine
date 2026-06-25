// ============================================================================
// mac_pe.sv  — Multiply-Accumulate Processing Element
// STAR Engine, IIT Jammu, 2026
//
// Data format: 16-bit signed fixed-point Q8.8
//   (8 integer bits, 8 fractional bits)
// Accumulator: 32-bit signed Q16.16 (prevents overflow for d_head ≤ 256)
//
// Operation: acc += a × b  (on each clock where en=1)
//            acc = 0        (when flush=1, takes priority)
//
// Pipeline: 1 cycle multiply, 1 cycle accumulate → 2-cycle latency
//           Fully pipelined: new MAC every cycle
// ============================================================================

`timescale 1ns/1ps

module mac_pe #(
    parameter int DATA_WIDTH = 16,   // input operand width (Q8.8)
    parameter int ACC_WIDTH  = 32,   // accumulator width  (Q16.16)
    parameter int FRAC_BITS  = 8     // fractional bits in Q format
)(
    input  logic                    clk,
    input  logic                    rst_n,      // active-low synchronous reset

    // Control
    input  logic                    en,         // compute enable
    input  logic                    flush,      // clear accumulator (new dot product)

    // Data inputs
    input  logic signed [DATA_WIDTH-1:0] a,     // operand a (Q8.8)
    input  logic signed [DATA_WIDTH-1:0] b,     // operand b (Q8.8)

    // Data output
    output logic signed [ACC_WIDTH-1:0]  acc_out,   // accumulated result (Q16.16)
    output logic                          valid_out  // output valid
);

    // ── Stage 1: multiply ──────────────────────────────────────────────────
    // Q8.8 × Q8.8 = Q16.16 (32-bit product, no precision loss)
    logic signed [2*DATA_WIDTH-1:0] product_s1;
    logic                           en_s1;
    logic                           flush_s1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            product_s1 <= '0;
            en_s1      <= 1'b0;
            flush_s1   <= 1'b0;
        end else begin
            product_s1 <= a * b;          // signed multiplication
            en_s1      <= en;
            flush_s1   <= flush;
        end
    end

    // ── Stage 2: accumulate ────────────────────────────────────────────────
    // Shift product right by FRAC_BITS to align Q formats:
    //   Q8.8 × Q8.8 → Q16.16; we keep Q16.16 in accumulator
    //   so no shift needed — full 32-bit product IS Q16.16
    logic signed [ACC_WIDTH-1:0] accumulator;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            accumulator <= '0;
            valid_out   <= 1'b0;
        end else begin
            if (flush_s1) begin
                // Flush: start new dot product, load first product
                accumulator <= (en_s1) ? {{(ACC_WIDTH - 2*DATA_WIDTH){product_s1[2*DATA_WIDTH-1]}},
                                           product_s1} : '0;
                valid_out   <= en_s1;
            end else if (en_s1) begin
                // Accumulate: overflow protection via saturation
                logic signed [ACC_WIDTH:0] sum_extended;
                sum_extended = {accumulator[ACC_WIDTH-1], accumulator} +
                               {{(ACC_WIDTH - 2*DATA_WIDTH + 1){product_s1[2*DATA_WIDTH-1]}},
                                product_s1};
                // Saturate on overflow
                if (sum_extended[ACC_WIDTH] != sum_extended[ACC_WIDTH-1]) begin
                    accumulator <= sum_extended[ACC_WIDTH] ? {1'b1, {(ACC_WIDTH-1){1'b0}}}
                                                           : {1'b0, {(ACC_WIDTH-1){1'b1}}};
                end else begin
                    accumulator <= sum_extended[ACC_WIDTH-1:0];
                end
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end

    assign acc_out = accumulator;

endmodule
