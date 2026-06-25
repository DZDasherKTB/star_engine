// mac_pe.sv — Q8.8 × Q8.8 Multiply-Accumulate PE
// Verilator-compatible (no automatic, no real, no unsupported constructs)
// IIT Jammu 2026
`timescale 1ns/1ps
module mac_pe #(
    parameter int DATA_W = 16,
    parameter int ACC_W  = 32
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     flush,   // reset accumulator
    input  logic                     en,
    input  logic signed [DATA_W-1:0] a,
    input  logic signed [DATA_W-1:0] b,
    output logic signed [ACC_W-1:0]  acc,
    output logic                     valid
);
    // Stage 1: multiply
    logic signed [2*DATA_W-1:0] prod_r;
    logic                        en_r, flush_r;
    always_ff @(posedge clk) begin
        if (!rst_n) begin prod_r <= '0; en_r <= 0; flush_r <= 0; end
        else        begin prod_r <= a * b; en_r <= en; flush_r <= flush; end
    end

    // Stage 2: accumulate (saturating)
    logic signed [ACC_W:0] sum_ext;
    always_ff @(posedge clk) begin
        if (!rst_n) begin acc <= '0; valid <= 0; end
        else begin
            valid <= en_r;
            if (flush_r) begin
                acc <= en_r ? ACC_W'(signed'(prod_r)) : '0;
            end else if (en_r) begin
                sum_ext = {acc[ACC_W-1], acc} + {prod_r[2*DATA_W-1], ACC_W'(signed'(prod_r))};
                // saturate
                if (sum_ext[ACC_W] != sum_ext[ACC_W-1])
                    acc <= sum_ext[ACC_W] ? {1'b1,{(ACC_W-1){1'b0}}} : {1'b0,{(ACC_W-1){1'b1}}};
                else
                    acc <= sum_ext[ACC_W-1:0];
            end
        end
    end
endmodule
