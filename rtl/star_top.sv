// ============================================================================
// star_top.sv  — STAR Engine Top-Level Integration
// IIT Jammu, 2026
//
// Integrates all STAR sub-units:
//   stream_fetcher → systolic_scoring_unit → online_softmax → pv_multiply
//
// Key property: N×N intermediate attention scores and probability matrices
// are NEVER written to off-chip memory. They flow on-chip between units.
// Only Q, K, V (inputs) and O (output) cross the chip boundary.
// This is enforced by the physical connection topology here.
//
// Memory traffic:
//   Off-chip reads  : Q + K + V  = 3 × N × d × H × 2 bytes
//   Off-chip writes : O           = 1 × N × d × H × 2 bytes
//   Total           = 4 × N × d_model × 2 bytes  →  O(N)
//
// Traffic counters are exported for RTL simulation measurement.
// ============================================================================

`timescale 1ns/1ps

module star_top #(
    parameter int TILE_SIZE  = 8,    // systolic tile dimension
    parameter int DATA_WIDTH = 16,   // Q8.8 fixed-point
    parameter int ACC_WIDTH  = 32,   // Q16.16 accumulator
    parameter int FRAC_BITS  = 8,
    parameter int SEQ_MAX    = 16384,
    parameter int D_HEAD_MAX = 256,
    parameter int NUM_HEADS  = 32    // maximum number of attention heads
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // ── Configuration ────────────────────────────────────────────────────
    input  logic [$clog2(SEQ_MAX):0]    cfg_seq_len,    // N
    input  logic [$clog2(D_HEAD_MAX):0] cfg_d_head,     // d_head = d_model / H
    input  logic [7:0]                  cfg_num_heads,  // H
    input  logic                        cfg_causal,     // causal mask enable
    input  logic                        cfg_start,      // begin computation

    // ── Off-chip memory interface (connects to HBM/DRAM model in tb) ─────
    // Read port: one TILE_SIZE-wide 16-bit bus (AXI-lite simplified)
    input  logic [63:0]                 cfg_q_base,     // Q tensor base address
    input  logic [63:0]                 cfg_k_base,
    input  logic [63:0]                 cfg_v_base,
    input  logic [63:0]                 cfg_o_base,     // output base address

    output logic [63:0]                 mem_addr,
    output logic                        mem_rd_en,
    output logic                        mem_wr_en,
    input  logic                        mem_rd_valid,
    output logic                        mem_wr_valid,
    input  logic signed [DATA_WIDTH-1:0] mem_rdata [0:TILE_SIZE-1],
    output logic signed [DATA_WIDTH-1:0] mem_wdata [0:TILE_SIZE-1],

    // ── Memory traffic counters (exported for simulation measurement) ─────
    output logic [63:0]                 stat_bytes_read,    // Q+K+V off-chip reads
    output logic [63:0]                 stat_bytes_written, // O off-chip writes
    output logic [63:0]                 stat_total_bytes,   // sum
    output logic [63:0]                 stat_cycles,        // total compute cycles
    output logic [63:0]                 stat_mac_ops,       // MAC operations performed

    // ── Status ────────────────────────────────────────────────────────────
    output logic                        busy,
    output logic                        done
);

    // ─────────────────────────────────────────────────────────────────────
    // Internal wires connecting sub-units
    // All intermediate data (scores, probabilities) stays on these wires —
    // they are NOT connected to any off-chip memory port.
    // ─────────────────────────────────────────────────────────────────────

    // stream_fetcher → systolic_scoring_unit
    logic                          q_valid, q_ready;
    logic signed [DATA_WIDTH-1:0]  q_data [0:TILE_SIZE-1];

    logic                          k_valid, k_ready;
    logic signed [DATA_WIDTH-1:0]  k_data [0:TILE_SIZE-1];

    // stream_fetcher → pv_multiply (V stream)
    logic                          v_valid, v_ready;
    logic signed [DATA_WIDTH-1:0]  v_tile [0:TILE_SIZE-1][0:D_HEAD_MAX-1];
    logic [$clog2(SEQ_MAX):0]      v_row_base;

    // systolic_scoring_unit → online_softmax (score tiles — on-chip only)
    logic                          score_valid, score_ready;
    logic signed [ACC_WIDTH-1:0]   score_tile [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic [$clog2(SEQ_MAX):0]      score_row_base, score_col_base;

    // online_softmax → pv_multiply (probability tiles — on-chip only)
    logic                          prob_valid, prob_ready;
    logic [DATA_WIDTH-1:0]         prob_tile [0:TILE_SIZE-1][0:TILE_SIZE-1];
    logic [$clog2(SEQ_MAX):0]      prob_row_base, prob_col_base;
    logic signed [DATA_WIDTH-1:0]  rescale_factor [0:TILE_SIZE-1];

    // online_softmax → pv_multiply (normalisation, after last K tile)
    logic                          norm_valid;
    logic [ACC_WIDTH-1:0]          norm_l [0:TILE_SIZE-1];
    logic [$clog2(SEQ_MAX):0]      norm_row_base;

    // pv_multiply → output SRAM → off-chip write
    logic                          out_valid, out_ready;
    logic signed [DATA_WIDTH-1:0]  out_data [0:TILE_SIZE-1][0:D_HEAD_MAX-1];
    logic [$clog2(SEQ_MAX):0]      out_row_base;

    // Traffic counters from sub-units
    logic [63:0] sf_traffic_total;
    logic [63:0] pv_traffic_v, pv_traffic_o;

    // ─────────────────────────────────────────────────────────────────────
    // Sub-unit instantiation
    // ─────────────────────────────────────────────────────────────────────

    stream_fetcher #(
        .TILE_SIZE  (TILE_SIZE),
        .DATA_WIDTH (DATA_WIDTH),
        .D_HEAD_MAX (D_HEAD_MAX),
        .SEQ_MAX    (SEQ_MAX)
    ) u_stream_fetcher (
        .clk                (clk),
        .rst_n              (rst_n),
        .mem_addr           (mem_addr),
        .mem_rd_en          (mem_rd_en),
        .mem_valid          (mem_rd_valid),
        .mem_rdata          (mem_rdata),
        .cfg_q_base         (cfg_q_base),
        .cfg_k_base         (cfg_k_base),
        .cfg_v_base         (cfg_v_base),
        .cfg_seq_len        (cfg_seq_len),
        .cfg_d_head         (cfg_d_head),
        .cfg_start          (cfg_start),
        .q_valid            (q_valid),
        .q_data             (q_data),
        .q_ready            (q_ready),
        .k_valid            (k_valid),
        .k_data             (k_data),
        .k_ready            (k_ready),
        .v_valid            (v_valid),
        .v_tile             (v_tile),
        .v_ready            (v_ready),
        .traffic_total_bytes(sf_traffic_total),
        .done               (/* connected to busy logic below */)
    );

    systolic_scoring_unit #(
        .TILE_SIZE  (TILE_SIZE),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .SEQ_MAX    (SEQ_MAX),
        .D_HEAD_MAX (D_HEAD_MAX)
    ) u_systolic_scoring (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_seq_len    (cfg_seq_len),
        .cfg_d_head     (cfg_d_head),
        .q_valid        (q_valid),
        .q_data         (q_data),
        .q_ready        (q_ready),
        .k_valid        (k_valid),
        .k_data         (k_data),
        .k_ready        (k_ready),
        .score_valid    (score_valid),
        .score_tile     (score_tile),
        .score_row_base (score_row_base),
        .score_col_base (score_col_base),
        .score_ready    (score_ready),
        .traffic_q_bytes(/* internal */),
        .traffic_k_bytes(/* internal */)
    );

    online_softmax #(
        .TILE_SIZE  (TILE_SIZE),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .FRAC_BITS  (FRAC_BITS),
        .SEQ_MAX    (SEQ_MAX),
        .D_HEAD_MAX (D_HEAD_MAX)
    ) u_online_softmax (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_seq_len    (cfg_seq_len),
        .score_valid    (score_valid),
        .score_tile     (score_tile),
        .score_row_base (score_row_base),
        .score_col_base (score_col_base),
        .score_ready    (score_ready),
        .prob_valid     (prob_valid),
        .prob_tile      (prob_tile),
        .prob_row_base  (prob_row_base),
        .prob_col_base  (prob_col_base),
        .rescale_factor (rescale_factor),
        .prob_ready     (prob_ready),
        .norm_valid     (norm_valid),
        .norm_l         (norm_l),
        .norm_row_base  (norm_row_base)
    );

    pv_multiply #(
        .TILE_SIZE  (TILE_SIZE),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .FRAC_BITS  (FRAC_BITS),
        .SEQ_MAX    (SEQ_MAX),
        .D_HEAD_MAX (D_HEAD_MAX)
    ) u_pv_multiply (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_seq_len    (cfg_seq_len),
        .cfg_d_head     (cfg_d_head),
        .prob_valid     (prob_valid),
        .prob_tile      (prob_tile),
        .prob_row_base  (prob_row_base),
        .prob_col_base  (prob_col_base),
        .rescale_factor (rescale_factor),
        .prob_ready     (prob_ready),
        .norm_valid     (norm_valid),
        .norm_l         (norm_l),
        .norm_row_base  (norm_row_base),
        .v_valid        (v_valid),
        .v_tile         (v_tile),
        .v_row_base     (v_row_base),
        .v_ready        (v_ready),
        .out_valid      (out_valid),
        .out_data       (out_data),
        .out_row_base   (out_row_base),
        .out_ready      (out_ready),
        .traffic_v_bytes(pv_traffic_v),
        .traffic_o_bytes(pv_traffic_o)
    );

    // ─────────────────────────────────────────────────────────────────────
    // Output write-back: write O to off-chip memory
    // This is the ONLY write to off-chip memory in the entire pipeline
    // ─────────────────────────────────────────────────────────────────────

    logic [$clog2(D_HEAD_MAX):0] wr_col;
    logic wr_active;

    assign out_ready  = !wr_active || (mem_wr_en && !busy);
    assign mem_wr_en  = out_valid && out_ready;
    assign mem_wr_valid = out_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_col   <= '0;
            wr_active <= 1'b0;
            done     <= 1'b0;
            busy     <= 1'b0;
        end else begin
            if (cfg_start) begin
                busy <= 1'b1;
                done <= 1'b0;
            end

            if (out_valid && out_ready) begin
                wr_active  <= 1'b1;
                // Write TILE_SIZE elements per cycle (simplified: col 0 of each row)
                for (int r = 0; r < TILE_SIZE; r++)
                    mem_wdata[r] <= out_data[r][wr_col];

                mem_addr <= cfg_o_base + (out_row_base + 0) * cfg_d_head * 2
                                       + wr_col * TILE_SIZE * 2;

                if (wr_col + 1 >= cfg_d_head / TILE_SIZE) begin
                    wr_col    <= '0;
                    wr_active <= 1'b0;
                    // Check if last output tile
                    if (out_row_base + TILE_SIZE >= cfg_seq_len) begin
                        done <= 1'b1;
                        busy <= 1'b0;
                    end
                end else begin
                    wr_col <= wr_col + 1;
                end
            end
        end
    end

    // ─────────────────────────────────────────────────────────────────────
    // Traffic statistics aggregation
    // ─────────────────────────────────────────────────────────────────────

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stat_bytes_read    <= '0;
            stat_bytes_written <= '0;
            stat_total_bytes   <= '0;
            stat_cycles        <= '0;
            stat_mac_ops       <= '0;
        end else begin
            stat_bytes_read    <= sf_traffic_total;
            stat_bytes_written <= pv_traffic_o;
            stat_total_bytes   <= sf_traffic_total + pv_traffic_o;

            if (busy)
                stat_cycles <= stat_cycles + 1;

            // MAC ops: 2×N×N×d_head×H (per attention layer)
            // Updated when systolic array fires
            if (score_valid)
                stat_mac_ops <= stat_mac_ops +
                    (2 * TILE_SIZE * TILE_SIZE * cfg_d_head);
        end
    end

endmodule
