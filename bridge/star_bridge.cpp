// star_bridge.cpp — pybind11 bridge: Python ↔ Verilated star_core
// IIT Jammu 2026
//
// Exposes:
//   STARBridge(N_MAX, D_MAX, tile_size)
//   .write_qkv(q, k, v)     — numpy int16 arrays [N, D]
//   .run(N, D, causal)       — run RTL until done, returns cycle count
//   .read_output()           — numpy int16 [N, D]
//   .get_stats()             — dict of traffic / cycle / MAC counts
//   .enable_vcd(path)        — write FST waveform to path
//   .reset()                 — hard reset
//   .clock_cycles(n)         — tick n clock cycles (for fine-grained control)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

// Verilator headers
#include "Vstar_core.h"
#include "verilated.h"
#include "verilated_fst_c.h"

#include <memory>
#include <string>
#include <stdexcept>
#include <cstring>
#include <cmath>

namespace py = pybind11;

// ── Parameters must match RTL parameters ─────────────────────────────────────
static constexpr int N_MAX_DEFAULT = 128;
static constexpr int D_MAX_DEFAULT = 64;
static constexpr int T_DEFAULT     = 8;

class STARBridge {
public:
    STARBridge(int n_max = N_MAX_DEFAULT,
               int d_max = D_MAX_DEFAULT,
               int tile  = T_DEFAULT)
        : n_max_(n_max), d_max_(d_max), tile_(tile),
          sim_time_(0), vcd_enabled_(false)
    {
        ctx_  = std::make_unique<VerilatedContext>();
        dut_  = std::make_unique<Vstar_core>(ctx_.get(), "star_core");
        tracer_ = nullptr;

        // Initial reset
        dut_->rst_n = 0;
        dut_->start = 0;
        dut_->cfg_N = 0;
        dut_->cfg_D = 0;
        dut_->cfg_causal = 0;
        dut_->cfg_scale_shift = 3;
        tick(5);  // hold reset for 5 cycles
        dut_->rst_n = 1;
        tick(2);
    }

    ~STARBridge() {
        if (tracer_) { tracer_->close(); }
    }

    // ── Enable FST waveform tracing ───────────────────────────────────────────
    void enable_vcd(const std::string& path) {
        ctx_->traceEverOn(true);
        tracer_ = std::make_unique<VerilatedFstC>();
        dut_->trace(tracer_.get(), 99);
        tracer_->open(path.c_str());
        vcd_enabled_ = true;
    }

    // ── Write Q, K, V tensors (numpy int16 [N, D]) ───────────────────────────
    void write_qkv(
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> q,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> k,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> v)
    {
        auto qi = q.unchecked<2>();
        auto ki = k.unchecked<2>();
        auto vi = v.unchecked<2>();

        int N = (int)q.shape(0);
        int D = (int)q.shape(1);
        if (N > n_max_) throw std::runtime_error("N exceeds N_MAX");
        if (D > d_max_) throw std::runtime_error("D exceeds D_MAX");

        for (int row = 0; row < N; row++)
            for (int col = 0; col < D; col++) {
                int idx = row * d_max_ + col;
                dut_->Q_MEM[idx] = qi(row, col);
                dut_->K_MEM[idx] = ki(row, col);
                dut_->V_MEM[idx] = vi(row, col);
            }
    }

    // ── Run RTL until done signal, return actual cycle count ─────────────────
    int64_t run(int N, int D, bool causal = false, int scale_shift = 3,
                int timeout_cycles = 2000000) {
        dut_->cfg_N           = (uint16_t)N;
        dut_->cfg_D           = (uint16_t)D;
        dut_->cfg_causal      = causal ? 1 : 0;
        dut_->cfg_scale_shift = (uint8_t)scale_shift;

        // Pulse start for one cycle
        dut_->start = 1;
        tick(1);
        dut_->start = 0;

        int64_t cycles = 0;
        while (!dut_->done && cycles < timeout_cycles) {
            tick(1);
            cycles++;
        }
        if (cycles >= timeout_cycles)
            throw std::runtime_error("RTL simulation timeout — increase timeout_cycles");

        // One more tick to latch done
        tick(1);
        return cycles;
    }

    // ── Read output tensor (numpy int16 [N, D]) ───────────────────────────────
    py::array_t<int16_t> read_output(int N, int D) {
        auto result = py::array_t<int16_t>({N, D});
        auto r = result.mutable_unchecked<2>();
        for (int row = 0; row < N; row++)
            for (int col = 0; col < D; col++)
                r(row, col) = dut_->O_MEM[row * d_max_ + col];
        return result;
    }

    // ── Get performance statistics ────────────────────────────────────────────
    py::dict get_stats() {
        py::dict d;
        d["rd_bytes"]    = (int64_t)dut_->stat_rd_bytes;
        d["wr_bytes"]    = (int64_t)dut_->stat_wr_bytes;
        d["total_bytes"] = (int64_t)(dut_->stat_rd_bytes + dut_->stat_wr_bytes);
        d["cycles"]      = (int64_t)dut_->stat_cycles;
        d["mac_ops"]         = (int64_t)dut_->stat_mac_ops;
        d["stat_score_tiles"] = (int64_t)dut_->stat_score_tiles;
        d["stat_pv_tiles"]    = (int64_t)dut_->stat_pv_tiles;
        d["sim_time_ns"]     = (int64_t)sim_time_;
        return d;
    }

    // ── Raw clock tick control ────────────────────────────────────────────────
    void clock_cycles(int n) { tick(n); }

    // ── Hard reset ───────────────────────────────────────────────────────────
    void reset() {
        dut_->rst_n = 0;
        tick(5);
        dut_->rst_n = 1;
        tick(2);
    }

    // ── Read a single output word (for debugging) ─────────────────────────────
    int16_t read_o_word(int idx) {
        if (idx >= n_max_ * d_max_) throw std::runtime_error("Index out of range");
        return (int16_t)dut_->O_MEM[idx];
    }

    bool is_busy() { return dut_->busy; }
    bool is_done() { return dut_->done; }

private:
    std::unique_ptr<VerilatedContext> ctx_;
    std::unique_ptr<Vstar_core>       dut_;
    std::unique_ptr<VerilatedFstC>    tracer_;
    int n_max_, d_max_, tile_;
    vluint64_t sim_time_;
    bool vcd_enabled_;

    void tick(int n = 1) {
        for (int i = 0; i < n; i++) {
            // Rising edge
            dut_->clk = 1;
            dut_->eval();
            if (tracer_) tracer_->dump(sim_time_);
            sim_time_ += 5;

            // Falling edge
            dut_->clk = 0;
            dut_->eval();
            if (tracer_) tracer_->dump(sim_time_);
            sim_time_ += 5;
        }
    }
};

// ── pybind11 module definition ────────────────────────────────────────────────
PYBIND11_MODULE(star_bridge, m) {
    m.doc() = "STAR Engine RTL bridge — Verilator-backed Python API";

    py::class_<STARBridge>(m, "STARBridge")
        .def(py::init<int, int, int>(),
             py::arg("n_max") = N_MAX_DEFAULT,
             py::arg("d_max") = D_MAX_DEFAULT,
             py::arg("tile")  = T_DEFAULT,
             "Create STAR Engine RTL simulator. n_max/d_max must match RTL parameters.")
        .def("write_qkv",    &STARBridge::write_qkv,
             py::arg("q"), py::arg("k"), py::arg("v"),
             "Write Q, K, V tensors to RTL memory (numpy int16 [N, D])")
        .def("run",          &STARBridge::run,
             py::arg("N"), py::arg("D"),
             py::arg("causal") = false,
             py::arg("scale_shift") = 3,
             py::arg("timeout_cycles") = 2000000,
             "Run RTL until done. Returns actual cycle count.")
        .def("read_output",  &STARBridge::read_output,
             py::arg("N"), py::arg("D"),
             "Read output tensor after run() completes (numpy int16 [N, D])")
        .def("get_stats",    &STARBridge::get_stats,
             "Get traffic/cycle/MAC statistics dict")
        .def("enable_vcd",   &STARBridge::enable_vcd,
             py::arg("path"),
             "Enable FST waveform tracing to file path")
        .def("clock_cycles", &STARBridge::clock_cycles,
             py::arg("n"),
             "Manually tick n clock cycles")
        .def("reset",        &STARBridge::reset,
             "Hard reset the RTL")
        .def("is_busy",      &STARBridge::is_busy)
        .def("is_done",      &STARBridge::is_done);
}
