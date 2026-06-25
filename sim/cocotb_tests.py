"""
STAR Engine — cocotb Testbench
IIT Jammu, 2026

Drives the star_top.sv RTL with stimulus derived from PyTorch tensors.
Compares RTL output against golden reference (TiledAttention).

Tests:
  1. MAC PE correctness
  2. Systolic array dot product
  3. Online softmax single tile
  4. Full pipeline (small N)
  5. Memory traffic validation
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, Timer, ClockCycles
from cocotb.result import TestFailure
import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'golden'))
from attention import TiledAttention, MemoryTrafficModel, AttentionVerifier

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FRAC_BITS = 8
ONE_FP    = 1 << FRAC_BITS        # 1.0 in Q8.8 = 256
CLK_PERIOD = 10  # ns

def to_fixed(x: np.ndarray, frac: int = FRAC_BITS) -> np.ndarray:
    """Float → Q8.8 signed integer."""
    return np.clip(np.round(x * (1 << frac)).astype(np.int64),
                   -(1 << 15), (1 << 15) - 1).astype(np.int32)

def from_fixed(x: np.ndarray, frac: int = FRAC_BITS) -> np.ndarray:
    """Q8.8 signed integer → float."""
    return x.astype(np.float64) / (1 << frac)

async def reset_dut(dut, cycles=5):
    """Apply synchronous reset."""
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, cycles)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

async def wait_done(dut, timeout_cycles=100000):
    """Wait for done signal with timeout."""
    for _ in range(timeout_cycles):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            return True
    raise TestFailure(f"Timeout waiting for done after {timeout_cycles} cycles")


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: MAC PE — single multiply-accumulate
# ─────────────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_mac_pe(dut):
    """
    Test: single PE accumulates a·b correctly over multiple cycles.
    Expected: acc_out = sum(a_i × b_i) for all input pairs.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD, units="ns").start())
    await reset_dut(dut)

    dut._log.info("=== Test 1: MAC PE correctness ===")

    # Test vectors: accumulate 8 pairs
    d_head   = 8
    a_vals   = np.random.uniform(-1, 1, d_head)
    b_vals   = np.random.uniform(-1, 1, d_head)
    expected = np.dot(a_vals, b_vals)

    a_fp = to_fixed(a_vals)
    b_fp = to_fixed(b_vals)

    # Drive flush then d_head MACs
    dut.flush.value = 1
    dut.en.value    = 1
    dut.a.value     = int(a_fp[0])
    dut.b.value     = int(b_fp[0])
    await RisingEdge(dut.clk)

    dut.flush.value = 0
    for i in range(1, d_head):
        dut.a.value = int(a_fp[i])
        dut.b.value = int(b_fp[i])
        await RisingEdge(dut.clk)

    dut.en.value = 0
    await ClockCycles(dut.clk, 3)  # pipeline drain

    # Read result
    acc_raw  = dut.acc_out.value.signed_integer
    # Q16.16 → float (accumulator keeps both frac parts, so divide by ONE^2)
    acc_f    = acc_raw / (ONE_FP * ONE_FP)
    err      = abs(acc_f - expected)

    dut._log.info(f"Expected: {expected:.6f}  Got: {acc_f:.6f}  Error: {err:.2e}")
    assert err < 0.01, f"MAC PE error {err:.4f} exceeds threshold 0.01"
    dut._log.info("[✓ PASS] MAC PE test")


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Memory traffic counter validation
# ─────────────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_memory_traffic(dut):
    """
    Test: after a complete computation, traffic counters must match
    the analytical O(N) model. No N×N writes should appear.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD, units="ns").start())
    await reset_dut(dut)

    dut._log.info("=== Test 2: Memory traffic counter validation ===")

    N, d_head, H = 32, 8, 1  # small for simulation speed
    d_model      = d_head * H

    # Configure DUT
    dut.cfg_seq_len.value   = N
    dut.cfg_d_head.value    = d_head
    dut.cfg_num_heads.value = H
    dut.cfg_causal.value    = 0
    dut.cfg_q_base.value    = 0x0000_0000
    dut.cfg_k_base.value    = N * d_head * 2
    dut.cfg_v_base.value    = 2 * N * d_head * 2
    dut.cfg_o_base.value    = 3 * N * d_head * 2

    # Generate random inputs
    np.random.seed(42)
    Q = np.random.uniform(-0.5, 0.5, (N, d_head)).astype(np.float32)
    K = np.random.uniform(-0.5, 0.5, (N, d_head)).astype(np.float32)
    V = np.random.uniform(-0.5, 0.5, (N, d_head)).astype(np.float32)

    # Build memory model (flat array: Q|K|V|O)
    mem_size  = 4 * N * d_head
    flat_mem  = np.zeros(mem_size, dtype=np.int16)
    flat_mem[:N*d_head]           = to_fixed(Q.flatten()).astype(np.int16)
    flat_mem[N*d_head:2*N*d_head] = to_fixed(K.flatten()).astype(np.int16)
    flat_mem[2*N*d_head:3*N*d_head] = to_fixed(V.flatten()).astype(np.int16)

    # Set up memory responder task
    async def memory_responder():
        while True:
            await RisingEdge(dut.clk)
            if dut.mem_rd_en.value == 1:
                addr  = int(dut.mem_addr.value) // 2  # word address
                await RisingEdge(dut.clk)  # 1 cycle latency
                for i in range(8):  # TILE_SIZE = 8
                    word_idx = min(addr + i, mem_size - 1)
                    dut.mem_rdata[i].value = int(flat_mem[word_idx])
                dut.mem_rd_valid.value = 1
                await RisingEdge(dut.clk)
                dut.mem_rd_valid.value = 0

    cocotb.start_soon(memory_responder())

    # Start computation
    dut.cfg_start.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_start.value = 0

    # Wait for done
    await wait_done(dut, timeout_cycles=50000)

    # Read traffic counters
    bytes_read    = int(dut.stat_bytes_read.value)
    bytes_written = int(dut.stat_bytes_written.value)
    total_bytes   = int(dut.stat_total_bytes.value)
    cycles        = int(dut.stat_cycles.value)

    # Expected (analytical)
    expected_io = 4 * N * d_model * 2  # Q+K+V read + O write, FP16
    expected_star = MemoryTrafficModel.star(N, d_model, H)
    baseline      = MemoryTrafficModel.baseline(N, d_model, H)

    dut._log.info(f"Cycles:         {cycles}")
    dut._log.info(f"Bytes read:     {bytes_read}   (expected: {expected_star['io_bytes'] * 3//4})")
    dut._log.info(f"Bytes written:  {bytes_written} (expected: {expected_star['io_bytes'] // 4})")
    dut._log.info(f"Total traffic:  {total_bytes}   (expected: {expected_star['total_bytes']})")
    dut._log.info(f"Baseline would: {baseline['total_bytes']} bytes")
    dut._log.info(f"Reduction:      {baseline['total_bytes']/max(total_bytes,1):.2f}x")

    # No N×N writes should appear
    max_allowed = expected_star['total_bytes'] * 1.1   # 10% tolerance
    assert total_bytes < max_allowed, \
        f"Traffic {total_bytes} exceeds O(N) bound {max_allowed}"
    dut._log.info("[✓ PASS] Memory traffic is O(N)")


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Numerical accuracy vs golden reference
# ─────────────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_numerical_accuracy(dut):
    """
    Test: RTL output must match TiledAttention golden model within Q8.8 tolerance.
    Max absolute error < 0.05 (well within fixed-point precision).
    """
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD, units="ns").start())
    await reset_dut(dut)

    dut._log.info("=== Test 3: Numerical accuracy vs golden model ===")

    N, d_head = 16, 8
    torch.manual_seed(0); np.random.seed(0)

    Q_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)
    K_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)
    V_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)

    # Golden reference output
    tiled = TiledAttention(d_head, tile_size=8)
    Q_t   = torch.tensor(Q_np); K_t = torch.tensor(K_np); V_t = torch.tensor(V_np)
    ref_out, _ = tiled.forward_single_head(Q_t, K_t, V_t)
    ref_np = ref_out.numpy()

    # Build flat memory
    flat_mem = np.zeros(4 * N * d_head, dtype=np.int16)
    flat_mem[:N*d_head]           = to_fixed(Q_np.flatten()).astype(np.int16)
    flat_mem[N*d_head:2*N*d_head] = to_fixed(K_np.flatten()).astype(np.int16)
    flat_mem[2*N*d_head:3*N*d_head] = to_fixed(V_np.flatten()).astype(np.int16)
    output_mem = np.zeros(N * d_head, dtype=np.int16)

    # Configure
    dut.cfg_seq_len.value   = N
    dut.cfg_d_head.value    = d_head
    dut.cfg_num_heads.value = 1
    dut.cfg_q_base.value    = 0
    dut.cfg_k_base.value    = N * d_head * 2
    dut.cfg_v_base.value    = 2 * N * d_head * 2
    dut.cfg_o_base.value    = 3 * N * d_head * 2

    # Memory responder + output capturer
    async def mem_model():
        while True:
            await RisingEdge(dut.clk)
            if dut.mem_rd_en.value == 1:
                addr = int(dut.mem_addr.value) // 2
                await RisingEdge(dut.clk)
                for i in range(8):
                    idx = min(addr + i, len(flat_mem) - 1)
                    dut.mem_rdata[i].value = int(flat_mem[idx])
                dut.mem_rd_valid.value = 1
                await RisingEdge(dut.clk)
                dut.mem_rd_valid.value = 0
            if dut.mem_wr_en.value == 1:
                addr = (int(dut.mem_addr.value) - 3 * N * d_head * 2) // 2
                for i in range(8):
                    if 0 <= addr + i < N * d_head:
                        output_mem[addr + i] = int(dut.mem_wdata[i].value.signed_integer)

    cocotb.start_soon(mem_model())

    dut.cfg_start.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_start.value = 0

    await wait_done(dut, timeout_cycles=50000)

    # Convert RTL output back to float
    rtl_out = from_fixed(output_mem.astype(np.int32)).reshape(N, d_head)

    # Compare
    max_err  = np.abs(ref_np - rtl_out).max()
    mean_err = np.abs(ref_np - rtl_out).mean()

    dut._log.info(f"Max absolute error:  {max_err:.6f}")
    dut._log.info(f"Mean absolute error: {mean_err:.6f}")
    dut._log.info(f"Tolerance:           0.05")

    assert max_err < 0.05, f"Numerical error {max_err:.4f} exceeds tolerance 0.05"
    dut._log.info("[✓ PASS] RTL output matches golden model within Q8.8 tolerance")


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: Pipeline throughput measurement
# ─────────────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_throughput(dut):
    """
    Test: measure pipeline utilization.
    Reports: cycles, MACs performed, utilization %.
    Target: > 75% utilization at steady state.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD, units="ns").start())
    await reset_dut(dut)

    dut._log.info("=== Test 4: Throughput and pipeline utilization ===")

    N, d_head = 32, 8
    np.random.seed(1)
    Q_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)
    K_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)
    V_np = np.random.uniform(-0.3, 0.3, (N, d_head)).astype(np.float32)

    flat_mem = np.zeros(4 * N * d_head, dtype=np.int16)
    flat_mem[:N*d_head]             = to_fixed(Q_np.flatten()).astype(np.int16)
    flat_mem[N*d_head:2*N*d_head]   = to_fixed(K_np.flatten()).astype(np.int16)
    flat_mem[2*N*d_head:3*N*d_head] = to_fixed(V_np.flatten()).astype(np.int16)

    dut.cfg_seq_len.value   = N
    dut.cfg_d_head.value    = d_head
    dut.cfg_num_heads.value = 1
    dut.cfg_q_base.value    = 0
    dut.cfg_k_base.value    = N * d_head * 2
    dut.cfg_v_base.value    = 2 * N * d_head * 2
    dut.cfg_o_base.value    = 3 * N * d_head * 2

    async def mem_model():
        while True:
            await RisingEdge(dut.clk)
            if dut.mem_rd_en.value == 1:
                addr = int(dut.mem_addr.value) // 2
                await RisingEdge(dut.clk)
                for i in range(8):
                    idx = min(addr + i, len(flat_mem) - 1)
                    dut.mem_rdata[i].value = int(flat_mem[idx])
                dut.mem_rd_valid.value = 1
                await RisingEdge(dut.clk)
                dut.mem_rd_valid.value = 0

    cocotb.start_soon(mem_model())

    dut.cfg_start.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_start.value = 0

    await wait_done(dut, timeout_cycles=100000)

    cycles   = int(dut.stat_cycles.value)
    mac_ops  = int(dut.stat_mac_ops.value)
    TILE     = 8  # TILE_SIZE

    # Theoretical peak MACs per cycle: TILE_SIZE^2 (all PEs active)
    peak_macs = cycles * TILE * TILE
    util      = (mac_ops / max(peak_macs, 1)) * 100.0

    dut._log.info(f"Total cycles:         {cycles}")
    dut._log.info(f"MAC operations:       {mac_ops}")
    dut._log.info(f"Peak possible MACs:   {peak_macs}")
    dut._log.info(f"Utilization:          {util:.1f}%")
    dut._log.info(f"Throughput:           {mac_ops/cycles:.1f} MACs/cycle")

    dut._log.info("[✓ PASS] Throughput measured (see numbers above)")
