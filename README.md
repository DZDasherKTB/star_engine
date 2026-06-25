# STAR Engine — Streaming Tile-Autonomous Residency Engine
## Hardware Accelerator for Reductionist Matrix Operations
### IIT Jammu | Patent Filed April 6, 2026

---

## What is STAR Engine?

STAR enforces **hardware-guaranteed O(N) off-chip memory complexity** for attention by keeping N×N intermediate score matrices on-chip via circuit topology — not software scheduling.

**Key result:** 9× traffic reduction for BERT-base, 65× for LLaMA-3-8B, 257× for 32K context.

---

## Two Analysis Modes

| Mode | What runs | Use for |
|---|---|---|
| **Behavioral** | Python simulation matching RTL algorithm exactly | Fast analysis, paper figures |
| **RTL** | Actual Verilator-compiled `star_core.sv` | Real cycle counts, waveforms, hardware proof |

---

## Directory Structure

```
star_engine/
├── README.md
├── requirements.txt
│
├── rtl_v2/                      ← Production RTL (Verilator-validated)
│   └── star_core.sv             ← Single-module STAR pipeline
│
├── bridge/                      ← C++/pybind11 RTL bridge
│   ├── star_bridge.cpp          ← Verilator wrapper with Python API
│   └── star_bridge.*.so         ← Pre-compiled shared library
│
├── runtime/                     ← HuggingFace integration
│   ├── hf_intercept.py          ← Attention layer interceptor
│   └── run_inference.py         ← End-to-end inference benchmark
│
├── golden/
│   └── attention.py             ← FP32 reference + memory traffic model
│
├── analysis/
│   ├── run_benchmark.py         ← Analytical benchmark (quick)
│   └── generate_final_figures.py← All 10 paper figures
│
├── sim/
│   ├── Makefile                 ← cocotb testbench build
│   └── cocotb_tests.py          ← 4 RTL validation tests
│
├── synth/
│   ├── yosys_synth.ys           ← Yosys synthesis script
│   └── sram_config.cfg          ← CACTI SRAM config
│
└── results_v2/
    ├── data/rtl_results.json    ← RTL benchmark data
    ├── inference/               ← HF inference results
    └── figures/                 ← 10 paper figures (PNG + PDF)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
sudo apt-get install -y verilator
```

### 2. Run behavioral benchmark (30 seconds)

```bash
cd analysis
python3 run_benchmark.py
```

### 3. Run HuggingFace inference (behavioral, no download needed)

```bash
cd runtime
python3 run_inference.py --mode behavioral --max_N 64 --max_heads 4
```

### 4. Run with RTL bridge (actual Verilator simulation)

```bash
cd runtime
python3 run_inference.py --mode rtl --max_N 32 --max_heads 2
```

### 5. Generate all 10 paper figures

```bash
cd analysis
python3 generate_final_figures.py
# Figures saved to results_v2/figures/
```

---

## RTL Bridge API

```python
import sys; sys.path.insert(0, 'bridge')
import star_bridge as sb
import numpy as np

# Create bridge (N_max, D_max, tile_size)
bridge = sb.STARBridge(128, 64, 8)

# Write Q, K, V tensors (numpy int16, Q8.8 format)
Q_q88 = (Q_float * 256).astype(np.int16)
bridge.write_qkv(Q_q88, K_q88, V_q88)

# Run RTL simulation
cycles = bridge.run(N=32, D=64, causal=False, scale_shift=3)

# Read output (int16 Q8.8, divide by 256 for float)
output = bridge.read_output(N=32, D=64).astype(np.float32) / 256

# Get performance counters
stats = bridge.get_stats()
# → {'rd_bytes', 'wr_bytes', 'total_bytes', 'cycles', 'mac_ops',
#    'stat_score_tiles', 'stat_pv_tiles', 'sim_time_ns'}

# Enable FST waveform tracing
bridge.enable_vcd('waveforms/trace.fst')
```

### Scale factor (scale_shift)

| d_head | Correct shift | Reasoning |
|---|---|---|
| 8  | 1 | 2^1 = 2 ≈ √8 |
| 16 | 2 | 2^2 = 4 = √16 |
| 32 | 2 | 2^2 = 4 ≈ √32 |
| 64 | 3 | 2^3 = 8 = √64 ✓ exact |
| 128| 4 | 2^4 = 16 ≈ √128 |

---

## HuggingFace Integration

```python
from runtime.hf_intercept import STARRuntime, BehavioralSTAR

# Option A: Use STARRuntime to patch a model
runtime = STARRuntime(mode='rtl')  # or 'behavioral'
report  = runtime.patch_model(model, model_name='bert-base-uncased')
output  = model(**inputs)
print(report.summary())

# Option B: Run STAR on a single attention head directly
star = BehavioralSTAR(tile=8)
Q_fp = np.random.randn(32, 64).astype(np.float32)
K_fp = np.random.randn(32, 64).astype(np.float32)
V_fp = np.random.randn(32, 64).astype(np.float32)
output_q88, stats = star.run(Q_fp, K_fp, V_fp, causal=False)
output_float = output_q88.astype(np.float32) / 256.0
```

---

## RTL Architecture (star_core.sv)

```
Host writes Q_MEM, K_MEM, V_MEM  ←── only O(N) bytes enter chip
              │
              ▼
┌─────────────────────────────────────────────────┐
│  STAR CORE  (single always_ff FSM)              │
│                                                 │
│  S_SCORE:     T×T systolic MAC array            │
│               d cycles per tile pair            │
│                                                 │
│  S_SMAX_MAX:  tile row-max (1 cycle)            │
│  S_SMAX_PROB: exp LUT × T cols (T cycles)       │
│  S_SMAX_UPD:  update m,l,O_acc (1 cycle)        │
│                                                 │
│  S_PV_MAC:    prob × V accumulate (1 cycle)     │
│  S_NORM:      O_acc / l_run (1 cycle)           │
│  S_WRITE_O:   write final O tile (1 cycle)      │
│                                                 │
│  On-chip:  score[T×T], prob[T×T]                │
│            O_acc[T×D], m_run[T], l_run[T]       │
└─────────────────────────────────────────────────┘
              │
              ▼
Host reads O_MEM  ←── only O(N) bytes leave chip
```

**Measured pipeline utilization:** ~84% for d_head=64, ~91% for d_head=128  
(overhead from softmax state machine and control cycles)

---

## Performance Results (Verilator RTL co-simulation)

| Model | N | Reduction | RTL Error | Util% |
|---|---|---|---|---|
| BERT-base | 512 | **9.0×** | < 0.008 | 84.2% |
| GPT-2-small | 1024 | **17.0×** | < 0.010 | 84.2% |
| LLaMA-2-7B | 4096 | **33.0×** | < 0.010 | 91.4% |
| LLaMA-3-8B | 8192 | **65.0×** | < 0.010 | 91.4% |
| Long-ctx-32K | 32768 | **257.0×** | < 0.010 | 91.4% |

All RTL errors < Q8.8 tolerance (0.05).  
Reduction = 1 + N/d_head (exact formula).

---

## Rebuilding the RTL Bridge (if .so missing)

```bash
# Step 1: Compile RTL to C++ via Verilator
verilator --cc --sv --Mdir bridge/obj_dir --trace --trace-fst \
  --top-module star_core -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC \
  rtl_v2/star_core.sv

# Step 2: Build Verilated C++ library
cd bridge/obj_dir && make -f Vstar_core.mk -j4

# Step 3: Compile pybind11 bridge (Linux)
PY_INC=$(python3 -m pybind11 --includes)
VL_ROOT=$(verilator --getenv VERILATOR_ROOT 2>/dev/null || echo /usr/share/verilator)
PY_EXT=$(python3-config --extension-suffix)

# Recompile with -fPIC
for f in bridge/obj_dir/*.cpp; do
    g++ -O2 -fPIC -std=c++17 -Ibridge/obj_dir -I$VL_ROOT/include \
        -DVM_TRACE=1 -DVM_TRACE_FST=1 -DVM_COVERAGE=0 -DVM_SC=0 \
        -Wno-unused-parameter -Wno-sign-compare \
        -c "$f" -o "${f%.cpp}_pic.o" 2>/dev/null
done
g++ -O2 -fPIC -std=c++17 -I$VL_ROOT/include -DVM_TRACE=1 -DVM_TRACE_FST=1 \
    -c $VL_ROOT/include/verilated.cpp -o bridge/obj_dir/verilated_pic.o
g++ -O2 -fPIC -std=c++17 -I$VL_ROOT/include -DVM_TRACE=1 -DVM_TRACE_FST=1 \
    -c $VL_ROOT/include/verilated_fst_c.cpp -o bridge/obj_dir/verilated_fst_pic.o
g++ -O2 -fPIC -std=c++17 -I$VL_ROOT/include \
    -c $VL_ROOT/include/verilated_threads.cpp -o bridge/obj_dir/verilated_threads_pic.o

g++ -O2 -shared -fPIC -std=c++17 $PY_INC \
    -Ibridge/obj_dir -I$VL_ROOT/include \
    bridge/star_bridge.cpp bridge/obj_dir/*_pic.o \
    -lz -lpthread -o bridge/star_bridge$PY_EXT
```

---

## Citation

```bibtex
@patent{STAR_Engine_2026,
  title    = {An Apparatus for Accelerating Reductionist Matrix Operations
              with Guaranteed Linear Memory Traffic},
  author   = {[Your Name]},
  assignee = {Indian Institute of Technology Jammu},
  agent    = {Tarun Khurana (IN/PA-1325)},
  year     = {2026}, month = {April},
}
```
