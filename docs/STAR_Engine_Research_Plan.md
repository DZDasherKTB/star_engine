# STAR Engine — Research Paper Simulation & Publication Roadmap
**IIT Jammu | Hardware Acceleration for Reductionist Matrix Operations**
*Prepared: May 2026*

---

## Executive Summary

This document outlines the complete simulation strategy, experimental methodology, measurable results, and paper structure required to publish the STAR Engine architecture at a top-tier hardware venue (DAC, MICRO, ISCA, FCCM, or IEEE TCAD).

---

## Part 1: Tool Stack & Simulation Infrastructure

### 1.1 RTL Implementation Layer

**Language:** SystemVerilog (industry standard, accepted by all synthesis tools)

**Module hierarchy to implement:**
```
star_top.sv                   ← Top-level integration
├── stream_fetcher.sv         ← DMA engine + buffer controller
│   ├── dma_engine.sv
│   ├── buffer_controller.sv
│   └── sram_bank.sv          ← Parameterizable SRAM model
├── star_engine.sv            ← STAR pipeline
│   ├── systolic_scoring.sv   ← Systolic array (parameterizable NxN)
│   │   └── mac_pe.sv         ← Single multiply-accumulate PE
│   ├── online_softmax.sv     ← Running max/sum logic
│   │   ├── exp_unit.sv       ← Piecewise-linear exp approximation
│   │   └── norm_unit.sv      ← Single-pass normalization
│   └── pv_multiply.sv        ← Probability × Value unit
│       ├── mac_array.sv
│       └── output_accum.sv
└── tb_star_top.sv            ← Top-level testbench
```

**Parameterization (critical for design space exploration):**
- `SEQ_LEN` — sequence length N (128 to 16384)
- `D_MODEL` — embedding dimension (64 to 4096)
- `NUM_HEADS` — attention heads (1 to 64)
- `TILE_SIZE` — systolic tile dimension (8 to 64)
- `DATA_WIDTH` — FP16 / BF16 / FP8 / BFP (Block Floating Point)
- `SRAM_BANKS` — number of parallel SRAM banks (2 to 16)

### 1.2 Simulation Tools

| Tool | Purpose | Cost | Notes |
|---|---|---|---|
| **Verilator** | Cycle-accurate RTL simulation | Free | Industry-grade, 10-100x faster than Icarus |
| **Icarus Verilog** | Functional RTL verification | Free | Good for debugging individual modules |
| **cocotb** | Python-based testbench framework | Free | Lets you drive RTL with PyTorch tensors directly |
| **GTKWave** | Waveform inspection | Free | Debug pipeline stalls, timing |
| **Synopsys Design Compiler** (or **Yosys**) | Logic synthesis → gate count, timing | Licensed (Yosys free) | Critical for area/power numbers |
| **CACTI 7.0** | SRAM area + power estimation | Free | Used in ISCA/MICRO papers routinely |
| **McPAT** | Full chip power/area modeling | Free | Cross-validate CACTI numbers |
| **OpenROAD** | Open-source place-and-route | Free | For open-source ASIC flow |
| **Synopsys PrimeTime** | Timing closure + power analysis | Licensed | If available at IIT Jammu |

**Recommended minimum stack (no licenses needed):**
Verilator + cocotb + Yosys + CACTI + McPAT → sufficient for a publishable paper

### 1.3 Golden Reference (Numerical Correctness Baseline)

Before any hardware simulation, implement a Python/PyTorch golden model:

```python
# golden_attention.py
import torch
import torch.nn.functional as F

def golden_attention(Q, K, V, scale=None):
    """Standard scaled dot-product attention — ground truth"""
    d_k = Q.shape[-1]
    if scale is None:
        scale = d_k ** -0.5
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # N×N materialized
    probs = F.softmax(scores, dim=-1)
    output = torch.matmul(probs, V)
    return output, scores, probs

def star_reference_attention(Q, K, V, tile_size=64):
    """Online softmax tiled reference — matches STAR hardware behavior"""
    # Implements flash-attention style tiled computation in Python
    # Used as numerical reference for RTL output comparison
    ...
```

RTL outputs must match golden reference within acceptable numerical error:
- FP16: max absolute error < 1e-3
- BFP (4-bit mantissa): max absolute error < 5e-2 (acceptable for attention)

---

## Part 2: Simulation Experiments & Metrics

### 2.1 Primary Metric: Off-chip Memory Traffic

**Definition:**
```
T_mem = bytes_read_from_HBM + bytes_written_to_HBM
```

**Measurement method:**
- Instrument RTL with memory access counters
- Count every DMA read/write transaction in simulation
- Compare against analytical model from patent spec

**Expected results table (reproduce from patent + extend):**

| Model Config | N | d_model | H | Baseline T_mem | STAR T_mem | Reduction |
|---|---|---|---|---|---|---|
| BERT-tiny | 128 | 128 | 2 | ~0.21 MB | ~0.02 MB | ~10x |
| BERT-base | 512 | 768 | 12 | ~21.75 MB | ~3.00 MB | **7.25x** |
| BERT-large | 512 | 1024 | 16 | ~33.5 MB | ~4.0 MB | ~8.4x |
| GPT-2 small | 1024 | 768 | 12 | ~82 MB | ~6.0 MB | ~13.7x |
| GPT-2 medium | 1024 | 1024 | 16 | ~128 MB | ~8.0 MB | ~16x |
| LLaMA-2 7B (1 layer) | 2048 | 4096 | 32 | ~1.07 GB | ~32 MB | ~33x |
| LLaMA-2 7B long ctx | 4096 | 4096 | 32 | ~4.29 GB | ~64 MB | ~67x |
| LLaMA-3 8B | 8192 | 4096 | 32 | ~24.31 GB | ~256 MB | **97.3x** |
| Mistral 7B (8K ctx) | 8192 | 4096 | 32 | ~24.31 GB | ~256 MB | ~97x |
| Long-context 32K | 32768 | 4096 | 32 | ~388 GB | ~1 GB | ~388x |

The reduction ratio grows with N — this IS the core contribution.

### 2.2 Secondary Metric: Latency (Cycles)

**Measurement method:**
- Cycle counter instrumented in RTL testbench
- Measure: first Q/K/V input to last output token written

**What to compare against:**
- GPU baseline: profiled using NVIDIA Nsight on A100 (if available) or analytical model from published data
- ELSA (ISCA 2021), A3 (MICRO 2020), SpAtten (HPCA 2021) — prior art accelerators

**Expected result:** STAR achieves sustained pipeline throughput once filled; latency for long sequences dominated by streaming bandwidth, not compute.

### 2.3 Tertiary Metric: Area & Power (Post-Synthesis)

**From Yosys synthesis (ASIC @ 45nm/28nm via standard cell library):**
- Total gate count (kGE — kilo Gate Equivalents)
- Critical path delay (ns) → maximum clock frequency
- Dynamic + leakage power (mW)

**From CACTI 7.0:**
- On-chip SRAM area (mm²) for different tile sizes
- SRAM read/write energy per access (pJ)

**Target claims:**
```
Area:  < 5 mm² at 28nm for 64×64 systolic array
Power: < 500 mW at 1 GHz
Freq:  > 500 MHz (target 1 GHz)
```

**Energy efficiency metric (most cited in hardware papers):**
```
η = (TOPS/W) = Throughput (tera-ops/sec) / Power (W)
```

### 2.4 Throughput & Utilization

```
Throughput (GOPS) = (2 × N² × d_model × H) / (Latency_cycles / Freq)

Arithmetic Intensity = FLOPs / bytes_off_chip
  → STAR: Linear O(N), high intensity
  → Baseline GPU: Quadratic O(N²), low intensity for long N
```

**Peak utilization of systolic array:**
- Measure: (actual MACs performed) / (peak MACs possible × cycles)
- Target: >80% utilization (comparable to SystolicAttention paper)

### 2.5 Numerical Accuracy (Often Overlooked, Critical for Reviewers)

Compare STAR RTL output against golden PyTorch FP32:
- Perplexity on WikiText-103 using BERT-base attention replaced with STAR
- BLEU score preservation (translation tasks)
- Answer accuracy on SQuAD (question answering)

**Claim:** STAR output is bit-equivalent to FlashAttention-2 within FP16 numerical tolerance.

---

## Part 3: Model-Specific Benchmark Configurations

### 3.1 BERT Family (Encoder, Fixed Sequence)

| Parameter | BERT-base | BERT-large |
|---|---|---|
| Layers | 12 | 24 |
| d_model | 768 | 1024 |
| Heads | 12 | 16 |
| d_head | 64 | 64 |
| Max sequence | 512 | 512 |
| Task | Classification, QA | Classification, QA |

**Why include:** Well-understood baseline, tons of prior hardware papers use it, easy to compare.

### 3.2 GPT-2 (Decoder, Autoregressive)

| Parameter | GPT-2 small | GPT-2 medium | GPT-2 XL |
|---|---|---|---|
| Layers | 12 | 24 | 48 |
| d_model | 768 | 1024 | 1600 |
| Heads | 12 | 16 | 25 |
| Max sequence | 1024 | 1024 | 1024 |

**Why include:** Classic causal LM, decoder-only tests causal masking in STAR.

### 3.3 LLaMA-2/3 (Long Context, Most Impactful)

| Parameter | LLaMA-2 7B | LLaMA-3 8B |
|---|---|---|
| Layers | 32 | 32 |
| d_model | 4096 | 4096 |
| Heads | 32 | 32 |
| GQA groups | 1 (MHA) | 8 (GQA) |
| Context | 4096 / 8192 | 8192 |

**Why include:** This is where STAR's gains are most dramatic (97x reduction). These numbers headline the paper.

### 3.4 Mistral 7B (Grouped Query Attention — Extension Claim)

Mistral uses GQA (Grouped Query Attention) where K and V heads are shared. STAR's architecture must be extended slightly to handle GQA — this becomes a novel architectural contribution.

### 3.5 Scaling Law Experiment

Sweep N from 128 to 32768, plot memory traffic, latency, and energy:
- This generates the key Figure 3 analog (your patent already has this conceptually)
- Also plot Arithmetic Intensity (Roofline model analysis)

---

## Part 4: What Can Be Claimed in the Paper

### 4.1 Primary Contribution Claims

**Claim C1 (Architecture):**
"We present STAR, a pipelined dataflow ASIC that enforces hardware-guaranteed on-chip residency of N×N attention matrices, achieving O(N) off-chip communication complexity by design rather than by software scheduling."

**Claim C2 (Memory traffic reduction):**
"STAR reduces off-chip memory traffic by 7.25x for BERT-base (N=512) and 97.3x for LLaMA-3-8B at N=8192 compared to multi-kernel GPU baselines."

**Claim C3 (Scaling):**
"Unlike software-based approaches (FlashAttention), STAR's linear memory scaling is guaranteed by circuit topology regardless of model size, sequence length, or software stack."

**Claim C4 (Energy):**
"STAR achieves [X] TOPS/W, representing [Y]x improvement over A100 GPU for long-context attention, primarily by eliminating repeated HBM round-trips."

**Claim C5 (Generalization — strongest differentiator):**
"The STAR architecture generalizes beyond self-attention to arbitrary reductionist matrix operations — matrix multiplications that reduce N×N intermediate state to lower-dimensional outputs — including recommendation systems and RL policy updates."

### 4.2 Secondary Claims

- BFP (Block Floating Point) storage reduces on-chip SRAM requirements by 2-4x without accuracy loss (demonstrate with perplexity experiments)
- Double-buffered DMA achieves >95% compute utilization (demonstrate with cycle-level pipeline utilization trace)
- STAR handles GQA and MHA uniformly through parameterization

### 4.3 What NOT to Claim

- Do not claim ASIC fabrication results — you don't have a chip
- Do not claim real LLM inference speed without fabrication
- Do not claim superiority over FlashAttention-3 directly (claim superiority over multi-kernel GPU baseline; position STAR as complementary to FA)
- Do not claim the architecture is novel in all sub-components — the novelty is the specific combination and hardware-level guarantee

---

## Part 5: Experimental Baselines to Beat

You must compare against these in the paper:

| Baseline | Type | Source |
|---|---|---|
| Standard GPU attention (PyTorch) | Software | Measured / Published |
| FlashAttention-2 | Optimized software | Dao et al., 2023 |
| A3 (Adaptive Attention Acceleration) | Hardware | MICRO 2020 |
| ELSA | Hardware | ISCA 2021 |
| SpAtten | Hardware | HPCA 2021 |
| FLASH-D (ASIC) | Hardware | Arxiv May 2025 |
| SystolicAttention | Hardware | Arxiv Jul 2025 |

For baselines without public RTL, use published area/power/throughput numbers and cite them directly — this is standard practice.

---

## Part 6: Paper Structure

### Recommended Venue Targets (in priority order)

1. **DAC 2027** (Design Automation Conference) — Deadline ~Nov 2026. Perfect fit.
2. **DATE 2027** (Design, Automation & Test in Europe) — Deadline ~Sep 2026.
3. **FCCM 2027** (Field-Programmable Custom Computing Machines) — If you add FPGA results.
4. **IEEE TCAD** (Transactions on CAD) — Journal, rolling deadline. Good for extended version.
5. **ISCA / MICRO 2027** — Ambitious but possible if results are strong.

### Paper Outline

```
1. Introduction (1.5 pages)
   - Motivation: memory wall in long-context transformers
   - Key insight: hardware-guaranteed vs software-managed residency
   - Contributions (bulleted)

2. Background & Motivation (1 page)
   - Scaled dot-product attention
   - Memory complexity analysis
   - Roofline analysis showing attention is memory-bound

3. STAR Architecture (2.5 pages)
   - System overview (Fig 1 from patent, improved)
   - Stream fetcher with DMA + double buffering
   - Systolic scoring unit (systolic array detail)
   - Online softmax logic (algorithm + hardware)
   - PV multiplication unit
   - BFP compression scheme
   - Pipeline timing diagram (new figure)

4. Implementation (1 page)
   - RTL parameters table
   - Synthesis setup (technology node, constraints)
   - CACTI SRAM configuration

5. Evaluation (3 pages)
   - 5.1 Memory traffic (main result — Fig 3 analog)
   - 5.2 Latency & throughput breakdown
   - 5.3 Area & power (synthesis results)
   - 5.4 Energy efficiency (TOPS/W comparison table)
   - 5.5 Numerical accuracy (perplexity / task accuracy)
   - 5.6 Design space exploration (tile size sweep)
   - 5.7 Generalization experiments (non-attention reductionist ops)

6. Related Work (0.5 pages)
   - Position carefully vs FlashAttention, SystolicAttention, FLASH-D

7. Conclusion (0.25 pages)
```

---

## Part 7: Implementation Timeline

### Phase 1 — Foundation (Months 1-2)
- [ ] PyTorch golden model (tiled attention, online softmax)
- [ ] cocotb testbench framework setup
- [ ] `mac_pe.sv` — single PE, verified against PyTorch
- [ ] `systolic_scoring.sv` — 8×8 array, verified
- [ ] CACTI configuration for SRAM estimation

### Phase 2 — Core RTL (Months 2-4)
- [ ] `online_softmax.sv` — running max/sum, exp unit
- [ ] `pv_multiply.sv` — output accumulator
- [ ] `stream_fetcher.sv` — DMA + double buffer
- [ ] `star_engine.sv` — full pipeline integration
- [ ] Memory traffic counter instrumentation
- [ ] Full numerical verification vs golden model

### Phase 3 — Synthesis & Analysis (Months 4-5)
- [ ] Yosys synthesis (45nm standard cells)
- [ ] CACTI SRAM area/power analysis
- [ ] Design space exploration (tile size, data width)
- [ ] Power estimation with McPAT

### Phase 4 — Experiments & Writing (Months 5-7)
- [ ] Full benchmark sweep (BERT, GPT-2, LLaMA-2, LLaMA-3)
- [ ] Baseline comparisons
- [ ] Generate all figures
- [ ] Draft paper
- [ ] Internal review at IIT Jammu
- [ ] Submit

---

## Part 8: Key Figures for the Paper

| Figure | Content | Tool to Generate |
|---|---|---|
| Fig 1 | Block diagram (improved from patent) | Inkscape / draw.io |
| Fig 2 | Pipeline timing diagram (stages vs cycles) | Python matplotlib |
| Fig 3 | Memory traffic vs N (log-log, extended range) | Python matplotlib |
| Fig 4 | Roofline model: arithmetic intensity | Python matplotlib |
| Fig 5 | Synthesis results: area breakdown pie chart | Python matplotlib |
| Fig 6 | Energy efficiency: TOPS/W comparison bar chart | Python matplotlib |
| Fig 7 | Design space: tile size vs latency/area tradeoff | Python heatmap |
| Fig 8 | Pipeline utilization trace | Verilator waveform → matplotlib |

---

## Part 9: Key Citations to Include

**Foundational:**
- Vaswani et al., "Attention is All You Need," NeurIPS 2017
- Dao et al., "FlashAttention-2," ICLR 2024
- Kung, "Why Systolic Architectures?" IEEE Computer 1982

**Prior hardware work (to compare against):**
- Ham et al., "ELSA," ISCA 2021
- Wang et al., "SpAtten," HPCA 2021
- Lin et al., "SystolicAttention," Arxiv 2025
- Alexandridis et al., "FLASH-D," Arxiv May 2025

**Tools used:**
- Wilson, "Verilator," 2024
- Balasubramonian et al., "CACTI 7," IEEE MICRO 2017
- Li et al., "McPAT," MICRO 2009

**LLM models being tested:**
- Touvron et al., "LLaMA 2," Arxiv 2023
- Dubey et al., "LLaMA 3," Arxiv 2024
- Devlin et al., "BERT," NAACL 2019
- Radford et al., "GPT-2," OpenAI 2019

---

*Document version 1.0 — IIT Jammu STAR Engine Research Team*
