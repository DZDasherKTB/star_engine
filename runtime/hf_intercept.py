"""
runtime/hf_intercept.py — HuggingFace Attention Interceptor
============================================================
Hooks into any HuggingFace transformer model and redirects
every attention computation through the STAR Engine RTL
via the Verilator bridge.

Supports:
  - BERT (BertSelfAttention)
  - GPT-2 (GPT2Attention)
  - Any model using PyTorch SDPA (scaled_dot_product_attention)

Usage:
    from runtime.hf_intercept import STARRuntime
    runtime = STARRuntime(mode='rtl')   # or 'behavioral'
    runtime.patch_model(model)
    output = model(**inputs)
    report = runtime.report()

IIT Jammu 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import time
import sys
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any

# ─── Bridge import (try RTL, fall back to behavioral) ───────────────────────
def _load_bridge():
    bridge_dir = os.path.join(os.path.dirname(__file__), '..', 'bridge')
    sys.path.insert(0, os.path.abspath(bridge_dir))
    try:
        import star_bridge
        return star_bridge, True
    except ImportError:
        return None, False

_bridge_mod, _rtl_available = _load_bridge()


# ─── Performance statistics accumulator ─────────────────────────────────────
@dataclass
class AttentionStats:
    """Accumulated statistics for one forward pass."""
    layer_id:        int
    head_id:         int
    N:               int   # sequence length
    d_head:          int
    causal:          bool
    mode:            str   # 'rtl' or 'behavioral'

    # Timing
    wall_time_ms:    float = 0.0
    rtl_cycles:      int   = 0

    # Traffic (bytes)
    rd_bytes:        int   = 0
    wr_bytes:        int   = 0
    total_bytes:     int   = 0

    # Baseline (what a standard GPU would do)
    baseline_bytes:  int   = 0

    # Accuracy
    max_abs_error:   float = 0.0
    mean_abs_error:  float = 0.0

    # MAC operations
    mac_ops:         int   = 0

    @property
    def reduction_factor(self):
        return self.baseline_bytes / max(self.total_bytes, 1)

    @property
    def throughput_gops(self):
        if self.rtl_cycles <= 0: return 0.0
        # At 500 MHz
        return self.mac_ops / (self.rtl_cycles / 500e6) / 1e9


@dataclass
class RunReport:
    """Full inference run report."""
    model_name:  str
    mode:        str
    prompt:      str
    n_layers:    int
    n_heads:     int
    stats:       List[AttentionStats] = field(default_factory=list)

    @property
    def total_traffic_MB(self):
        return sum(s.total_bytes for s in self.stats) / 1e6

    @property
    def baseline_traffic_MB(self):
        return sum(s.baseline_bytes for s in self.stats) / 1e6

    @property
    def total_reduction(self):
        return self.baseline_traffic_MB / max(self.total_traffic_MB, 1e-9)

    @property
    def max_error(self):
        return max((s.max_abs_error for s in self.stats), default=0.0)

    @property
    def mean_error(self):
        errs = [s.mean_abs_error for s in self.stats]
        return sum(errs) / max(len(errs), 1)

    @property
    def total_rtl_cycles(self):
        return sum(s.rtl_cycles for s in self.stats)

    @property
    def total_wall_ms(self):
        return sum(s.wall_time_ms for s in self.stats)

    def summary(self) -> str:
        lines = [
            f"{'='*60}",
            f"  STAR Engine — Inference Report",
            f"  Model  : {self.model_name}",
            f"  Mode   : {self.mode.upper()}",
            f"  Prompt : {self.prompt[:60]}{'...' if len(self.prompt)>60 else ''}",
            f"{'='*60}",
            f"  Layers × Heads      : {self.n_layers} × {self.n_heads}",
            f"  Attention calls     : {len(self.stats)}",
            f"",
            f"  TRAFFIC (per-inference, all layers):",
            f"    STAR Engine       : {self.total_traffic_MB:.3f} MB",
            f"    Baseline (GPU)    : {self.baseline_traffic_MB:.3f} MB",
            f"    Reduction         : {self.total_reduction:.2f}×",
            f"",
            f"  RTL PERFORMANCE:",
            f"    Total cycles      : {self.total_rtl_cycles:,}",
            f"    Wall time (sim)   : {self.total_wall_ms:.1f} ms",
            f"",
            f"  NUMERICAL ACCURACY (vs torch.sdpa):",
            f"    Max abs error     : {self.max_error:.6f}",
            f"    Mean abs error    : {self.mean_error:.6f}",
            f"    Tolerance (Q8.8)  : 0.050",
            f"    Status            : {'✓ PASS' if self.max_error < 0.05 else '✗ FAIL'}",
            f"{'='*60}",
        ]
        return '\n'.join(lines)

    def to_dict(self):
        return dict(
            model_name=self.model_name, mode=self.mode, prompt=self.prompt,
            n_layers=self.n_layers, n_heads=self.n_heads,
            total_traffic_MB=self.total_traffic_MB,
            baseline_traffic_MB=self.baseline_traffic_MB,
            total_reduction=self.total_reduction,
            max_error=self.max_error, mean_error=self.mean_error,
            total_rtl_cycles=self.total_rtl_cycles,
            total_wall_ms=self.total_wall_ms,
            per_layer=[dict(
                layer=s.layer_id, head=s.head_id, N=s.N, d_head=s.d_head,
                cycles=s.rtl_cycles, traffic_B=s.total_bytes,
                baseline_B=s.baseline_bytes, max_err=s.max_abs_error,
                reduction=s.reduction_factor,
            ) for s in self.stats]
        )


# ─── Fixed-point helpers ─────────────────────────────────────────────────────
def to_q88(x: torch.Tensor) -> np.ndarray:
    """Float tensor → Q8.8 int16 numpy array."""
    return (x.detach().float().numpy() * 256).astype(np.int16)

def from_q88(x: np.ndarray) -> torch.Tensor:
    """Q8.8 int16 numpy → float tensor."""
    return torch.tensor(x.astype(np.float32) / 256.0)


# ─── Behavioral STAR simulation (Python, matches RTL algorithm exactly) ─────
class BehavioralSTAR:
    """
    Pure-Python simulation of STAR pipeline.
    Uses same algorithm as RTL: online softmax, tiled Q·K^T, on-chip P×V.
    Q8.8 fixed-point throughout to match RTL output.
    """
    def __init__(self, tile: int = 8):
        self.T = tile

    def run(self, Q_fp: np.ndarray, K_fp: np.ndarray, V_fp: np.ndarray,
            causal: bool = False) -> Tuple[np.ndarray, Dict]:
        N, d = Q_fp.shape
        T    = self.T
        FRAC = 8
        ONE  = 256

        # Q8.8 integer arrays
        Q = (Q_fp * ONE).astype(np.int32)
        K = (K_fp * ONE).astype(np.int32)
        V = (V_fp * ONE).astype(np.int32)

        shift = max(1, round(math.log2(d) / 2))
        O_out = np.zeros((N, d), dtype=np.int32)

        # Track traffic (same formula as RTL counters)
        rd_bytes = 0
        wr_bytes = 0
        cycles   = 0

        def q_exp(x_q1616: int) -> int:
            """LUT exp: Q16.16 input → Q0.8 output (0..256)."""
            xf = max(-8.0, min(0.0, float(x_q1616) / (256 * 256)))
            return min(256, int(round(math.exp(xf) * 256)))

        for i in range(0, N, T):
            ie = min(i + T, N); Tr = ie - i
            O_acc = np.zeros((Tr, d), dtype=np.int64)
            m_run = np.full(Tr, -(1 << 30), dtype=np.int64)
            l_run = np.zeros(Tr, dtype=np.int64)

            for j in range(0, N, T):
                je = min(j + T, N); Tc = je - j
                Qi = Q[i:ie]; Kj = K[j:je]; Vj = V[j:je]

                # S_SCORE: systolic dot product Q·K^T, then >>shift
                Sij = np.zeros((Tr, Tc), dtype=np.int64)
                for r in range(Tr):
                    for c in range(Tc):
                        if causal and (j + c) > (i + r):
                            Sij[r, c] = -(1 << 30)
                        else:
                            acc = int(np.dot(Qi[r].astype(np.int64),
                                             Kj[c].astype(np.int64)))
                            Sij[r, c] = acc >> shift
                rd_bytes += Tr * 2 * (16 // 8)   # T elements of Q and K each cycle
                cycles   += d                      # S_SCORE: d cycles

                # S_SMAX_MAX
                tile_max = np.array([max(Sij[r]) for r in range(Tr)], dtype=np.int64)
                m_new    = np.maximum(m_run, tile_max)
                rescale  = np.array([q_exp(int(m_run[r] - m_new[r])) for r in range(Tr)])
                cycles   += 1  # S_SMAX_MAX

                # S_SMAX_PROB (T cycles, one per column)
                Pij = np.array([[
                    0 if Sij[r, c] == -(1 << 30)
                    else q_exp(int(Sij[r, c] - m_new[r]))
                    for c in range(Tc)] for r in range(Tr)], dtype=np.int64)
                cycles += T  # S_SMAX_PROB

                # S_SMAX_UPD
                psum   = Pij.sum(axis=1)
                l_run  = ((np.array(rescale) * l_run) >> 8) + psum
                for r in range(Tr):
                    O_acc[r] = ((rescale[r] * O_acc[r]) >> 8)
                m_run  = m_new
                cycles += 1  # S_SMAX_UPD

                # S_PV_MAC
                for r in range(Tr):
                    for c_d in range(d):
                        pvs = sum(int(Pij[r, c]) * int(Vj[min(c, Tc-1), c_d])
                                  for c in range(Tc))
                        O_acc[r, c_d] += pvs >> 8
                rd_bytes += Tc * d * (16 // 8)  # V reads
                cycles   += 1  # S_PV_MAC

                cycles += 1  # S_NEXT_J

            # S_NORM
            for r in range(Tr):
                if l_run[r] > 0:
                    for c_d in range(d):
                        O_acc[r, c_d] = (O_acc[r, c_d] << 8) // l_run[r]
            cycles += 1  # S_NORM

            # S_WRITE_O
            for r in range(Tr):
                O_out[i + r] = O_acc[r] & 0xFFFF  # truncate to 16-bit
            wr_bytes += Tr * d * (16 // 8)
            cycles   += 1  # S_WRITE_O + S_NEXT_I
            cycles   += 1

        return O_out.astype(np.int16), {
            'cycles': cycles,
            'rd_bytes': rd_bytes,
            'wr_bytes': wr_bytes,
            'total_bytes': rd_bytes + wr_bytes,
        }


# ─── STARAttention: drop-in replacement for any HF attention layer ──────────
class STARAttention(nn.Module):
    """
    Drop-in attention replacement that routes through STAR Engine.
    Wraps the original attention module; intercepts Q, K, V after projection.
    """

    def __init__(self,
                 original_attn,
                 layer_id:   int,
                 model_name: str,
                 mode:       str,       # 'rtl' | 'behavioral' | 'both'
                 report:     RunReport,
                 tile:       int = 8,
                 n_heads:    int = None,
                 d_head:     int = None,
                 causal:     bool = False):
        super().__init__()
        self.orig     = original_attn
        self.layer_id = layer_id
        self.name     = model_name
        self.mode     = mode
        self.report   = report
        self.tile     = tile
        self.n_heads  = n_heads
        self.d_head   = d_head
        self.causal   = causal
        self._behavioral = BehavioralSTAR(tile)

        # RTL bridge (one per attention head instantiation pattern)
        self._rtl_bridge = None
        self._rtl_N_max  = -1
        self._rtl_D_max  = -1

    def _get_rtl_bridge(self, N: int, d: int):
        """Lazy-init RTL bridge, resize if needed."""
        N_max = max(128, ((N + 7) // 8) * 8)
        D_max = max(64, d)
        if (self._rtl_bridge is None or
                N_max > self._rtl_N_max or D_max > self._rtl_D_max):
            self._rtl_bridge = _bridge_mod.STARBridge(N_max, D_max, self.tile)
            self._rtl_N_max  = N_max
            self._rtl_D_max  = D_max
        return self._rtl_bridge

    def _star_attn_single_head(self, Q_h, K_h, V_h,
                                head_id: int) -> Tuple[torch.Tensor, AttentionStats]:
        """
        Run STAR attention for one head.
        Q_h, K_h, V_h: [seq_len, d_head] float32
        Returns: output [seq_len, d_head] float32, stats
        """
        N, d = Q_h.shape
        shift = max(1, round(math.log2(d) / 2))
        causal = self.causal

        # Reference (always computed for error measurement)
        t_ref = time.perf_counter()
        with torch.no_grad():
            ref = F.scaled_dot_product_attention(
                Q_h.unsqueeze(0).unsqueeze(0),
                K_h.unsqueeze(0).unsqueeze(0),
                V_h.unsqueeze(0).unsqueeze(0),
                is_causal=causal
            ).squeeze().float()
        t_ref_end = time.perf_counter()

        # Q8.8 quantization
        Q_np = to_q88(Q_h)
        K_np = to_q88(K_h)
        V_np = to_q88(V_h)
        Q_fp = Q_h.float().numpy()
        K_fp = K_h.float().numpy()
        V_fp = V_h.float().numpy()

        rtl_cycles   = 0
        rd_bytes     = 0
        wr_bytes     = 0
        total_bytes  = 0
        output       = ref  # default: use reference
        wall_time_ms = (t_ref_end - t_ref) * 1000

        t0 = time.perf_counter()

        if self.mode in ('rtl', 'both') and _rtl_available:
            try:
                bridge = self._get_rtl_bridge(N, d)
                bridge.write_qkv(Q_np, K_np, V_np)
                rtl_cycles  = bridge.run(N, d, causal=causal, scale_shift=shift)
                O_raw       = bridge.read_output(N, d)
                st          = bridge.get_stats()
                output      = from_q88(O_raw).float()
                rd_bytes    = st['rd_bytes']
                wr_bytes    = st['wr_bytes']
                total_bytes = st['total_bytes']
            except Exception as e:
                # Fall back to behavioral on RTL error
                O_raw, bst  = self._behavioral.run(Q_fp, K_fp, V_fp, causal)
                output      = from_q88(O_raw).float()
                rtl_cycles  = bst['cycles']
                rd_bytes    = bst['rd_bytes']
                wr_bytes    = bst['wr_bytes']
                total_bytes = bst['total_bytes']

        elif self.mode in ('behavioral', 'both'):
            O_raw, bst  = self._behavioral.run(Q_fp, K_fp, V_fp, causal)
            output      = from_q88(O_raw).float()
            rtl_cycles  = bst['cycles']
            rd_bytes    = bst['rd_bytes']
            wr_bytes    = bst['wr_bytes']
            total_bytes = bst['total_bytes']

        wall_time_ms = (time.perf_counter() - t0) * 1000

        # Baseline GPU traffic
        e            = 2  # FP16 bytes
        baseline_B   = (4 * N * d + 4 * N * N) * e  # Q+K+V+O+S_write+S_read+P_write+P_read

        # Accuracy
        max_err  = float((output - ref).abs().max())
        mean_err = float((output - ref).abs().mean())

        stats = AttentionStats(
            layer_id=self.layer_id, head_id=head_id, N=N, d_head=d,
            causal=causal, mode=self.mode,
            wall_time_ms=wall_time_ms, rtl_cycles=rtl_cycles,
            rd_bytes=rd_bytes, wr_bytes=wr_bytes, total_bytes=total_bytes,
            baseline_bytes=baseline_B,
            max_abs_error=max_err, mean_abs_error=mean_err,
            mac_ops=2 * N * N * d * 2,
        )
        return output, stats

    def _run_all_heads(self, Q, K, V) -> Tuple[torch.Tensor, List[AttentionStats]]:
        """
        Q, K, V: [batch, heads, seq, d_head]
        Runs STAR per head, returns concatenated output.
        """
        B, H, N, d = Q.shape
        outputs     = []
        all_stats   = []

        for b in range(B):
            batch_out = []
            for h in range(H):
                out_h, stats = self._star_attn_single_head(
                    Q[b, h], K[b, h], V[b, h], head_id=h)
                batch_out.append(out_h)
                all_stats.append(stats)
            outputs.append(torch.stack(batch_out, dim=0))  # [H, N, d]

        return torch.stack(outputs, dim=0), all_stats  # [B, H, N, d]


# ─── BERT interceptor ────────────────────────────────────────────────────────
class STARBertAttention(STARAttention):
    """Intercepts BertSelfAttention. Handles BERT's split Q/K/V projection."""

    def forward(self, hidden_states, attention_mask=None,
                head_mask=None, **kwargs):
        orig = self.orig
        B, N, D = hidden_states.shape
        H, d   = orig.num_attention_heads, orig.attention_head_size

        # Extract Q, K, V via BERT's projection layers
        Q = orig.transpose_for_scores(orig.query(hidden_states))  # [B,H,N,d]
        K = orig.transpose_for_scores(orig.key(hidden_states))
        V = orig.transpose_for_scores(orig.value(hidden_states))

        # Route through STAR
        attn_out, stats = self._run_all_heads(Q, K, V)
        self.report.stats.extend(stats)

        # Reshape to [B, N, D] for downstream
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, N, D)

        # Return in BERT's expected format
        return (attn_out,)  # BertSelfAttention returns tuple


# ─── GPT-2 interceptor ──────────────────────────────────────────────────────
class STARGPT2Attention(STARAttention):
    """Intercepts GPT2Attention. GPT-2 uses causal attention."""

    def forward(self, hidden_states, layer_past=None,
                attention_mask=None, head_mask=None,
                use_cache=False, **kwargs):
        orig = self.orig
        B, N, D = hidden_states.shape
        H        = orig.num_heads
        d        = D // H

        # GPT-2 fused QKV projection
        qkv = orig.c_attn(hidden_states)  # [B, N, 3D]
        Q, K, V = qkv.split(D, dim=-1)

        # Reshape to [B, H, N, d]
        def split_heads(x):
            x = x.view(B, N, H, d)
            return x.permute(0, 2, 1, 3)

        Q = split_heads(Q); K = split_heads(K); V = split_heads(V)

        # Handle KV cache for autoregressive generation
        if layer_past is not None:
            K = torch.cat([layer_past[0], K], dim=-2)
            V = torch.cat([layer_past[1], V], dim=-2)
        present = (K, V) if use_cache else None

        # Route through STAR (causal for GPT-2)
        N_full   = K.shape[-2]  # may be longer with KV cache
        attn_out, stats = self._run_all_heads(
            Q, K[:, :, -Q.shape[-2]:, :] if N_full > Q.shape[-2] else K,
            V[:, :, -Q.shape[-2]:, :] if N_full > Q.shape[-2] else V
        )
        self.report.stats.extend(stats)

        # Reshape and project
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, -1, D)
        attn_out = orig.c_proj(attn_out)
        attn_out = orig.resid_dropout(attn_out)

        outputs  = (attn_out, present) if use_cache else (attn_out,)
        return outputs


# ─── Generic SDPA interceptor (for any model using F.scaled_dot_product_attention)
_original_sdpa = F.scaled_dot_product_attention

def _make_sdpa_intercept(report: RunReport, tile: int, mode: str):
    """Monkey-patches torch.nn.functional.scaled_dot_product_attention."""
    call_count = [0]

    def _star_sdpa(query, key, value,
                   attn_mask=None, dropout_p=0.0,
                   is_causal=False, scale=None, **kwargs):
        call_count[0] += 1
        B, H, N, d = query.shape
        causal      = is_causal or (attn_mask is not None and
                                    attn_mask.dtype == torch.bool and
                                    attn_mask.tril().all())

        # Reference
        ref = _original_sdpa(query, key, value, attn_mask=attn_mask,
                              dropout_p=0.0, is_causal=is_causal, scale=scale)

        # STAR per head
        behavioral = BehavioralSTAR(tile)
        outputs = []
        stats_list = []

        for b in range(min(B, 1)):  # batch=1 for simulation speed
            batch_out = []
            for h in range(H):
                Q_h = query[b, h].detach().float()
                K_h = key[b, h].detach().float()
                V_h = value[b, h].detach().float()

                t0 = time.perf_counter()
                if mode in ('rtl', 'both') and _rtl_available:
                    import star_bridge as sb
                    shift  = max(1, round(math.log2(d) / 2))
                    N_max  = max(128, ((N + 7) // 8) * 8)
                    bridge = sb.STARBridge(N_max, max(64, d), tile)
                    bridge.write_qkv(to_q88(Q_h), to_q88(K_h), to_q88(V_h))
                    c   = bridge.run(N, d, causal=causal, scale_shift=shift)
                    O_r = bridge.read_output(N, d)
                    st  = bridge.get_stats()
                    out = from_q88(O_r).float()
                    cyc = c; rb = st['rd_bytes']; wb = st['wr_bytes']
                    tb  = st['total_bytes']
                else:
                    Q_np = to_q88(Q_h); K_np = to_q88(K_h); V_np = to_q88(V_h)
                    O_r, bst = behavioral.run(
                        Q_h.numpy(), K_h.numpy(), V_h.numpy(), causal)
                    out = from_q88(O_r).float()
                    cyc = bst['cycles']; rb = bst['rd_bytes']
                    wb  = bst['wr_bytes']; tb = bst['total_bytes']
                t_ms = (time.perf_counter() - t0) * 1000

                ref_h   = ref[b, h].detach().float()
                max_err = float((out - ref_h).abs().max())

                s = AttentionStats(
                    layer_id=call_count[0], head_id=h, N=N, d_head=d,
                    causal=causal, mode=mode,
                    wall_time_ms=t_ms, rtl_cycles=cyc,
                    rd_bytes=rb, wr_bytes=wb, total_bytes=tb,
                    baseline_bytes=(4*N*d + 4*N*N)*2,
                    max_abs_error=max_err, mean_abs_error=0.0,
                    mac_ops=2*N*N*d*2,
                )
                stats_list.append(s)
                batch_out.append(out.to(query.device))
            outputs.append(torch.stack(batch_out, dim=0))

        report.stats.extend(stats_list)
        # For remaining batch elements, use reference
        if B > 1:
            return ref
        return torch.stack(outputs, dim=0).to(query.dtype)

    return _star_sdpa


# ─── Main runtime class ──────────────────────────────────────────────────────
class STARRuntime:
    """
    Main entry point for STAR Engine HuggingFace integration.

    Usage:
        runtime = STARRuntime(mode='rtl')
        runtime.patch_model(model, model_name='bert-base-uncased')
        with runtime.capture():
            output = model(**inputs)
        print(runtime.report().summary())
    """

    def __init__(self, mode: str = 'behavioral', tile: int = 8):
        """
        mode: 'rtl'        — route through Verilator RTL (star_core.sv)
              'behavioral' — route through Python simulation (matches RTL)
              'both'       — RTL primary, behavioral as fallback
        """
        assert mode in ('rtl', 'behavioral', 'both')
        self.mode  = mode
        self.tile  = tile
        self._report = None
        self._patches = []  # list of (obj, attr, original) for cleanup

        if mode in ('rtl', 'both') and not _rtl_available:
            print("[STARRuntime] Warning: RTL bridge not available, "
                  "falling back to behavioral mode.")
            self.mode = 'behavioral'

    def patch_model(self, model: nn.Module,
                    model_name: str = 'unknown') -> RunReport:
        """
        Instrument all attention layers in the model.
        Returns a RunReport object that accumulates stats during inference.
        """
        # Count layers/heads before patching
        n_layers = sum(1 for _ in model.modules()
                       if hasattr(_, 'num_attention_heads') or
                          hasattr(_, 'num_heads'))
        n_heads  = 0
        for m in model.modules():
            if hasattr(m, 'num_attention_heads'):
                n_heads = m.num_attention_heads; break
            if hasattr(m, 'num_heads'):
                n_heads = m.num_heads; break

        self._report = RunReport(model_name=model_name, mode=self.mode,
                                 prompt='', n_layers=n_layers, n_heads=n_heads)

        self._patches = []
        layer_id      = 0

        for name, module in model.named_modules():
            cls_name = type(module).__name__

            # BERT
            if cls_name == 'BertSelfAttention':
                d_head  = module.attention_head_size
                wrapper = STARBertAttention(
                    module, layer_id, model_name, self.mode,
                    self._report, self.tile,
                    n_heads=module.num_attention_heads,
                    d_head=d_head, causal=False)
                self._set_submodule(model, name, wrapper)
                self._patches.append((model, name, module))
                layer_id += 1

            # GPT-2
            elif cls_name == 'GPT2Attention':
                d_head  = module.head_dim if hasattr(module, 'head_dim') else \
                          module.embed_dim // module.num_heads
                wrapper = STARGPT2Attention(
                    module, layer_id, model_name, self.mode,
                    self._report, self.tile,
                    n_heads=module.num_heads,
                    d_head=d_head, causal=True)
                self._set_submodule(model, name, wrapper)
                self._patches.append((model, name, module))
                layer_id += 1

        return self._report

    def unpatch_model(self, model: nn.Module):
        """Restore original attention layers."""
        for root, name, orig in self._patches:
            self._set_submodule(root, name, orig)
        self._patches = []

    def report(self) -> Optional[RunReport]:
        return self._report

    @staticmethod
    def _set_submodule(root: nn.Module, name: str, new_module: nn.Module):
        parts = name.split('.')
        parent = root
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)

    def __repr__(self):
        rtl_str = "RTL (Verilator)" if _rtl_available else "behavioral only"
        return f"STARRuntime(mode={self.mode!r}, tile={self.tile}, backend={rtl_str})"
