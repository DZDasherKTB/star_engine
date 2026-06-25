"""
STAR Engine — Golden Reference Model
IIT Jammu, 2026
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple, Dict, Optional


class StandardAttention:
    """Naive scaled dot-product attention — materialises full N×N (baseline)."""

    def __init__(self, d_head: int):
        self.d_head = d_head
        self.scale  = 1.0 / math.sqrt(d_head)

    def forward(self, Q, K, V, causal_mask=False):
        # Q,K,V: [B, H, N, d]
        S = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        if causal_mask:
            N = Q.shape[2]
            mask = torch.tril(torch.ones(N, N, device=Q.device)).bool()
            S = S.masked_fill(~mask, float('-inf'))
        P      = F.softmax(S, dim=-1)
        output = torch.matmul(P, V)

        B, H, N, d = Q.shape
        e = 2  # FP16 bytes
        traffic = {
            'read_Q'   : B*H*N*d*e, 'read_K': B*H*N*d*e,
            'read_V'   : B*H*N*d*e, 'write_O': B*H*N*d*e,
            'write_S'  : B*H*N*N*e, 'read_S' : B*H*N*N*e,
            'write_P'  : B*H*N*N*e, 'read_P' : B*H*N*N*e,
        }
        traffic['total_bytes']        = sum(traffic.values())
        traffic['intermediate_bytes'] = (traffic['write_S']+traffic['read_S']+
                                         traffic['write_P']+traffic['read_P'])
        return output, S, P, traffic


class TiledAttention:
    """
    Online-softmax tiled attention — STAR hardware equivalent.
    N×N never materialised; intermediate data stays on-chip.
    """

    def __init__(self, d_head: int, tile_size: int = 64):
        self.d_head    = d_head
        self.tile_size = tile_size
        self.scale     = 1.0 / math.sqrt(d_head)

    def forward(self, Q, K, V, causal_mask=False):
        B, H, N, d = Q.shape
        T  = self.tile_size
        out = torch.zeros_like(Q)

        for i in range(0, N, T):
            ie  = min(i+T, N)
            Qi  = Q[:, :, i:ie, :]
            Oi  = torch.zeros(B, H, ie-i, d, device=Q.device, dtype=Q.dtype)
            mi  = torch.full((B, H, ie-i), float('-inf'), device=Q.device, dtype=Q.dtype)
            li  = torch.zeros(B, H, ie-i, device=Q.device, dtype=Q.dtype)

            for j in range(0, N, T):
                je  = min(j+T, N)
                Kj  = K[:, :, j:je, :]
                Vj  = V[:, :, j:je, :]

                Sij = torch.matmul(Qi, Kj.transpose(-2,-1)) * self.scale  # [B,H,Tr,Tc]

                if causal_mask:
                    ri  = torch.arange(i, ie, device=Q.device).view(-1,1)
                    ci  = torch.arange(j, je, device=Q.device).view(1,-1)
                    msk = ri >= ci
                    Sij = Sij.masked_fill(~msk.unsqueeze(0).unsqueeze(0), float('-inf'))

                mij_new   = torch.maximum(mi, Sij.amax(dim=-1))
                Pij       = torch.exp(Sij - mij_new.unsqueeze(-1))
                rescale   = torch.exp(mi - mij_new)
                li        = rescale * li + Pij.sum(dim=-1)
                Oi        = rescale.unsqueeze(-1) * Oi + torch.matmul(Pij, Vj)
                mi        = mij_new

            out[:, :, i:ie, :] = Oi / li.unsqueeze(-1)

        e = 2
        traffic = {
            'read_Q': B*H*N*d*e, 'read_K': B*H*N*d*e,
            'read_V': B*H*N*d*e, 'write_O': B*H*N*d*e,
            'write_S': 0, 'read_S': 0, 'write_P': 0, 'read_P': 0,
        }
        traffic['total_bytes']        = sum(traffic.values())
        traffic['intermediate_bytes'] = 0
        return out, traffic

    def forward_single_head(self, Q, K, V, causal_mask=False):
        """Q,K,V: [N, d] → output [N, d]"""
        Q = Q.unsqueeze(0).unsqueeze(0)
        K = K.unsqueeze(0).unsqueeze(0)
        V = V.unsqueeze(0).unsqueeze(0)
        out, tr = self.forward(Q, K, V, causal_mask)
        return out.squeeze(0).squeeze(0), tr


class FixedPointAttention:
    """
    Q8.8 fixed-point emulation matching STAR RTL arithmetic.
    16-bit data, 32-bit accumulator.
    """
    FRAC = 8

    def __init__(self, d_head: int, tile_size: int = 8):
        self.d_head    = d_head
        self.tile_size = tile_size
        self.scale     = 1.0 / math.sqrt(d_head)
        self.F         = self.FRAC
        self.ONE       = 1 << self.FRAC   # 1.0 in Q8.8 = 256

    def _to_fp(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x * self.ONE).astype(np.int64),
                       -(1<<15), (1<<15)-1)

    def _from_fp(self, x: np.ndarray) -> np.ndarray:
        return x.astype(np.float64) / self.ONE

    def _exp_fp(self, x_fp: int) -> int:
        """
        Fixed-point exp approximation via piecewise-linear (256-entry LUT emulation).
        Input: Q8.8 value (expected <= 0 after subtracting running max).
        Output: Q8.8 value in [0, 256].
        """
        x_f = float(x_fp) / self.ONE
        x_f = max(-8.0, min(0.0, x_f))
        return int(round(math.exp(x_f) * self.ONE))

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
        N, d  = Q.shape
        T, F  = self.tile_size, self.F

        Q_fp  = self._to_fp(Q * self.scale)
        K_fp  = self._to_fp(K)
        V_fp  = self._to_fp(V)

        output = np.zeros((N, d), dtype=np.int64)

        for i in range(0, N, T):
            ie  = min(i+T, N)
            Tr  = ie - i
            Qi  = Q_fp[i:ie]                         # [Tr, d]

            Oi  = np.zeros((Tr, d), dtype=np.int64)  # Q8.8 accum
            mi  = np.full(Tr, -(1<<29), dtype=np.int64)  # running max (Q8.8)
            li  = np.zeros(Tr, dtype=np.int64)            # running sum (Q8.8)

            for j in range(0, N, T):
                je  = min(j+T, N)
                Tc  = je - j
                Kj  = K_fp[j:je]                     # [Tc, d]
                Vj  = V_fp[j:je]

                # ── Systolic MAC: Sij = Qi · Kj^T ──
                # Q8.8 × Q8.8 → Q16.16 >> 8 → Q8.8
                Sij = np.zeros((Tr, Tc), dtype=np.int64)
                for r in range(Tr):
                    for c in range(Tc):
                        acc = int(np.dot(Qi[r].astype(np.int64),
                                         Kj[c].astype(np.int64)))
                        Sij[r, c] = acc >> F          # back to Q8.8

                # ── Online softmax update ──
                Sij_rowmax = Sij.max(axis=1)          # [Tr]
                mi_new     = np.maximum(mi, Sij_rowmax)

                rescale = np.array([
                    self._exp_fp(int(mi[r] - mi_new[r])) for r in range(Tr)
                ], dtype=np.int64)                    # Q8.8

                Pij = np.array([[
                    self._exp_fp(int(Sij[r, c] - mi_new[r]))
                    for c in range(Tc)] for r in range(Tr)
                ], dtype=np.int64)                    # Q8.8

                # l_new = (rescale × l) >> F + sum(Pij)
                li_new = ((rescale * li) >> F) + Pij.sum(axis=1)

                # PV = Pij · Vj  (Q8.8 × Q8.8 → Q8.8)
                PV = np.zeros((Tr, d), dtype=np.int64)
                for r in range(Tr):
                    for cd in range(d):
                        acc = int(np.dot(Pij[r].astype(np.int64),
                                          Vj[:, cd].astype(np.int64)))
                        PV[r, cd] = acc >> F

                # O_new = (rescale × O) >> F + PV
                for r in range(Tr):
                    Oi[r] = ((rescale[r] * Oi[r]) >> F) + PV[r]

                mi = mi_new
                li = li_new

            # Normalise: O /= l  (Q8.8 / Q8.8 → Q8.8 via << F divide)
            for r in range(Tr):
                if li[r] > 0:
                    Oi[r] = (Oi[r] << F) // li[r]
                output[i:ie][r] = Oi[r]

        return self._from_fp(output)


class MemoryTrafficModel:
    """Analytical memory traffic (validates RTL DMA counters)."""

    @staticmethod
    def baseline(N, d_model, H, e=2):
        d   = d_model // H
        io  = 4 * N * d_model * e
        inter = 4 * H * N * N * e
        return {'N':N,'d_model':d_model,'H':H,
                'io_bytes':io, 'intermediate_bytes':inter,
                'total_bytes':io+inter, 'total_MB':(io+inter)/1e6}

    @staticmethod
    def star(N, d_model, H, e=2):
        io = 4 * N * d_model * e
        return {'N':N,'d_model':d_model,'H':H,
                'io_bytes':io, 'intermediate_bytes':0,
                'total_bytes':io, 'total_MB':io/1e6}

    @staticmethod
    def reduction(N, d_model, H):
        b = MemoryTrafficModel.baseline(N, d_model, H)['total_bytes']
        s = MemoryTrafficModel.star(N, d_model, H)['total_bytes']
        return b / s


class AttentionVerifier:
    def __init__(self, d_head, tile_size=8):
        self.std   = StandardAttention(d_head)
        self.tiled = TiledAttention(d_head, tile_size)
        self.fp    = FixedPointAttention(d_head, tile_size)

    def verify_tiled_vs_standard(self, Q, K, V, tol=1e-4):
        o1, _, _, tr1 = self.std.forward(
            Q.unsqueeze(0).unsqueeze(0), K.unsqueeze(0).unsqueeze(0),
            V.unsqueeze(0).unsqueeze(0))
        o2, tr2 = self.tiled.forward(
            Q.unsqueeze(0).unsqueeze(0), K.unsqueeze(0).unsqueeze(0),
            V.unsqueeze(0).unsqueeze(0))
        o1, o2 = o1.squeeze(), o2.squeeze()
        err = (o1-o2).abs().max().item()
        return {'max_abs_error':err, 'passed':err<tol,
                'reduction': tr1['total_bytes']/tr2['total_bytes']}

    def verify_fp_vs_tiled(self, Q_np, K_np, V_np, tol=0.05):
        Q = torch.tensor(Q_np, dtype=torch.float32)
        K = torch.tensor(K_np, dtype=torch.float32)
        V = torch.tensor(V_np, dtype=torch.float32)
        ref, _ = self.tiled.forward_single_head(Q, K, V)
        out_fp  = self.fp.forward(Q_np, K_np, V_np)
        err = np.abs(ref.numpy() - out_fp).max()
        return {'max_abs_error':float(err), 'passed':err<tol}

    def compare_rtl(self, rtl_out, Q_np, K_np, V_np, tol=0.05):
        Q = torch.tensor(Q_np, dtype=torch.float32)
        K = torch.tensor(K_np, dtype=torch.float32)
        V = torch.tensor(V_np, dtype=torch.float32)
        ref, _ = self.tiled.forward_single_head(Q, K, V)
        err = np.abs(ref.numpy() - rtl_out).max()
        return {'max_abs_error':float(err), 'passed':err<tol,
                'reference':ref.numpy(), 'rtl_output':rtl_out}


if __name__ == '__main__':
    print("=== STAR Engine Golden Model — Self-Test ===\n")
    torch.manual_seed(42); np.random.seed(42)
    N, d, T = 16, 8, 4
    Q = torch.randn(N,d)*0.3; K = torch.randn(N,d)*0.3; V = torch.randn(N,d)*0.3
    v = AttentionVerifier(d, T)

    r1 = v.verify_tiled_vs_standard(Q,K,V)
    print(f"[{'✓ PASS' if r1['passed'] else '✗ FAIL'}] FP32 tiled vs standard: "
          f"max_err={r1['max_abs_error']:.2e}  reduction={r1['reduction']:.2f}x")

    r2 = v.verify_fp_vs_tiled(Q.numpy(),K.numpy(),V.numpy())
    print(f"[{'✓ PASS' if r2['passed'] else '✗ FAIL'}] Fixed-point vs FP32 tiled: "
          f"max_err={r2['max_abs_error']:.4f}")

    print("\n=== Memory Traffic Model ===")
    print(f"{'Model':<20} {'Baseline MB':>12} {'STAR MB':>9} {'Reduction':>10}")
    print("─"*54)
    for N_c,d_m,H,name in [(512,768,12,"BERT-base"),(1024,768,12,"GPT-2-small"),
                            (4096,4096,32,"LLaMA-2 7B"),(8192,4096,32,"LLaMA-3 8B")]:
        b = MemoryTrafficModel.baseline(N_c,d_m,H)
        s = MemoryTrafficModel.star(N_c,d_m,H)
        r = b['total_bytes']/s['total_bytes']
        print(f"{name:<20} {b['total_MB']:>11.2f}  {s['total_MB']:>8.2f}  {r:>9.1f}x")
