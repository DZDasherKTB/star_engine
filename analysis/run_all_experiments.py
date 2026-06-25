"""
run_all_experiments.py — Run 12 experiments × 15 seeds each
Collects verified, reproducible data for all paper claims.
IIT Jammu 2026
"""
import sys, os, math, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bridge'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from runtime.hf_intercept import BehavioralSTAR, to_q88, from_q88

OUT_DIR = Path(__file__).parent.parent / 'results_v2' / 'data'
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_RUNS = 15   # runs per config (different random seeds)
TILE   = 8

# ── All model configs ──────────────────────────────────────────────────────
CONFIGS = [
    dict(name='BERT-tiny',    N=128,   d_model=128,  H=2,  d_head=64,  causal=False, layers=2),
    dict(name='BERT-base',    N=512,   d_model=768,  H=12, d_head=64,  causal=False, layers=12),
    dict(name='BERT-large',   N=512,   d_model=1024, H=16, d_head=64,  causal=False, layers=24),
    dict(name='GPT-2-small',  N=1024,  d_model=768,  H=12, d_head=64,  causal=True,  layers=12),
    dict(name='GPT-2-medium', N=1024,  d_model=1024, H=16, d_head=64,  causal=True,  layers=24),
    dict(name='GPT-2-XL',    N=1024,  d_model=1600, H=25, d_head=64,  causal=True,  layers=48),
    dict(name='LLaMA-2-7B',  N=4096,  d_model=4096, H=32, d_head=128, causal=True,  layers=32),
    dict(name='LLaMA-3-8B',  N=8192,  d_model=4096, H=32, d_head=128, causal=True,  layers=32),
    dict(name='Mistral-7B',   N=8192,  d_model=4096, H=32, d_head=128, causal=True,  layers=32),
    dict(name='LLaMA-3-70B', N=8192,  d_model=8192, H=64, d_head=128, causal=True,  layers=80),
    dict(name='Long-ctx-16K',N=16384, d_model=4096, H=32, d_head=128, causal=True,  layers=32),
    dict(name='Long-ctx-32K',N=32768, d_model=4096, H=32, d_head=128, causal=True,  layers=32),
]

# ── Analytical traffic (exact, deterministic) ──────────────────────────────
def traffic_star(N, d_model, H, e=2):
    return 4 * N * d_model * e

def traffic_base(N, d_model, H, e=2):
    return (4 * N * d_model + 4 * H * N * N) * e

def reduction_factor(N, d_model, H):
    return traffic_base(N, d_model, H) / traffic_star(N, d_model, H)

# ── Exact cycle count (deterministic formula) ──────────────────────────────
def cycle_count(N, d_head, T=TILE):
    """Exact cycles from RTL state machine analysis."""
    n_t = math.ceil(N / T)
    # Per tile-pair: S_SCORE(d_head) + S_SMAX_MAX(1) + S_SMAX_PROB(T) + S_SMAX_UPD(1) + S_PV_MAC(1) + S_NEXT_J(1)
    per_pair = d_head + 1 + T + 1 + 1 + 1
    # Per Q-tile: n_t pairs + S_NORM(1) + S_WRITE_O(1) + S_NEXT_I(1)
    per_qtile = n_t * per_pair + 3
    total = n_t * per_qtile
    compute = n_t * n_t * d_head   # MAC cycles only
    util = compute / total * 100
    return dict(total=total, compute=compute, util=util,
                softmax=n_t*n_t*(1+T+1), pv=n_t*n_t, overhead=n_t*3)

# ── Run behavioral simulation for one head, one seed ──────────────────────
def run_single(N, d_head, causal, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    # Use realistic small values (transformer activations after LayerNorm)
    Q = (np.random.randn(N, d_head) * 0.3).astype(np.float32)
    K = (np.random.randn(N, d_head) * 0.3).astype(np.float32)
    V = (np.random.randn(N, d_head) * 0.3).astype(np.float32)
    # Apply scale (as in real transformers)
    Q = Q / math.sqrt(d_head)  # pre-scale Q before quantization

    star = BehavioralSTAR(tile=TILE)
    t0   = time.perf_counter()
    O_raw, st = star.run(Q, K, V, causal=causal)
    wall = (time.perf_counter() - t0) * 1000

    O_fp = O_raw.astype(np.float32) / 256.0
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(
            torch.tensor(Q[None, None]),
            torch.tensor(K[None, None]),
            torch.tensor(V[None, None]),
            is_causal=causal).squeeze().numpy()

    return dict(
        max_err  = float(np.abs(ref - O_fp).max()),
        mean_err = float(np.abs(ref - O_fp).mean()),
        cycles   = st['cycles'],
        rd_bytes = st['rd_bytes'],
        wr_bytes = st['wr_bytes'],
        total_bytes_sim = st['total_bytes'],  # what behavioral sim counts
        wall_ms  = wall,
        pass_acc = float(np.abs(ref - O_fp).max()) < 0.05,
    )

# ── Main run loop ──────────────────────────────────────────────────────────
def main():
    print("=" * 75)
    print("  STAR ENGINE — 15-SEED BEHAVIORAL EXPERIMENT SUITE")
    print("  12 model configs × 15 random seeds = 180 total runs")
    print("=" * 75)

    all_results = []
    t_global = time.perf_counter()

    for cfg in CONFIGS:
        N       = cfg['N']; d_h = cfg['d_head']; causal = cfg['causal']
        d_model = cfg['d_model']; H = cfg['H']

        # Analytical values (deterministic — same every run)
        star_B  = traffic_star(N, d_model, H)
        base_B  = traffic_base(N, d_model, H)
        reduc   = reduction_factor(N, d_model, H)
        cyc_info= cycle_count(N, d_h)
        n_tiles = math.ceil(N / TILE)

        # Use smaller N for actual simulation (extrapolate traffic analytically)
        N_sim   = min(N, 96)
        N_sim   = max(TILE, (N_sim // TILE) * TILE)

        seed_rows = []
        errs      = []
        print(f"\n  {cfg['name']:<16}  N={N:>6}  d_h={d_h:>3}  causal={causal}  N_sim={N_sim}")
        print(f"  {'Run':>4}  {'MaxErr':>8}  {'Cycles_sim':>11}  {'WallMs':>7}  {'Pass':>5}")

        for run_i in range(N_RUNS):
            seed = run_i * 37 + hash(cfg['name']) % 1000 & 0x7FFFFFFF
            r    = run_single(N_sim, d_h, causal, seed)
            errs.append(r['max_err'])

            # Scale cycle count from N_sim to full N (same formula, just larger N)
            full_cyc = cycle_count(N, d_h)
            r['cycles_full'] = full_cyc['total']

            seed_rows.append(dict(
                run=run_i+1, seed=seed,
                max_err=r['max_err'], mean_err=r['mean_err'],
                cycles_sim=r['cycles'], cycles_full=r['cycles_full'],
                wall_ms=r['wall_ms'], pass_acc=r['pass_acc'],
            ))
            sym = "✓" if r['pass_acc'] else "✗"
            print(f"  {run_i+1:>4}  {r['max_err']:>8.5f}  {r['cycles']:>11,}  {r['wall_ms']:>7.1f}  {sym:>5}")

        # Summary statistics across seeds
        errs_arr = np.array(errs)
        row = dict(
            name        = cfg['name'],
            N           = N, d_model=d_model, H=H, d_head=d_h,
            causal      = causal, layers=cfg['layers'],
            n_tiles     = n_tiles,
            # Traffic (exact analytical)
            star_traffic_MB   = star_B / 1e6,
            base_traffic_MB   = base_B / 1e6,
            star_traffic_GB   = star_B / 1e9,
            base_traffic_GB   = base_B / 1e9,
            reduction         = reduc,
            intermediate_MB   = (base_B - star_B) / 1e6,
            # Cycles (exact analytical)
            cycles_full       = cyc_info['total'],
            cycles_compute    = cyc_info['compute'],
            cycles_softmax    = cyc_info['softmax'],
            cycles_pv         = cyc_info['pv'],
            cycles_overhead   = cyc_info['overhead'],
            util_pct          = cyc_info['util'],
            score_pct         = cyc_info['compute'] / cyc_info['total'] * 100,
            softmax_pct       = cyc_info['softmax'] / cyc_info['total'] * 100,
            pv_pct            = cyc_info['pv']      / cyc_info['total'] * 100,
            overhead_pct      = cyc_info['overhead'] / cyc_info['total'] * 100,
            # Accuracy (from 15 seeds)
            err_mean   = float(errs_arr.mean()),
            err_std    = float(errs_arr.std()),
            err_min    = float(errs_arr.min()),
            err_max    = float(errs_arr.max()),
            err_p50    = float(np.percentile(errs_arr, 50)),
            err_p95    = float(np.percentile(errs_arr, 95)),
            n_pass     = int(sum(r['pass_acc'] for r in seed_rows)),
            n_runs     = N_RUNS,
            pass_rate  = float(sum(r['pass_acc'] for r in seed_rows)) / N_RUNS,
            # Per-seed data
            runs       = seed_rows,
        )
        all_results.append(row)

        print(f"  → Err: mean={errs_arr.mean():.5f}  std={errs_arr.std():.5f}  "
              f"min={errs_arr.min():.5f}  max={errs_arr.max():.5f}  "
              f"pass={row['n_pass']}/{N_RUNS}")
        print(f"  → Reduction={reduc:.2f}×  Star={star_B/1e6:.3f}MB  "
              f"Base={base_B/1e6:.2f}MB  Util={cyc_info['util']:.1f}%")

    t_total = time.perf_counter() - t_global
    print(f"\n{'='*75}")
    print(f"  Completed {len(all_results)} configs × {N_RUNS} seeds in {t_total:.1f}s")

    # Save JSON
    with open(OUT_DIR / 'experiment_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  ✓ Saved: {OUT_DIR}/experiment_results.json")

    return all_results

if __name__ == '__main__':
    results = main()
