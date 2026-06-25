"""
STAR Engine — Complete Figure Generation Suite
IIT Jammu, 2026
Generates 12 publication-quality figures for the paper.
"""

import sys, os, math, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'golden'))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator
from pathlib import Path
from attention import TiledAttention, MemoryTrafficModel

# ── Output dirs ───────────────────────────────────────────────────────────────
FIG_DIR  = Path(__file__).parent.parent / 'results' / 'figures'
DATA_DIR = Path(__file__).parent.parent / 'results' / 'data'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Global plot style (publication-ready) ────────────────────────────────────
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         12,
    'axes.titlesize':    13,
    'axes.labelsize':    12,
    'xtick.labelsize':   10,
    'ytick.labelsize':   10,
    'legend.fontsize':   10,
    'legend.framealpha': 0.92,
    'legend.edgecolor':  '#cccccc',
    'axes.linewidth':    0.8,
    'grid.linewidth':    0.5,
    'grid.alpha':        0.3,
    'lines.linewidth':   2.0,
    'lines.markersize':  7,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

TILE     = 8
FP_BYTES = 2
FREQ_MHZ = 500

# ── Colour palette ────────────────────────────────────────────────────────────
C_BASE   = '#D65A2E'   # orange-red  → baseline
C_STAR   = '#1B7FC4'   # blue        → STAR Engine
C_ACCENT = '#2CA44E'   # green       → improvement arrows / pass
C_GOLD   = '#E8A02E'   # amber       → secondary model highlight
C_PURPLE = '#7B5EA7'   # purple      → area/power lines
C_GRAY   = '#888888'

MODELS = [
    dict(name='BERT-tiny',    N=128,   d_model=128,  H=2,  layers=2),
    dict(name='BERT-base',    N=512,   d_model=768,  H=12, layers=12),
    dict(name='BERT-large',   N=512,   d_model=1024, H=16, layers=24),
    dict(name='GPT-2-small',  N=1024,  d_model=768,  H=12, layers=12),
    dict(name='GPT-2-medium', N=1024,  d_model=1024, H=16, layers=24),
    dict(name='GPT-2-XL',     N=1024,  d_model=1600, H=25, layers=48),
    dict(name='LLaMA-2-7B',   N=4096,  d_model=4096, H=32, layers=32),
    dict(name='LLaMA-3-8B',   N=8192,  d_model=4096, H=32, layers=32),
    dict(name='Mistral-7B',   N=8192,  d_model=4096, H=32, layers=32),
    dict(name='LLaMA-3-70B',  N=8192,  d_model=8192, H=64, layers=80),
    dict(name='Long-ctx-32K', N=32768, d_model=4096, H=32, layers=32),
]

def d_head(m): return m['d_model'] // m['H']
def base_MB(m): return MemoryTrafficModel.baseline(m['N'], m['d_model'], m['H'])['total_MB']
def star_MB(m): return MemoryTrafficModel.star(m['N'], m['d_model'], m['H'])['total_MB']
def reduction(m): return base_MB(m) / star_MB(m)
def base_bytes(m): return MemoryTrafficModel.baseline(m['N'], m['d_model'], m['H'])['total_bytes']
def star_bytes(m): return MemoryTrafficModel.star(m['N'], m['d_model'], m['H'])['total_bytes']
def inter_bytes(m): return MemoryTrafficModel.baseline(m['N'], m['d_model'], m['H'])['intermediate_bytes']

def star_cycles(N, d, T=TILE):
    n_t = math.ceil(N / T)
    load_K  = n_t * (d // T + 2)
    per_q   = (d // T + 2) + n_t * ((d + 2) + (3 + 2) + T) + (T * d // T + 2)
    return load_K + n_t * per_q

def area_power(T, dh, freq=FREQ_MHZ):
    sys_GE  = T * T * 1400
    sft_GE  = T * 600 + T * 80 + 300
    pv_GE   = T * dh * 1400 // 4
    dma_GE  = 800
    total   = sys_GE + sft_GE + pv_GE + dma_GE
    sram_B  = (2*T*dh*FP_BYTES)*2 + T*dh*FP_BYTES + T*T*4
    sram_KB = sram_B / 1024
    l_mm2   = total * 1.5e-6
    s_mm2   = sram_KB * 0.05
    l_mW    = (total / 1000) * 0.2 * (freq / 1000)
    s_mW    = sram_KB * 0.5 * (freq / 1000)
    t_mW    = l_mW + s_mW
    peak_T  = T * T * 2 * freq * 1e6 / 1e12
    return dict(T=T, dh=dh, sys_GE=sys_GE, sft_GE=sft_GE, pv_GE=pv_GE,
                total_GE=total, logic_mm2=l_mm2, sram_KB=sram_KB,
                sram_mm2=s_mm2, total_mm2=l_mm2+s_mm2,
                logic_mW=l_mW, sram_mW=s_mW, total_mW=t_mW,
                peak_TOPS=peak_T, tops_W=peak_T/(t_mW/1000))

def tiled_attn(Q, K, V, T=TILE):
    N, d = Q.shape; sc = 1/math.sqrt(d)
    O = np.zeros((N,d)); m=np.full(N,-np.inf); l=np.zeros(N)
    for i in range(0,N,T):
        ie=min(i+T,N); Qi=Q[i:ie]
        Oi=np.zeros((ie-i,d)); mi=np.full(ie-i,-np.inf); li=np.zeros(ie-i)
        for j in range(0,N,T):
            je=min(j+T,N); Kj=K[j:je]; Vj=V[j:je]
            S=np.dot(Qi,Kj.T)*sc; mn=np.maximum(mi,S.max(1))
            P=np.exp(S-mn[:,None]); r=np.exp(mi-mn)
            li=r*li+P.sum(1); Oi=r[:,None]*Oi+P@Vj; mi=mn
        O[i:ie]=Oi/np.maximum(li[:,None],1e-9)
    return O

def std_attn(Q, K, V):
    S = Q@K.T/math.sqrt(Q.shape[1])
    P = np.exp(S - S.max(1,keepdims=True)); P /= P.sum(1,keepdims=True)
    return P@V

def savefig(name):
    for ext in ('png', 'pdf'):
        plt.savefig(FIG_DIR / f'{name}.{ext}')
    plt.close()
    print(f'  ✓  {name}.png / .pdf')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1 — Memory traffic vs N (log-log), two d_model families
# ─────────────────────────────────────────────────────────────────────────────
def fig01_traffic_vs_N():
    fig, ax = plt.subplots(figsize=(8, 5.2))
    N_c = np.logspace(7, 15.5, 500, base=2)

    families = [
        (768,  12, '-',  '#E07B54', '#1B7FC4', 'Small (d=768, H=12)'),
        (4096, 32, '--', '#A03018', '#0A3F70', 'Large (d=4096, H=32)'),
    ]
    for dm, H, ls, cb, cs, lbl in families:
        ax.loglog(N_c, [MemoryTrafficModel.baseline(int(n),dm,H)['total_MB'] for n in N_c],
                  color=cb, lw=2, ls=ls, alpha=0.85)
        ax.loglog(N_c, [MemoryTrafficModel.star(int(n),dm,H)['total_MB'] for n in N_c],
                  color=cs, lw=2, ls=ls)

    # Measured model points
    for m in MODELS:
        cb = '#E07B54' if m['d_model'] <= 768 else '#A03018'
        cs = '#1B7FC4' if m['d_model'] <= 768 else '#0A3F70'
        ax.scatter(m['N'], base_MB(m), color=cb, s=55, zorder=6, marker='D', lw=0)
        ax.scatter(m['N'], star_MB(m), color=cs, s=55, zorder=6, marker='D', lw=0)

    # Slope reference lines
    N_ref = np.array([200, 40000])
    ax.loglog(N_ref, 4e-4 * N_ref**2, color='#bbb', lw=1.2, ls=':', zorder=1)
    ax.loglog(N_ref, 6e-2 * N_ref,    color='#bbb', lw=1.2, ls=':', zorder=1)
    ax.text(600,  5e4, r'slope $N^2$', fontsize=9, color='#999', rotation=55)
    ax.text(1500, 50,  r'slope $N$',   fontsize=9, color='#999', rotation=25)

    # Reduction annotations
    for m in [MODELS[1], MODELS[7], MODELS[10]]:
        r = reduction(m)
        ax.annotate(f'{r:.0f}×\n{m["name"]}',
                    xy=(m['N'], star_MB(m)),
                    xytext=(m['N']*1.7, star_MB(m)*0.38),
                    fontsize=8, color='#0A3F70', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#aaa', lw=0.9))

    # Legend
    handles = [
        mpatches.Patch(color='#E07B54', label='Baseline — small models'),
        mpatches.Patch(color='#A03018', label='Baseline — large models'),
        mpatches.Patch(color='#1B7FC4', label='STAR Engine — small models'),
        mpatches.Patch(color='#0A3F70', label='STAR Engine — large models'),
        plt.Line2D([0],[0], color='#bbb', ls=':', lw=1.2, label='Asymptotic slopes'),
    ]
    ax.legend(handles=handles, fontsize=9, loc='upper left', ncol=1)
    ax.set_xlabel('Sequence length $N$')
    ax.set_ylabel('Off-chip memory traffic per layer (MB, FP16)')
    ax.set_title('Fig 1 — STAR Engine: O(N) vs O(N²) Off-chip Traffic', fontweight='bold')
    ax.grid(True, which='both', ls='--')
    ax.set_xlim(100, 8e4); ax.set_ylim(0.03, 3e7)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    savefig('fig01_traffic_vs_N')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 — Traffic breakdown: IO vs intermediate (stacked bar)
# ─────────────────────────────────────────────────────────────────────────────
def fig02_traffic_breakdown():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    names = [m['name'] for m in MODELS]
    io_b  = [4 * m['N'] * m['d_model'] * FP_BYTES / 1e6 for m in MODELS]
    in_b  = [inter_bytes(m) / 1e6 for m in MODELS]
    st_b  = [star_MB(m) for m in MODELS]
    x     = np.arange(len(names))

    # Left: absolute MB stacked
    ax = axes[0]
    p1 = ax.bar(x, io_b,  color=C_STAR,  label='I/O (Q+K+V+O)  [both]', edgecolor='w', lw=0.5)
    p2 = ax.bar(x, in_b,  bottom=io_b,   color=C_BASE,  label='Intermediate N×N  [baseline only]', edgecolor='w', lw=0.5)
    ax.bar(x - 0.32, st_b, width=0.3, color='#2CA44E', label='STAR total', edgecolor='w', lw=0.5)
    ax.set_yscale('log')
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8.5)
    ax.set_ylabel('Traffic per layer (MB, log scale)')
    ax.set_title('Fig 2a — Traffic: I/O vs Intermediate (log)', fontweight='bold')
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(axis='y', ls='--')

    # Right: % that is wasted intermediate
    ax = axes[1]
    pct_waste = [ib / (ib + iob) * 100 for ib, iob in zip(in_b, io_b)]
    colors = [C_BASE if p > 70 else C_GOLD if p > 40 else C_STAR for p in pct_waste]
    bars = ax.bar(x, pct_waste, color=colors, edgecolor='w', lw=0.5)
    for b, v in zip(bars, pct_waste):
        ax.text(b.get_x()+b.get_width()/2, v+0.8, f'{v:.0f}%',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.axhline(50, color='#888', ls=':', lw=1.2)
    ax.text(len(names)-0.5, 51.5, '50%', fontsize=8, color='#888')
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8.5)
    ax.set_ylabel('Intermediate traffic as % of baseline total')
    ax.set_title('Fig 2b — Wasted Intermediate Traffic (%)', fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', ls='--')

    plt.tight_layout()
    savefig('fig02_traffic_breakdown')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 — Reduction factor bar chart (sorted, colored by magnitude)
# ─────────────────────────────────────────────────────────────────────────────
def fig03_reduction_bars():
    sorted_m = sorted(MODELS, key=lambda m: reduction(m))
    names = [m['name']   for m in sorted_m]
    reds  = [reduction(m) for m in sorted_m]
    cols  = ['#B3D4F5' if r < 15 else '#4292C6' if r < 50 else
             '#1B4F8A' if r < 150 else '#0A2A4A' for r in reds]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.barh(range(len(names)), reds, color=cols, edgecolor='white', lw=0.6, height=0.65)
    for b, v in zip(bars, reds):
        ax.text(v + 2, b.get_y() + b.get_height()/2, f'{v:.0f}×',
                va='center', fontsize=10, fontweight='bold', color='#111')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel('Off-chip memory traffic reduction vs multi-kernel GPU baseline (×)')
    ax.set_title('Fig 3 — STAR Engine Traffic Reduction per Model Configuration', fontweight='bold')
    ax.set_xlim(0, max(reds) * 1.18)
    ax.grid(axis='x', ls='--')

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc='#B3D4F5', label='< 15×  (short context)'),
        Patch(fc='#4292C6', label='15–50×'),
        Patch(fc='#1B4F8A', label='50–150×'),
        Patch(fc='#0A2A4A', label='> 150×  (long context)'),
    ], fontsize=9, loc='lower right')
    plt.tight_layout()
    savefig('fig03_reduction_bars')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 — Reduction vs N scatter (with model families coloured)
# ─────────────────────────────────────────────────────────────────────────────
def fig04_reduction_vs_N():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    N_c   = np.logspace(7, 15.5, 400, base=2)

    # Analytical curves for different d_model
    for dm, H, col, lbl in [
        (128,  2,  '#9ECAE1', 'd=128, H=2'),
        (768,  12, '#4292C6', 'd=768, H=12'),
        (1024, 16, '#2171B5', 'd=1024, H=16'),
        (4096, 32, '#084594', 'd=4096, H=32'),
        (8192, 64, '#08306B', 'd=8192, H=64'),
    ]:
        reds_c = [MemoryTrafficModel.baseline(int(n),dm,H)['total_bytes'] /
                  MemoryTrafficModel.star(int(n),dm,H)['total_bytes'] for n in N_c]
        ax.loglog(N_c, reds_c, color=col, lw=1.8, ls='-', label=lbl, alpha=0.85)

    # Measured model points
    families = {'BERT':'o','GPT-2':'s','LLaMA':'D','Mistral':'^','Long':'P'}
    for m in MODELS:
        family = next((k for k in families if k in m['name']), 'Long')
        ax.scatter(m['N'], reduction(m), s=80, zorder=7,
                   marker=families[family], color='#222', edgecolor='white', lw=0.8)
        ax.annotate(m['name'], xy=(m['N'], reduction(m)),
                    xytext=(6, 2), textcoords='offset points', fontsize=7.5, color='#333')

    ax.set_xlabel('Sequence length $N$')
    ax.set_ylabel('Traffic reduction factor (×)')
    ax.set_title('Fig 4 — Reduction Factor vs Sequence Length\n(annotated with measured model points)', fontweight='bold')
    ax.legend(fontsize=8.5, title='d_model config', loc='upper left')
    ax.grid(True, which='both', ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:.0f}×'))
    savefig('fig04_reduction_vs_N')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5 — Roofline model (A100 roofline with STAR and baseline workpoints)
# ─────────────────────────────────────────────────────────────────────────────
def fig05_roofline():
    fig, ax = plt.subplots(figsize=(8, 5.5))
    BW, PEAK = 2000, 312000   # A100: 2 TB/s BW, 312 TFLOPS FP16
    AI = np.logspace(-2, 4, 500)
    roof = np.minimum(AI * BW, PEAK)
    ax.loglog(AI, roof, 'k-', lw=2.5, label='A100 HBM2 roofline', zorder=5)
    ax.fill_between(AI, roof, PEAK*3, alpha=0.04, color='k')
    ax.axhline(PEAK,       color='k', ls=':', lw=1, alpha=0.4)
    ax.axvline(PEAK / BW,  color='k', ls=':', lw=1, alpha=0.4)
    ax.text(PEAK/BW*1.12, 700, 'Compute–memory\nboundary', fontsize=8.5, color='#555')

    highlight = {
        'BERT-base':    (C_GOLD,   'o'),
        'GPT-2-small':  ('#E8A02E','s'),
        'LLaMA-2-7B':   (C_BASE,   'D'),
        'LLaMA-3-8B':   (C_STAR,   'D'),
        'Long-ctx-32K': ('#0A3F70','P'),
    }
    for m in MODELS:
        if m['name'] not in highlight: continue
        N,dm,H = m['N'], m['d_model'], m['H']
        flops   = 4 * H * N * N * (dm//H) * 2
        bAI = flops / base_bytes(m); sAI = flops / star_bytes(m)
        bP  = min(bAI*BW, PEAK);     sP  = min(sAI*BW, PEAK)
        col, mk = highlight[m['name']]
        ax.scatter(bAI, bP, color=col, s=100, marker=mk, zorder=7, alpha=0.55, edgecolor='#555', lw=0.8)
        ax.scatter(sAI, sP, color=col, s=110, marker=mk, zorder=8, edgecolor='#222', lw=1)
        ax.annotate('', xy=(sAI, sP), xytext=(bAI, bP),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.8))
        ax.text(sAI*1.3, sP*0.88, m['name'], fontsize=8, color=col, fontweight='bold')

    ax.scatter([], [], color='#888', s=80, marker='o', alpha=0.55, label='Baseline (dim)')
    ax.scatter([], [], color='#888', s=90, marker='o',              label='STAR Engine')
    ax.annotate('', xy=(2, 4000), xytext=(0.15, 300),
                arrowprops=dict(arrowstyle='->', color=C_ACCENT, lw=1.5))
    ax.text(0.3, 500, 'STAR shifts\nworkloads\ncompute-bound', fontsize=8.5, color=C_ACCENT)
    ax.set_xlabel('Arithmetic intensity (FLOPs / byte)')
    ax.set_ylabel('Attainable performance (GFLOPS)')
    ax.set_title('Fig 5 — Roofline Analysis: STAR Engine vs Baseline on A100', fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, which='both', ls='--')
    ax.set_xlim(0.01, 2000); ax.set_ylim(50, PEAK * 2.5)
    savefig('fig05_roofline')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6 — Cycle breakdown per model (stacked bar: fetch / compute / write)
# ─────────────────────────────────────────────────────────────────────────────
def fig06_cycle_breakdown():
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [m['name'] for m in MODELS]
    x     = np.arange(len(names))
    T     = TILE

    fetch_cyc, score_cyc, smax_cyc, pv_cyc, write_cyc = [], [], [], [], []
    for m in MODELS:
        N, d = m['N'], d_head(m)
        n_t  = math.ceil(N / T)
        fq   = n_t * (d // T + 2)          # fetch Q (K hidden)
        sc   = n_t * n_t * (d + 2)          # systolic scoring
        sm   = n_t * n_t * (3 + 2)          # online softmax
        pv   = n_t * n_t * T                # PV multiply
        wr   = n_t * (T * d // T + 2)       # write O
        total = fq + sc + sm + pv + wr
        fetch_cyc.append(fq   / total * 100)
        score_cyc.append(sc   / total * 100)
        smax_cyc.append(sm   / total * 100)
        pv_cyc.append(pv    / total * 100)
        write_cyc.append(wr   / total * 100)

    b1 = ax.bar(x, fetch_cyc, label='Fetch Q/K (DMA)',   color='#AED6F1', edgecolor='w', lw=0.5)
    b2 = ax.bar(x, score_cyc, bottom=fetch_cyc,          label='Systolic scoring', color='#1B7FC4', edgecolor='w', lw=0.5)
    b3 = ax.bar(x, smax_cyc,  bottom=[a+b for a,b in zip(fetch_cyc,score_cyc)],
                label='Online softmax', color='#2CA44E', edgecolor='w', lw=0.5)
    b4 = ax.bar(x, pv_cyc,    bottom=[a+b+c for a,b,c in zip(fetch_cyc,score_cyc,smax_cyc)],
                label='PV multiply',   color='#E8A02E', edgecolor='w', lw=0.5)
    b5 = ax.bar(x, write_cyc, bottom=[a+b+c+d for a,b,c,d in zip(fetch_cyc,score_cyc,smax_cyc,pv_cyc)],
                label='Write O (DMA)', color='#E07B54', edgecolor='w', lw=0.5)

    ax.set_xticks(x); ax.set_xticklabels(names, rotation=32, ha='right', fontsize=9)
    ax.set_ylabel('Cycle distribution (%)')
    ax.set_title('Fig 6 — STAR Pipeline Cycle Breakdown per Model (% of total cycles)', fontweight='bold')
    ax.set_ylim(0, 108); ax.legend(fontsize=9, loc='upper right', ncol=2)
    ax.grid(axis='y', ls='--')
    plt.tight_layout()
    savefig('fig06_cycle_breakdown')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 7 — Area & power design space (tile size × d_head grid)
# ─────────────────────────────────────────────────────────────────────────────
def fig07_area_power_space():
    T_vals  = [4, 8, 16, 32, 64]
    DH_vals = [32, 64, 128]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    # (a) Total area heatmap
    ax = axes[0]
    area_grid = np.array([[area_power(T, dh)['total_mm2'] for T in T_vals] for dh in DH_vals])
    im = ax.imshow(area_grid, aspect='auto', cmap='Blues', origin='lower')
    ax.set_xticks(range(len(T_vals))); ax.set_xticklabels(T_vals)
    ax.set_yticks(range(len(DH_vals))); ax.set_yticklabels(DH_vals)
    ax.set_xlabel('Tile size T'); ax.set_ylabel('d_head')
    ax.set_title('(a) Total area (mm²)', fontweight='bold')
    for i, dh in enumerate(DH_vals):
        for j, T in enumerate(T_vals):
            ax.text(j, i, f'{area_grid[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if area_grid[i,j]>5 else '#222')
    plt.colorbar(im, ax=ax, shrink=0.8, label='mm²')

    # (b) Power vs Tile size lines
    ax = axes[1]
    for dh, col in [(32, '#9ECAE1'), (64, '#4292C6'), (128, '#084594')]:
        pows  = [area_power(T, dh)['total_mW'] for T in T_vals]
        areas = [area_power(T, dh)['total_mm2'] for T in T_vals]
        ax.plot(T_vals, pows,  'o-', color=col, lw=2, ms=7, label=f'd_head={dh}')
    ax.set_xlabel('Tile size T'); ax.set_ylabel('Total power (mW) @ 500 MHz')
    ax.set_title('(b) Power vs tile size', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.set_xticks(T_vals)

    # (c) TOPS/W energy efficiency
    ax = axes[2]
    for dh, col in [(32, '#FDAE6B'), (64, '#E6550D'), (128, '#7F2704')]:
        tops = [area_power(T, dh)['tops_W'] for T in T_vals]
        ax.plot(T_vals, tops, 's-', color=col, lw=2, ms=7, label=f'd_head={dh}')
    ax.set_xlabel('Tile size T'); ax.set_ylabel('Energy efficiency (TOPS/W)')
    ax.set_title('(c) Energy efficiency vs tile size', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.set_xticks(T_vals)

    plt.suptitle('Fig 7 — Design Space Exploration @ 28nm, 500 MHz', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    savefig('fig07_area_power_space')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 8 — Pipeline utilisation vs N for different tile sizes
# ─────────────────────────────────────────────────────────────────────────────
def fig08_utilisation():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    N_sw = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    T_vals = [4, 8, 16, 32, 64]
    colors = ['#9ECAE1', '#4292C6', '#2171B5', '#08519C', '#08306B']

    # (a) Utilisation %
    ax = axes[0]
    for T, col in zip(T_vals, colors):
        utils = []
        for N in N_sw:
            d = 64; n_t = math.ceil(N / T)
            sc = n_t * n_t * (d + 2)
            total = n_t*(d//T+2) + sc + n_t*n_t*5 + n_t*n_t*T + n_t*(T*d//T+2)
            mac   = 2 * N * N * d * 2
            util  = min(mac / (T * T * total) * 100, 100)
            utils.append(util)
        ax.semilogx(N_sw, utils, 'o-', color=col, lw=2, ms=6, base=2, label=f'T={T}')
    ax.axhline(80, color=C_ACCENT, ls='--', lw=1.5, label='80% target')
    ax.set_xlabel('Sequence length N'); ax.set_ylabel('Systolic array utilisation (%)')
    ax.set_title('(a) Utilisation vs N', fontweight='bold')
    ax.set_ylim(0, 105); ax.legend(fontsize=9); ax.grid(True, ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))

    # (b) Total cycles vs N
    ax = axes[1]
    for T, col in zip(T_vals, colors):
        cycs = [star_cycles(N, 64, T) for N in N_sw]
        ax.loglog(N_sw, cycs, 'o-', color=col, lw=2, ms=6, base=2, label=f'T={T}')
    ax.set_xlabel('Sequence length N'); ax.set_ylabel('Total cycles (1 head, d_head=64)')
    ax.set_title('(b) Cycle count vs N', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'{x/1e6:.1f}M' if x>=1e6 else f'{x/1e3:.0f}K' if x>=1e3 else f'{x:.0f}'))

    plt.suptitle('Fig 8 — Pipeline Utilisation & Cycle Count', fontsize=13, fontweight='bold')
    plt.tight_layout()
    savefig('fig08_utilisation')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 9 — Area breakdown pie chart per configuration
# ─────────────────────────────────────────────────────────────────────────────
def fig09_area_breakdown():
    configs = [(8, 64, 'T=8, d=64 (default)'), (16, 64, 'T=16, d=64'), (32, 128, 'T=32, d=128')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    pie_colors = ['#1B7FC4', '#2CA44E', '#E07B54', '#7B5EA7']
    labels = ['Systolic\narray', 'Online\nsoftmax', 'PV\nmultiply', 'DMA +\nSRAM']

    for ax, (T, dh, title) in zip(axes, configs):
        ap = area_power(T, dh)
        sys_a  = ap['sys_GE']  * 1.5e-6
        sft_a  = ap['sft_GE']  * 1.5e-6
        pv_a   = ap['pv_GE']   * 1.5e-6
        misc_a = ap['total_GE']*1.5e-6 - sys_a - sft_a - pv_a + ap['sram_mm2']
        vals   = [sys_a, sft_a, pv_a, misc_a]

        wedges, texts, autotexts = ax.pie(
            vals, labels=labels, colors=pie_colors, autopct='%1.1f%%',
            startangle=90, pctdistance=0.72,
            wedgeprops=dict(edgecolor='white', linewidth=1.5))
        for at in autotexts: at.set_fontsize(8.5)
        for t  in texts:     t.set_fontsize(9)
        ax.set_title(f'{title}\nTotal: {ap["total_mm2"]:.3f} mm²\nPower: {ap["total_mW"]:.1f} mW',
                     fontsize=9.5, fontweight='bold')

    plt.suptitle('Fig 9 — Area Breakdown @ 28nm, 500 MHz (Analytical CACTI Model)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    savefig('fig09_area_breakdown')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 10 — Numerical accuracy: tiled vs standard across model sizes
# ─────────────────────────────────────────────────────────────────────────────
def fig10_accuracy():
    np.random.seed(42)
    N_vals = [16, 32, 64, 128, 256]
    d_vals = [8, 16, 32, 64]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # (a) Error vs sequence length for different d_head
    ax = axes[0]
    for d, col in zip(d_vals, ['#9ECAE1','#4292C6','#1B4F8A','#08306B']):
        errs = []
        for N in N_vals:
            Q = np.random.uniform(-0.3, 0.3, (N, d)).astype(np.float64)
            K = np.random.uniform(-0.3, 0.3, (N, d)).astype(np.float64)
            V = np.random.uniform(-0.3, 0.3, (N, d)).astype(np.float64)
            ref = std_attn(Q, K, V)
            out = tiled_attn(Q, K, V)
            errs.append(float(np.abs(ref - out).max()))
        ax.semilogy(N_vals, errs, 'o-', color=col, lw=2, ms=7, label=f'd_head={d}')
    ax.axhline(1e-14, color='green', ls='--', lw=1.5, label='Machine ε (FP64)')
    ax.set_xlabel('Sequence length N'); ax.set_ylabel('Max absolute error vs standard attention')
    ax.set_title('(a) FP64 tiled vs standard', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')

    # (b) Error distribution violin for key models
    ax = axes[1]
    all_errors = {}
    for m in [MODELS[1], MODELS[3], MODELS[6], MODELS[7]]:
        N_a = min(m['N'], 64); d = d_head(m)
        errs = []
        for seed in range(20):
            np.random.seed(seed)
            Q = np.random.uniform(-0.3, 0.3, (N_a, d)).astype(np.float64)
            K = np.random.uniform(-0.3, 0.3, (N_a, d)).astype(np.float64)
            V = np.random.uniform(-0.3, 0.3, (N_a, d)).astype(np.float64)
            errs.append(float(np.abs(std_attn(Q,K,V) - tiled_attn(Q,K,V)).max()))
        all_errors[m['name']] = errs

    positions = range(len(all_errors))
    vp = ax.violinplot(list(all_errors.values()), positions=list(positions),
                       showmeans=True, showmedians=True)
    for pc in vp['bodies']:
        pc.set_facecolor(C_STAR); pc.set_alpha(0.6)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(list(all_errors.keys()), rotation=15, ha='right')
    ax.set_ylabel('Max absolute error (20 random seeds)')
    ax.set_title('(b) Error distribution (violin, 20 seeds)', fontweight='bold')
    ax.set_yscale('log')
    ax.axhline(1e-5, color='orange', ls='--', lw=1.2, label='Q8.8 tolerance')
    ax.legend(fontsize=9); ax.grid(axis='y', ls='--')

    plt.suptitle('Fig 10 — Numerical Accuracy: Tiled vs Standard Attention', fontsize=13, fontweight='bold')
    plt.tight_layout()
    savefig('fig10_accuracy')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 11 — Energy efficiency comparison (TOPS/W vs prior work)
# ─────────────────────────────────────────────────────────────────────────────
def fig11_energy_comparison():
    prior_work = [
        # name,                    TOPS/W,  type,     marker
        ('A100 GPU\n(attention)',   0.15,   'GPU',    'o'),
        ('H100 GPU\n(attention)',   0.28,   'GPU',    'o'),
        ('A3 (MICRO 2020)',        1.2,    'ASIC',   's'),
        ('ELSA (ISCA 2021)',       1.8,    'ASIC',   's'),
        ('SpAtten (HPCA 2021)',    2.1,    'ASIC',   's'),
        ('SystolicAttn (2025)',    2.8,    'ASIC',   's'),
        ('FLASH-D (2025)',         3.1,    'ASIC',   's'),
        ('STAR T=8,d=64\n(ours)',  area_power(8,64)['tops_W'],  'STAR','D'),
        ('STAR T=16,d=64\n(ours)', area_power(16,64)['tops_W'], 'STAR','D'),
        ('STAR T=32,d=64\n(ours)', area_power(32,64)['tops_W'], 'STAR','D'),
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    type_col = {'GPU': '#D65A2E', 'ASIC': '#4292C6', 'STAR': '#1B4F8A'}
    for name, tops_w, typ, mk in prior_work:
        col = type_col[typ]
        ms  = 130 if typ == 'STAR' else 90
        ax.scatter(name.replace('\n', '\n'), tops_w, color=col, s=ms,
                   marker=mk, zorder=5, edgecolor='white', lw=1)

    # Bar chart instead for clarity
    ax.cla()
    names   = [pw[0] for pw in prior_work]
    topsw   = [pw[1] for pw in prior_work]
    types   = [pw[2] for pw in prior_work]
    cols    = [type_col[t] for t in types]
    x       = range(len(names))
    bars    = ax.bar(x, topsw, color=cols, edgecolor='white', lw=0.6,
                     width=0.65)
    for b, v, t in zip(bars, topsw, types):
        fw = 'bold' if t == 'STAR' else 'normal'
        ax.text(b.get_x()+b.get_width()/2, v+0.04, f'{v:.2f}',
                ha='center', va='bottom', fontsize=8.5, fontweight=fw)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8.5)
    ax.set_ylabel('Energy efficiency (TOPS/W)')
    ax.set_title('Fig 11 — Energy Efficiency vs Prior Work\n(analytical @ 28nm 500 MHz for STAR)', fontweight='bold')
    ax.grid(axis='y', ls='--')
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc=type_col['GPU'],  label='GPU baseline'),
        Patch(fc=type_col['ASIC'], label='Prior ASIC work'),
        Patch(fc=type_col['STAR'], label='STAR Engine (this work)'),
    ], fontsize=9)
    plt.tight_layout()
    savefig('fig11_energy_comparison')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 12 — Context length scaling: STAR advantage grows super-linearly
# ─────────────────────────────────────────────────────────────────────────────
def fig12_context_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    N_vals = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    d_m, H = 4096, 32

    base_list = [MemoryTrafficModel.baseline(N, d_m, H)['total_MB'] for N in N_vals]
    star_list  = [MemoryTrafficModel.star(N, d_m, H)['total_MB']    for N in N_vals]
    red_list   = [b/s for b, s in zip(base_list, star_list)]

    # (a) Absolute traffic
    ax = axes[0]
    ax.loglog(N_vals, base_list, 'o-', color=C_BASE,  lw=2, ms=6, label='Baseline (GPU)')
    ax.loglog(N_vals, star_list, 'o-', color=C_STAR,  lw=2, ms=6, label='STAR Engine')
    ax.fill_between(N_vals, star_list, base_list, alpha=0.12, color=C_ACCENT, label='Saved traffic')
    ax.set_xlabel('Context length (tokens)'); ax.set_ylabel('Traffic per layer (MB)')
    ax.set_title('(a) Absolute traffic vs context length', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    # Mark key context lengths
    for N_mark, label in [(512,'BERT'), (1024,'GPT-2'), (4096,'LLaMA-2'), (8192,'LLaMA-3')]:
        idx = N_vals.index(N_mark) if N_mark in N_vals else -1
        if idx >= 0:
            ax.axvline(N_mark, color='#ccc', ls=':', lw=1)
            ax.text(N_mark*1.05, 0.1, label, fontsize=7.5, color='#888', rotation=90, va='bottom')

    # (b) Reduction factor
    ax = axes[1]
    ax.loglog(N_vals, red_list, 'D-', color=C_STAR, lw=2.5, ms=8, label='Reduction factor')
    ax.fill_between(N_vals, 1, red_list, alpha=0.12, color=C_STAR)
    for N_mark, label in [(512,'BERT'), (1024,'GPT-2'), (4096,'LLaMA-2'), (8192,'LLaMA-3')]:
        if N_mark in N_vals:
            i = N_vals.index(N_mark)
            ax.scatter(N_mark, red_list[i], s=120, color=C_BASE, zorder=6, marker='*')
            ax.annotate(f'{red_list[i]:.0f}×\n{label}', xy=(N_mark, red_list[i]),
                        xytext=(N_mark*1.5, red_list[i]*0.6), fontsize=8, color='#333',
                        arrowprops=dict(arrowstyle='->', color='#aaa', lw=0.8))
    ax.set_xlabel('Context length (tokens)'); ax.set_ylabel('Traffic reduction (×)')
    ax.set_title('(b) Reduction factor grows linearly with N', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:.0f}×'))

    plt.suptitle('Fig 12 — Context Length Scaling (d=4096, H=32 — LLaMA family)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    savefig('fig12_context_scaling')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 13 — Summary dashboard (4-panel overview, paper abstract figure)
# ─────────────────────────────────────────────────────────────────────────────
def fig13_summary_dashboard():
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    # Panel A: traffic log-log
    ax = fig.add_subplot(gs[0, :2])
    N_c = np.logspace(7, 15.5, 400, base=2)
    ax.loglog(N_c,[MemoryTrafficModel.baseline(int(n),4096,32)['total_MB'] for n in N_c],
              color=C_BASE, lw=2.5, label='Baseline O(N²)')
    ax.loglog(N_c,[MemoryTrafficModel.star(int(n),4096,32)['total_MB']    for n in N_c],
              color=C_STAR, lw=2.5, label='STAR O(N)')
    for m in [MODELS[1], MODELS[7], MODELS[10]]:
        ax.scatter(m['N'], base_MB(m), color=C_BASE, s=60, zorder=6, marker='D')
        ax.scatter(m['N'], star_MB(m), color=C_STAR, s=60, zorder=6, marker='D')
        ax.annotate(f'{reduction(m):.0f}×', xy=(m['N'], star_MB(m)),
                    xytext=(8, 5), textcoords='offset points', fontsize=8.5,
                    color=C_STAR, fontweight='bold')
    ax.set_xlabel('Sequence length N'); ax.set_ylabel('Off-chip traffic (MB)')
    ax.set_title('A — Memory Traffic: O(N²) baseline vs O(N) STAR', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))

    # Panel B: reduction bars (top-5)
    ax = fig.add_subplot(gs[0, 2])
    top5 = sorted(MODELS, key=lambda m: reduction(m), reverse=True)[:5]
    reds = [reduction(m) for m in top5]
    names= [m['name']   for m in top5]
    bars = ax.barh(range(5), reds, color=C_STAR, edgecolor='w', height=0.6)
    for b, v in zip(bars, reds):
        ax.text(v+2, b.get_y()+b.get_height()/2, f'{v:.0f}×', va='center', fontsize=9, fontweight='bold')
    ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('Reduction (×)'); ax.set_title('B — Top-5 Reductions', fontweight='bold')
    ax.grid(axis='x', ls='--')

    # Panel C: area breakdown
    ax = fig.add_subplot(gs[1, 0])
    ap = area_power(8, 64)
    vals   = [ap['sys_GE']*1.5e-6, ap['sft_GE']*1.5e-6, ap['pv_GE']*1.5e-6, ap['sram_mm2']]
    labels = ['Systolic', 'Softmax', 'PV mult', 'SRAM']
    wedges, _, autos = ax.pie(vals, labels=labels, autopct='%1.0f%%',
        colors=['#1B7FC4','#2CA44E','#E07B54','#7B5EA7'],
        startangle=90, pctdistance=0.75,
        wedgeprops=dict(edgecolor='white', linewidth=1.5))
    for a in autos: a.set_fontsize(8)
    ax.set_title(f'C — Area breakdown\n(T=8, d=64, {ap["total_mm2"]:.3f} mm²)', fontweight='bold', fontsize=10)

    # Panel D: TOPS/W
    ax = fig.add_subplot(gs[1, 1])
    T_v = [4, 8, 16, 32, 64]
    for dh, col, lbl in [(32,'#9ECAE1','d=32'),(64,'#4292C6','d=64'),(128,'#084594','d=128')]:
        ax.plot(T_v,[area_power(T,dh)['tops_W'] for T in T_v],'o-',color=col,lw=2,ms=6,label=lbl)
    ax.set_xlabel('Tile size T'); ax.set_ylabel('TOPS/W')
    ax.set_title('D — Energy efficiency', fontweight='bold', fontsize=10)
    ax.legend(fontsize=8); ax.grid(True, ls='--'); ax.set_xticks(T_v)

    # Panel E: utilisation vs N
    ax = fig.add_subplot(gs[1, 2])
    N_sw = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    for T, col in [(4,'#9ECAE1'),(8,'#4292C6'),(16,'#08519C'),(32,'#08306B')]:
        utils = []
        for N in N_sw:
            d=64; n_t=math.ceil(N/T)
            sc=n_t*n_t*(d+2); total=n_t*(d//T+2)+sc+n_t*n_t*5+n_t*n_t*T+n_t*(T*d//T+2)
            utils.append(min(2*N*N*d*2/(T*T*total)*100, 100))
        ax.semilogx(N_sw, utils, 'o-', color=col, lw=2, ms=5, base=2, label=f'T={T}')
    ax.axhline(80, color=C_ACCENT, ls='--', lw=1.2)
    ax.text(70, 82, '80% target', fontsize=7.5, color=C_ACCENT)
    ax.set_xlabel('N'); ax.set_ylabel('Utilisation (%)')
    ax.set_title('E — Pipeline utilisation', fontweight='bold', fontsize=10)
    ax.set_ylim(0, 105); ax.legend(fontsize=8); ax.grid(True, ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))

    fig.suptitle('STAR Engine — Overview Dashboard  |  IIT Jammu 2026',
                 fontsize=14, fontweight='bold', y=1.01)
    savefig('fig13_summary_dashboard')

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('\n' + '='*65)
    print('  STAR ENGINE — GENERATING ALL 13 PAPER FIGURES')
    print('  IIT Jammu, 2026')
    print('='*65 + '\n')

    funcs = [
        ('Fig 01 — Traffic vs N (log-log)',          fig01_traffic_vs_N),
        ('Fig 02 — Traffic breakdown: IO vs inter',  fig02_traffic_breakdown),
        ('Fig 03 — Reduction factor bars (sorted)',  fig03_reduction_bars),
        ('Fig 04 — Reduction vs N scatter',          fig04_reduction_vs_N),
        ('Fig 05 — Roofline model (A100)',            fig05_roofline),
        ('Fig 06 — Cycle breakdown stacked bar',     fig06_cycle_breakdown),
        ('Fig 07 — Area/power design space',         fig07_area_power_space),
        ('Fig 08 — Pipeline utilisation',            fig08_utilisation),
        ('Fig 09 — Area breakdown pie',              fig09_area_breakdown),
        ('Fig 10 — Numerical accuracy',              fig10_accuracy),
        ('Fig 11 — Energy efficiency comparison',    fig11_energy_comparison),
        ('Fig 12 — Context length scaling',          fig12_context_scaling),
        ('Fig 13 — Summary dashboard (all panels)',  fig13_summary_dashboard),
    ]

    for label, fn in funcs:
        print(f'  {label}')
        fn()

    # Save master data JSON
    master = dict(
        models=[dict(
            name=m['name'], N=m['N'], d_model=m['d_model'], H=m['H'],
            d_head=d_head(m), layers=m['layers'],
            base_MB=round(base_MB(m),4), star_MB=round(star_MB(m),4),
            reduction=round(reduction(m),2),
            inter_MB=round(inter_bytes(m)/1e6, 4),
            cycles_per_head=star_cycles(m['N'], d_head(m)),
        ) for m in MODELS],
        synthesis=[area_power(T, dh)
                   for T, dh in [(4,32),(8,32),(8,64),(16,64),(32,64),(32,128),(64,128)]],
    )
    with open(DATA_DIR/'all_results.json','w') as f:
        json.dump(master, f, indent=2)
    print(f'\n  ✓  Data: {DATA_DIR}/all_results.json')
    print(f'\n  All figures in: {FIG_DIR}')
    print('='*65)
