"""
plot_paper_figures.py  — Re-generate all paper figures from saved JSON
IIT Jammu, 2026

Run this any time after run_benchmark.py to regenerate figures
without re-running simulations:

    python3 plot_paper_figures.py
"""
import json, math, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__),'..','golden'))
from attention import MemoryTrafficModel

DATA_DIR = Path(__file__).parent.parent / 'results' / 'data'
FIG_DIR  = Path(__file__).parent.parent / 'results' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(DATA_DIR/'results.json') as f:
    data = json.load(f)
results = data['results']

plt.rcParams.update({'font.size':11, 'font.family':'DejaVu Sans',
                     'axes.linewidth':0.8, 'figure.dpi':150})

# ── Figure 3 ─────────────────────────────────────────────────────────────────
def fig3():
    fig, ax = plt.subplots(figsize=(7.5,4.8))
    N_c = np.logspace(7, 15.5, 400, base=2)
    for dm,H,ls,cb,cs,lab in [
        (768, 12,'-', '#D65A2E','#1B7FC4','d=768, H=12'),
        (4096,32,'--','#A03018','#0A3F70','d=4096, H=32'),
    ]:
        ax.loglog(N_c,[MemoryTrafficModel.baseline(int(n),dm,H)['total_MB'] for n in N_c],
                  color=cb, lw=1.8, ls=ls, label=f'Baseline ({lab})', alpha=0.75)
        ax.loglog(N_c,[MemoryTrafficModel.star(int(n),dm,H)['total_MB'] for n in N_c],
                  color=cs, lw=2, ls=ls, label=f'STAR ({lab})')
    for r in results:
        col = '#D65A2E' if r['d_model']<=768 else '#A03018'
        scol= '#1B7FC4' if r['d_model']<=768 else '#0A3F70'
        bc  = MemoryTrafficModel.baseline(r['N'],r['d_model'],r['H'])['total_MB']
        sc  = MemoryTrafficModel.star(r['N'],r['d_model'],r['H'])['total_MB']
        ax.scatter(r['N'],bc,color=col,  s=55,zorder=6,marker='x',lw=2)
        ax.scatter(r['N'],sc,color=scol, s=55,zorder=6,marker='x',lw=2)
        if r['name'] in ('BERT-base','LLaMA-3-8B','Long-ctx-32K'):
            ax.annotate(f"  {r['reduction']:.0f}× — {r['name']}",
                        xy=(r['N'],sc), fontsize=7.5, color='#1B4F8A', va='center')
    ax.set_xlabel('Sequence length $N$', fontsize=12)
    ax.set_ylabel('Off-chip memory traffic per layer (MB, FP16)', fontsize=11)
    ax.set_title('STAR Engine: O(N) Traffic vs O(N²) Baseline', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8.5, ncol=2, loc='upper left', framealpha=0.92)
    ax.grid(True,which='both',alpha=0.22,ls='--')
    ax.set_xlim(100,1e5); ax.set_ylim(0.05,1e7)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    plt.tight_layout()
    for ext in ('png','pdf'): plt.savefig(FIG_DIR/f'fig3_memory_traffic.{ext}',dpi=300,bbox_inches='tight')
    plt.close(); print(f"  ✓ Fig3 saved")

def fig4():
    fig, ax = plt.subplots(figsize=(7.5,4.8))
    BW=2000; PEAK=312000
    AI=np.logspace(-2,4,500)
    roof=np.minimum(AI*BW,PEAK)
    ax.loglog(AI,roof,'k-',lw=2.5,label='A100 roofline')
    ax.axhline(PEAK,color='k',ls=':',alpha=0.3)
    ax.axvline(PEAK/BW,color='k',ls=':',alpha=0.3)
    ax.text(PEAK/BW*1.1,500,'Compute–\nmemory\nboundary',fontsize=8,color='#555')
    hi={'BERT-base':'#E8593C','GPT-2-small':'#E8A02E','LLaMA-3-8B':'#1B7FC4','Long-ctx-32K':'#0A3F70'}
    for r in results:
        if r['name'] not in hi: continue
        N,dm,H=r['N'],r['d_model'],r['H']
        fl=4*H*N*N*(dm//H)*2
        bB=MemoryTrafficModel.baseline(N,dm,H)['total_bytes']
        sB=MemoryTrafficModel.star(N,dm,H)['total_bytes']
        bAI=fl/bB; sAI=fl/sB
        bP=min(bAI*BW,PEAK); sP=min(sAI*BW,PEAK)
        col=hi[r['name']]
        ax.scatter(bAI,bP,color=col,s=90,marker='o',zorder=6,alpha=0.6)
        ax.scatter(sAI,sP,color=col,s=90,marker='^',zorder=6)
        ax.annotate('',xy=(sAI,sP),xytext=(bAI,bP),
                    arrowprops=dict(arrowstyle='->',color=col,lw=1.5))
        ax.text(sAI*1.25,sP,r['name'],fontsize=7.5,color=col,va='center')
    ax.scatter([],[],color='gray',marker='o',s=60,label='Baseline')
    ax.scatter([],[],color='gray',marker='^',s=60,label='STAR Engine')
    ax.set_xlabel('Arithmetic Intensity (FLOPs/byte)',fontsize=12)
    ax.set_ylabel('Performance (GFLOPS)',fontsize=12)
    ax.set_title('Roofline: STAR Shifts Attention Compute-Bound',fontsize=12,fontweight='bold')
    ax.legend(fontsize=9,loc='upper left',framealpha=0.92)
    ax.grid(True,which='both',alpha=0.22,ls='--')
    ax.set_xlim(0.01,2000); ax.set_ylim(100,PEAK*2)
    plt.tight_layout()
    for ext in ('png','pdf'): plt.savefig(FIG_DIR/f'fig4_roofline.{ext}',dpi=300,bbox_inches='tight')
    plt.close(); print(f"  ✓ Fig4 saved")

def fig5():
    fig, ax = plt.subplots(figsize=(10,5))
    names=[r['name'] for r in results]
    reds =[r['reduction'] for r in results]
    cols =['#B3D4F5' if x<20 else '#4A90D9' if x<80 else '#1B4F8A' for x in reds]
    bars =ax.bar(range(len(names)),reds,color=cols,edgecolor='#ffffff',lw=0.6)
    for b,v in zip(bars,reds):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,
                f'{v:.0f}×',ha='center',va='bottom',fontsize=9,fontweight='bold',color='#222')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names,rotation=32,ha='right',fontsize=9.5)
    ax.set_ylabel('Memory traffic reduction (×)',fontsize=12)
    ax.set_title('STAR Engine — Off-chip Traffic Reduction vs Multi-Kernel GPU Baseline',
                 fontsize=12,fontweight='bold')
    ax.grid(axis='y',alpha=0.3,ls='--'); ax.set_ylim(0,max(reds)*1.18)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc='#B3D4F5',label='< 20×'),
                        Patch(fc='#4A90D9',label='20–80×'),
                        Patch(fc='#1B4F8A',label='> 80×')],fontsize=9,loc='upper left')
    plt.tight_layout()
    for ext in ('png','pdf'): plt.savefig(FIG_DIR/f'fig5_reduction.{ext}',dpi=300,bbox_inches='tight')
    plt.close(); print(f"  ✓ Fig5 saved")

def fig6():
    fig, ax = plt.subplots(figsize=(6.5,4.2))
    errs =[r['max_err']   for r in results]
    reds =[r['reduction'] for r in results]
    names=[r['name']      for r in results]
    ax.scatter(reds,errs,s=90,color='#4292C6',zorder=5,edgecolor='#1B4F8A',lw=0.8)
    for n,rx,er in zip(names,reds,errs):
        ax.annotate(n,(rx,er),textcoords='offset points',xytext=(4,3),fontsize=7.5,color='#333')
    ax.axhline(1e-5, color='green', ls='--',lw=1.5,label='FP32 tolerance (1e-5)')
    ax.axhline(0.05, color='orange',ls='--',lw=1.5,label='Q8.8 tolerance (0.05)')
    ax.set_xlabel('Traffic reduction factor (×)',fontsize=11)
    ax.set_ylabel('Max absolute error vs standard attention',fontsize=10)
    ax.set_title('Numerical Accuracy vs. Traffic Reduction',fontsize=11,fontweight='bold')
    ax.set_yscale('log'); ax.legend(fontsize=8.5)
    ax.grid(True,which='both',alpha=0.25,ls='--')
    plt.tight_layout()
    for ext in ('png','pdf'): plt.savefig(FIG_DIR/f'fig6_accuracy.{ext}',dpi=300,bbox_inches='tight')
    plt.close(); print(f"  ✓ Fig6 saved")

def fig7():
    import sys; sys.path.insert(0,str(Path(__file__).parent))
    from run_benchmark import area_power_model, star_cycles
    fig, axes = plt.subplots(1,3,figsize=(13,4.2))
    T_vals=[4,8,16,32,64]
    ax=axes[0]
    for dh,col in [(32,'#9ECAE1'),(64,'#4292C6'),(128,'#084594')]:
        ax.plot(T_vals,[area_power_model(T,dh)['total_mm2'] for T in T_vals],
                'o-',color=col,lw=2,ms=7,label=f'd_head={dh}')
    ax.set_xlabel('Tile size T'); ax.set_ylabel('Total area (mm²)')
    ax.set_title('(a) Area vs tile size'); ax.legend(fontsize=8); ax.grid(True,alpha=0.3,ls='--')
    ax=axes[1]
    for dh,col in [(32,'#FDAE6B'),(64,'#E6550D'),(128,'#7F2704')]:
        ax.plot(T_vals,[area_power_model(T,dh)['total_mW'] for T in T_vals],
                's-',color=col,lw=2,ms=7,label=f'd_head={dh}')
    ax.set_xlabel('Tile size T'); ax.set_ylabel('Total power (mW)')
    ax.set_title('(b) Power vs tile size'); ax.legend(fontsize=8); ax.grid(True,alpha=0.3,ls='--')
    ax=axes[2]
    N_sw=[64,128,256,512,1024,2048,4096,8192]
    for T,col in [(4,'#9ECAE1'),(8,'#4292C6'),(16,'#08519C'),(32,'#08306B')]:
        ax.semilogx(N_sw,[star_cycles(n,64,T)['utilisation'] for n in N_sw],
                    'o-',color=col,lw=2,ms=6,base=2,label=f'T={T}')
    ax.axhline(80,color='green',ls=':',lw=1.5,alpha=0.7,label='80% target')
    ax.set_xlabel('Sequence length N'); ax.set_ylabel('Pipeline utilisation (%)')
    ax.set_title('(c) Utilisation vs N'); ax.set_ylim(0,105)
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3,ls='--')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x,_: f'$2^{{{int(round(math.log2(x)))}}}$' if x>0 else ''))
    plt.suptitle('STAR Engine — Design Space Exploration @ 28nm, 500 MHz',
                 fontsize=12,fontweight='bold',y=1.02)
    plt.tight_layout()
    for ext in ('png','pdf'): plt.savefig(FIG_DIR/f'fig7_design_space.{ext}',dpi=300,bbox_inches='tight')
    plt.close(); print(f"  ✓ Fig7 saved")

if __name__=='__main__':
    print(f"Regenerating figures from {DATA_DIR}/results.json ...\n")
    fig3(); fig4(); fig5(); fig6(); fig7()
    print(f"\nAll figures saved to {FIG_DIR}/")
