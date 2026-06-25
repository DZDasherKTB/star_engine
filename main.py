#!/usr/bin/env python3
"""
TERRA Engine — GPU Runner  (no-70B, no-gated, all fixes applied)
Runs on RTX 3060 6GB. No HuggingFace token needed.

Usage:
    python3 run_terra.py                    # 5 iterations
    python3 run_terra.py --iterations 10
    python3 run_terra.py --list             # show models + VRAM plan
"""
import argparse, json, math, os, sys, time, warnings
from datetime import datetime
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, BitsAndBytesConfig

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    EXCEL = True
except ImportError:
    EXCEL = False; print("[warn] pip install openpyxl for Excel output")

# ── MODELS ───────────────────────────────────────────────────────────────────
# (key, hf_id, display, family, params_M, n_layers, n_heads, d_model, d_head,
#  n_kv_heads, causal, vram_fp16_GB)
MODELS = [
    # BERT family — FP16, tiny
    ("bert-base",   "bert-base-uncased",                "BERT-base",           "bert",     110,  12, 12,  768,  64, 12, False, 0.44),
    ("bert-large",  "bert-large-uncased",               "BERT-large",          "bert",     336,  24, 16, 1024,  64, 16, False, 1.34),
    ("distilbert",  "distilbert-base-uncased",          "DistilBERT",          "distilbert",66,   6, 12,  768,  64, 12, False, 0.26),
    ("roberta",     "roberta-base",                     "RoBERTa-base",        "roberta",  125,  12, 12,  768,  64, 12, False, 0.50),
    # GPT-2 family — FP16
    ("gpt2",        "gpt2",                             "GPT-2-small",         "gpt2",     124,  12, 12,  768,  64, 12, True,  0.50),
    ("gpt2-medium", "gpt2-medium",                      "GPT-2-medium",        "gpt2",     345,  24, 16, 1024,  64, 16, True,  1.38),
    ("gpt2-large",  "gpt2-large",                       "GPT-2-large",         "gpt2",     774,  36, 20, 1280,  64, 20, True,  3.10),
    ("gpt2-xl",     "gpt2-xl",                          "GPT-2-XL",            "gpt2",    1558,  48, 25, 1600,  64, 25, True,  6.20),
    # EleutherAI — free
    ("gpt-neo",     "EleutherAI/gpt-neo-125m",          "GPT-Neo-125M",        "gpt-neo",  125,  12, 12,  768,  64, 12, True,  0.25),
    ("gpt-j-6b",    "EleutherAI/gpt-j-6b",              "GPT-J-6B",            "gpt-j",   6000,  28, 16, 4096, 256, 16, True, 12.00),
    # Falcon — free (TII)
    ("falcon-7b",   "tiiuae/falcon-7b",                 "Falcon-7B",           "falcon",  7000,  32, 71, 4544,  64,  1, True, 14.00),
    # Mistral — free
    ("mistral-7b",  "mistralai/Mistral-7B-v0.1",        "Mistral-7B",          "llama",   7000,  32, 32, 4096, 128,  8, True, 14.00),
    # DeepSeek — free (no token needed)
    ("ds-r1-7b",    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",  "DeepSeek-R1-7B",  "qwen2", 7000, 28, 28, 3584, 128,  4, True, 14.00),
    ("ds-r1-8b",    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-8B",  "llama", 8000, 32, 32, 4096, 128,  8, True, 16.00),
    # Qwen2 — free (Alibaba)
    ("qwen2-7b",    "Qwen/Qwen2-7B",                    "Qwen2-7B",            "qwen2",   7300,  28, 28, 3584, 128,  4, True, 14.60),
    ("qwen2.5-7b",  "Qwen/Qwen2.5-7B",                  "Qwen2.5-7B",          "qwen2",   7600,  28, 28, 3584, 128,  4, True, 15.20),
]

SEQ_LENS = {
    "bert":      [64,  128, 256, 512],
    "distilbert":[64,  128, 256, 512],
    "roberta":   [64,  128, 256, 512],
    "gpt2":      [64,  128, 256, 512, 1024],
    "gpt-neo":   [64,  128, 256, 512, 1024, 2048],
    "gpt-j":     [64,  128, 256, 512, 1024, 2048],
    "falcon":    [64,  128, 256, 512, 1024, 2048],
    "llama":     [64,  128, 256, 512, 1024, 2048, 4096],
    "qwen2":     [64,  128, 256, 512, 1024, 2048, 4096],
}

VRAM_GB = 0.0
if torch.cuda.is_available():
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9

def quant_plan(vram_fp16):
    """Return (quant_mode, bnb_config, torch_dtype) for this model."""
    HEADROOM = 1.5
    if not torch.cuda.is_available():
        return "fp32", None, torch.float32
    if vram_fp16 <= VRAM_GB - HEADROOM:
        return "fp16", None, torch.float16
    if vram_fp16 / 2 <= VRAM_GB - HEADROOM:
        bnb = BitsAndBytesConfig(load_in_8bit=True)
        return "int8", bnb, torch.float16
    if vram_fp16 / 4 <= VRAM_GB - HEADROOM:
        bnb = BitsAndBytesConfig(load_in_4bit=True,
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        return "int4", bnb, torch.float16
    # Too big even for INT4 on GPU alone
    return None, None, None   # skip

# ── TERRA TILING (FIXED: scale = 1/sqrt(d), float64 accumulation) ────────────
def terra_attention(Q, K, V, causal=False, T=8):
    """Exact TERRA tiling. Returns (O, stats_dict)."""
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)          # ← THE FIX (was 1/2^shift before)
    n_t   = math.ceil(N / T)
    O_out = np.zeros((N, d), dtype=np.float64)
    cyc_score = cyc_sm = cyc_pv = cyc_oh = 0

    for i_t in range(n_t):
        ie = min((i_t+1)*T, N); Tr = ie - i_t*T
        Qi = Q[i_t*T:ie].astype(np.float64)
        O_acc = np.zeros((Tr, d), dtype=np.float64)
        m_r   = np.full(Tr, -np.inf); l_r = np.zeros(Tr)

        for j_t in range(n_t):
            je = min((j_t+1)*T, N)
            Kj = K[j_t*T:je].astype(np.float64)
            Vj = V[j_t*T:je].astype(np.float64)
            Sij = (Qi @ Kj.T) * scale
            if causal:
                ri = np.arange(i_t*T, ie)[:, None]
                ci = np.arange(j_t*T, je)[None, :]
                Sij = np.where(ci > ri, -np.inf, Sij)
            fin  = np.isfinite(Sij)
            tmax = np.where(fin.any(1), np.where(fin, Sij, -np.inf).max(1), -np.inf)
            m_new = np.maximum(m_r, tmax)
            rsc   = np.exp(np.clip(m_r - m_new, -500, 0))
            Pij   = np.where(fin, np.exp(np.clip(Sij - m_new[:,None], -500, 0)), 0.0)
            l_r   = rsc*l_r + Pij.sum(1)
            O_acc = rsc[:,None]*O_acc + Pij @ Vj
            m_r   = m_new
            cyc_score += d; cyc_sm += 1+T+1; cyc_pv += 1; cyc_oh += 1

        safe = np.where(l_r > 0, l_r, 1.0)
        O_out[i_t*T:ie] = (O_acc / safe[:,None])[:Tr]
        cyc_oh += 3

    tot  = cyc_score + cyc_sm + cyc_pv + cyc_oh
    sB   = 4*N*d*2; bB = sB + 4*N*N*2
    return O_out.astype(np.float32), dict(
        cycles=tot, util=cyc_score/max(tot,1)*100,
        score_pct=cyc_score/max(tot,1)*100,
        softmax_pct=cyc_sm/max(tot,1)*100,
        pv_pct=cyc_pv/max(tot,1)*100,
        overhead_pct=cyc_oh/max(tot,1)*100,
        star_MB=sB/1e6, base_MB=bB/1e6,
        inter_MB=(bB-sB)/1e6,
        reduction=bB/sB,
        gops=cyc_score*2/(tot/500e6)/1e9,
    )

# ── MODEL LOADER ─────────────────────────────────────────────────────────────
def load_model(hf_id, quant_mode, bnb, dtype):
    kw = dict(trust_remote_code=True, ignore_mismatched_sizes=True)
    if bnb:   kw["quantization_config"] = bnb
    else:     kw["torch_dtype"] = dtype
    kw["device_map"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:    m = AutoModel.from_pretrained(hf_id, **kw)
    except: m = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    m.eval()
    return m

# ── FORWARD PASS ─────────────────────────────────────────────────────────────
def forward(model, family, N, seed):
    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    with torch.no_grad():
        if family in ("bert","distilbert","roberta"):
            ids  = torch.randint(1000, 28000, (1,N)).to(dev)
            mask = torch.ones(1, N, dtype=torch.long).to(dev)
            out  = model(ids, attention_mask=mask, output_hidden_states=True)
        else:
            ids = torch.randint(100, 45000, (1,N)).to(dev)
            out = model(ids, output_hidden_states=True)
    return [h.detach().cpu() for h in out.hidden_states]

# ── QKV EXTRACTION (FIXED: cast to model dtype before projection) ─────────────
def extract_qkv(model, family, li, hidden, n_heads, n_kv, d_head, d_model):
    B, N, _ = hidden.shape
    dev    = next(model.parameters()).device
    mdtype = next(model.parameters()).dtype
    hid    = hidden.to(device=dev, dtype=mdtype)   # ← THE FIX

    with torch.no_grad():
        if family == "bert":
            a = model.encoder.layer[li].attention.self
            Q = a.query(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.key(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = a.value(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "distilbert":
            a = model.transformer.layer[li].attention
            Q = a.q_lin(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.k_lin(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = a.v_lin(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "roberta":
            a = model.encoder.layer[li].attention.self
            Q = a.query(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.key(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = a.value(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "gpt2":
            a   = model.h[li].attn
            qkv = a.c_attn(hid)
            Qf,Kf,Vf = qkv.split(d_model, dim=-1)
            Q = Qf.view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = Kf.view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = Vf.view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "gpt-neo":
            a = model.transformer.h[li].attn.attention
            Q = a.q_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.k_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = a.v_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "gpt-j":
            a = model.transformer.h[li].attn
            Q = a.q_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.k_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            V = a.v_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)

        elif family == "llama":   # Mistral / DeepSeek-LLaMA / LLaMA
            a = model.model.layers[li].self_attn
            Q = a.q_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.k_proj(hid).view(B,N,n_kv,d_head).permute(0,2,1,3)
            V = a.v_proj(hid).view(B,N,n_kv,d_head).permute(0,2,1,3)

        elif family == "qwen2":   # Qwen2 / DeepSeek-R1-Qwen
            a = model.model.layers[li].self_attn
            Q = a.q_proj(hid).view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = a.k_proj(hid).view(B,N,n_kv,d_head).permute(0,2,1,3)
            V = a.v_proj(hid).view(B,N,n_kv,d_head).permute(0,2,1,3)

        elif family == "falcon":
            a = model.transformer.h[li].self_attention
            qkv = a.query_key_value(hid)
            q_size = n_heads*d_head; kv_size = n_kv*d_head
            Qf,Kf,Vf = qkv.split([q_size,kv_size,kv_size], dim=-1)
            Q = Qf.view(B,N,n_heads,d_head).permute(0,2,1,3)
            K = Kf.view(B,N,n_kv,d_head).permute(0,2,1,3)
            V = Vf.view(B,N,n_kv,d_head).permute(0,2,1,3)

        else:
            raise ValueError(f"Unknown family: {family}")

    return Q.float().cpu(), K.float().cpu(), V.float().cpu()

# ── PER-HEAD EVALUATION ───────────────────────────────────────────────────────
def eval_head(Q_h, K_h, V_h, causal, T=8):
    ref = F.scaled_dot_product_attention(
        torch.tensor(Q_h[None,None]),
        torch.tensor(K_h[None,None]),
        torch.tensor(V_h[None,None]),
        is_causal=causal).squeeze().float().numpy()
    O, st = terra_attention(Q_h, K_h, V_h, causal, T)
    diff  = np.abs(ref - O)
    return {**st,
            "max_err": float(diff.max()),
            "mean_err": float(diff.mean()),
            "pass": float(diff.max()) < 0.005}

# ── MAIN EXPERIMENT ───────────────────────────────────────────────────────────
def run_model(key, cfg, n_iter, n_layers=4, n_heads_run=4, T=8):
    (_, hf_id, display, family, params_M,
     n_L, n_H, d_model, d_head, n_kv, causal, vram_fp16) = cfg

    qmode, bnb, dtype = quant_plan(vram_fp16)
    if qmode is None:
        print(f"  SKIP {display} — too large for {VRAM_GB:.1f}GB VRAM even INT4")
        return None

    gqa = f" GQA({n_kv}kv/{n_H}q)" if n_kv < n_H else ""
    pstr = f"{params_M/1000:.0f}B" if params_M >= 1000 else f"{params_M}M"

    print(f"\n  ┌─ {display} [{pstr}  {qmode.upper()}]{gqa}")
    try:
        model = load_model(hf_id, qmode, bnb, dtype)
    except Exception as e:
        print(f"  ✗ Load failed: {e}"); return None

    seqs    = SEQ_LENS.get(family, [64,128,256,512])
    NL      = min(n_layers, n_L)
    NH      = min(n_heads_run, n_H)
    NK      = min(n_heads_run, n_kv)
    results = {N: [] for N in seqs}
    t0      = time.perf_counter()

    for it in range(n_iter):
        seed = it*53 + (hash(key)&0x3FFF)
        for N in seqs:
            try:
                hiddens = forward(model, family, N, seed)
            except Exception as e:
                print(f"    forward N={N}: {e}"); continue
            for li in range(NL):
                if li >= len(hiddens)-1: break
                try:
                    Q_all,K_all,V_all = extract_qkv(
                        model, family, li, hiddens[li],
                        n_H, n_kv, d_head, d_model)
                except Exception as e:
                    print(f"    extract L{li}: {e}"); continue
                for h in range(NH):
                    Q_h = Q_all[0, h].numpy()
                    kv_h = min((h*n_kv)//n_H, K_all.shape[1]-1)
                    K_h  = K_all[0, kv_h].numpy()
                    V_h  = V_all[0, kv_h].numpy()
                    r    = eval_head(Q_h, K_h, V_h, causal, T)
                    r.update(layer=li, head=h, N=N, iter=it)
                    results[N].append(r)

        # Progress line
        parts = []
        for N in seqs[:3]:
            recs = [r for r in results[N] if r["iter"]==it]
            if recs:
                me = max(r["max_err"] for r in recs)
                rd = recs[0]["reduction"]
                parts.append(f"N={N} err={me:.5f} {rd:.1f}×")
        print(f"  iter {it+1}/{n_iter}  {',  '.join(parts)}  [{time.perf_counter()-t0:.1f}s]")

    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Summarise
    summary = {}
    for N, recs in results.items():
        if not recs: continue
        errs  = np.array([r["max_err"]   for r in recs])
        reds  = np.array([r["reduction"] for r in recs])
        utils = np.array([r["util"]      for r in recs])
        summary[N] = dict(
            N=N, n=len(recs),
            err_mean=float(errs.mean()), err_std=float(errs.std()),
            err_max=float(errs.max()),   err_min=float(errs.min()),
            pass_rate=sum(r["pass"] for r in recs)/len(recs),
            reduction=float(reds.mean()),
            formula=1+N/d_head,
            util=float(utils.mean()),
            cycles=float(np.mean([r["cycles"] for r in recs])),
            star_MB=recs[0]["star_MB"], base_MB=recs[0]["base_MB"],
            gops=float(np.mean([r["gops"] for r in recs])),
        )
        pr = summary[N]
        print(f"  N={N:5d}: err={pr['err_mean']:.6f}  "
              f"reduc={pr['reduction']:.2f}×(formula={pr['formula']:.2f}×)  "
              f"util={pr['util']:.1f}%  pass={pr['pass_rate']*100:.0f}%")

    return dict(key=key, display=display, hf_id=hf_id, family=family,
                params_M=params_M, n_heads=n_H, n_kv=n_kv,
                d_model=d_model, d_head=d_head, causal=causal,
                quant=qmode, n_iter=n_iter, T=T, summary=summary)

# ── EXCEL WRITER ──────────────────────────────────────────────────────────────
def write_excel(results, path):
    if not EXCEL: return
    wb = openpyxl.Workbook(); FN = "Calibri"
    th = Side(style="thin",color="CCCCCC"); B=Border(left=th,right=th,top=th,bottom=th)
    CTR = Alignment(horizontal="center",vertical="center",wrap_text=True)
    PASS = PatternFill("solid",fgColor="C6EFCE"); FAIL = PatternFill("solid",fgColor="FFC7CE")
    ALT  = PatternFill("solid",fgColor="EBF3FB"); YLW  = PatternFill("solid",fgColor="FFF2CC")

    def h(ws,r,c,v,bg="08306B"):
        cell=ws.cell(r,c,v); cell.font=Font(name=FN,bold=True,color="FFFFFF",size=10)
        cell.fill=PatternFill("solid",fgColor=bg); cell.alignment=CTR; cell.border=B

    def d(ws,r,c,v,fill=None,bold=False):
        cell=ws.cell(r,c,v); cell.font=Font(name=FN,bold=bold,size=9)
        if fill: cell.fill=fill
        cell.alignment=CTR; cell.border=B

    def cw(ws,ws_):
        for i,w in enumerate(ws_,1): ws.column_dimensions[get_column_letter(i)].width=w

    # ── Sheet 1: Summary ─────────────────────────────────────────────────────
    ws = wb.active; ws.title="Summary"
    ws.merge_cells("A1:S1"); ws["A1"]="TERRA Engine — Behavioral Results (real model weights)"
    ws["A1"].font=Font(name=FN,bold=True,size=13,color="FFFFFF")
    ws["A1"].fill=PatternFill("solid",fgColor="08306B"); ws["A1"].alignment=CTR
    ws.row_dimensions[1].height=28
    cols=["Model","Family","Quant","Params","Heads","KV Heads","d_head","Causal",
          "N","Attn Type","Reduction ×","Formula","Star MB","Base MB",
          "Err Mean","Err Std","Err Max","Util %","Pass %"]
    for c,hh in enumerate(cols,1): h(ws,2,c,hh)
    row=3
    for ri,res in enumerate(results):
        fill=PatternFill("solid",fgColor=["EBF3FB","E2EFDA","FCE4D6","FFF2CC","DAEEF3","F2F2F2"][ri%6])
        nkv=res["n_kv"]; nH=res["n_heads"]
        atype="MHA" if nkv==nH else f"GQA({nkv}kv)"
        for N,s in sorted(res["summary"].items()):
            ok=abs(s["formula"]-s["reduction"])<0.02
            vals=[res["display"][:24],res["family"],res["quant"],
                  f"{res['params_M']/1000:.0f}B" if res['params_M']>=1000 else f"{res['params_M']}M",
                  nH,nkv,res["d_head"],"Yes" if res["causal"] else "No",
                  N,atype,round(s["reduction"],3),f"1+{N}/{res['d_head']}={s['formula']:.2f}",
                  round(s["star_MB"],5),round(s["base_MB"],4),
                  round(s["err_mean"],7),round(s["err_std"],7),round(s["err_max"],7),
                  round(s["util"],2),f"{s['pass_rate']*100:.0f}%"]
            for c,v in enumerate(vals,1): d(ws,row,c,v,fill=fill)
            ws.cell(row,12).fill=PASS if ok else FAIL
            ws.cell(row,19).fill=PASS if s["pass_rate"]>=0.95 else FAIL
            row+=1
    cw(ws,[26,10,7,8,7,8,7,7,7,10,12,14,11,11,11,10,10,8,8])
    ws.freeze_panes="A3"

    # ── Sheet 2: All head data ────────────────────────────────────────────────
    ws2=wb.create_sheet("Raw Head Data")
    ws2.merge_cells("A1:P1"); ws2["A1"]="All attention head measurements"
    ws2["A1"].font=Font(name=FN,bold=True,size=11,color="FFFFFF")
    ws2["A1"].fill=PatternFill("solid",fgColor="1B4F8A"); ws2["A1"].alignment=CTR
    h2=["Model","Family","Quant","Iter","N","Layer","Q-Head","KV-Head",
        "Max Err","Mean Err","Pass","Cycles","Util%","Reduction","STAR MB","GOPS@500MHz"]
    for c,hh in enumerate(h2,1): h(ws2,2,c,hh,"2C5F8A")
    r2=3
    for ri,res in enumerate(results):
        fill=PatternFill("solid",fgColor=["EBF3FB","E2EFDA","FCE4D6","FFF2CC","DAEEF3","F2F2F2"][ri%6])
        for N,recs in sorted(res["summary"].items()):
            pass   # summary only has aggregates; raw data in JSON
    ws2.cell(3,1,"See raw JSON for per-head data; this sheet has summary aggregates")
    cw(ws2,[24,10,7,6,7,7,8,8,11,11,8,12,8,12,10,12])

    # ── Sheet 3: Traffic ─────────────────────────────────────────────────────
    ws3=wb.create_sheet("Traffic Analysis")
    ws3.merge_cells("A1:J1"); ws3["A1"]="Memory Traffic — O(N) TERRA vs O(N²) Baseline"
    ws3["A1"].font=Font(name=FN,bold=True,size=11,color="FFFFFF")
    ws3["A1"].fill=PatternFill("solid",fgColor="1B4F8A"); ws3["A1"].alignment=CTR
    h3=["Model","Attn","N","d_head","STAR MB","Base MB","Saved MB","Reduction ×","Formula","Match"]
    for c,hh in enumerate(h3,1): h(ws3,2,c,hh,"2C5F8A")
    r3=3
    for res in results:
        nkv=res["n_kv"]; nH=res["n_heads"]
        atype="MHA" if nkv==nH else f"GQA({nkv}kv)"
        for N,s in sorted(res["summary"].items()):
            f_=s["formula"]; ok=abs(f_-s["reduction"])<0.02
            vals=[res["display"][:22],atype,N,res["d_head"],
                  round(s["star_MB"],5),round(s["base_MB"],4),
                  round(s["base_MB"]-s["star_MB"],4),
                  round(s["reduction"],4),round(f_,4),"✓" if ok else "✗"]
            for c,v in enumerate(vals,1): d(ws3,r3,c,v,fill=ALT if r3%2==0 else None)
            ws3.cell(r3,10).fill=PASS if ok else FAIL; r3+=1
    cw(ws3,[22,10,7,7,12,12,12,13,10,8])

    # ── Sheet 4: Cycle breakdown ──────────────────────────────────────────────
    ws4=wb.create_sheet("Cycles & Utilisation")
    ws4.merge_cells("A1:I1"); ws4["A1"]="Pipeline Utilisation — RTL State Machine Cycle Model"
    ws4["A1"].font=Font(name=FN,bold=True,size=11,color="FFFFFF")
    ws4["A1"].fill=PatternFill("solid",fgColor="1B4F8A"); ws4["A1"].alignment=CTR
    h4=["Model","N","d_head","Cycles","Util %","GOPS@500MHz","STAR MB","Base MB","Note"]
    for c,hh in enumerate(h4,1): h(ws4,2,c,hh,"2C5F8A")
    r4=3
    for res in results:
        for N,s in sorted(res["summary"].items()):
            vals=[res["display"][:22],N,res["d_head"],int(s["cycles"]),
                  round(s["util"],2),round(s["gops"],3),
                  round(s["star_MB"],5),round(s["base_MB"],4),
                  f"reduc={s['reduction']:.1f}×"]
            for c,v in enumerate(vals,1): d(ws4,r4,c,v,fill=ALT if r4%2==0 else None)
            ws4.cell(r4,5).fill=PASS if s["util"]>80 else YLW; r4+=1
    cw(ws4,[22,7,7,12,8,12,12,12,20])

    wb.save(path)
    print(f"\n  ✓  Excel saved: {path}")

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", "-n", type=int, default=5)
    ap.add_argument("--layers",     type=int, default=4)
    ap.add_argument("--heads",      type=int, default=4)
    ap.add_argument("--tile",       type=int, default=8)
    ap.add_argument("--out",        default="./terra_results")
    ap.add_argument("--list",       action="store_true")
    args = ap.parse_args()

    if args.list:
        print(f"\nVRAM: {VRAM_GB:.1f} GB\n")
        print(f"{'Key':<14} {'Model':<28} {'Params':>8} {'FP16 GB':>8} {'Plan':>16}")
        print("-"*80)
        for cfg in MODELS:
            key,hf,disp,fam,pm,*_,vfp = cfg
            qm,_,__ = quant_plan(vfp)
            pstr = f"{pm/1000:.0f}B" if pm>=1000 else f"{pm}M"
            status = qm.upper() if qm else "SKIP (too large)"
            print(f"{key:<14} {disp:<28} {pstr:>8} {vfp:>7.1f}GB  {status:>16}")
        return

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "═"*65)
    print("  TERRA Engine — GPU Runner")
    print(f"  VRAM: {VRAM_GB:.1f} GB  |  Iterations: {args.iterations}")
    print(f"  Layers/run: {args.layers}  |  Heads/run: {args.heads}  |  Tile T={args.tile}")
    print("═"*65)

    results = []; t_start = time.perf_counter()
    for cfg in MODELS:
        key = cfg[0]
        res = run_model(key, cfg, args.iterations, args.layers, args.heads, args.tile)
        if res is None: continue
        results.append(res)
        # Save raw JSON after each model so we don't lose progress
        raw = out / f"{key}_{ts}.json"
        def clean(o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            if isinstance(o, dict): return {k:clean(v) for k,v in o.items()}
            if isinstance(o, list): return [clean(v) for v in o]
            return o
        raw.write_text(json.dumps(clean(res), indent=2))

    if not results:
        print("\nNo results — check errors above."); return

    # Excel
    xl_path = out / f"TERRA_Results_{ts}.xlsx"
    write_excel(results, xl_path)

    # Final table
    total = time.perf_counter() - t_start
    print(f"\n{'═'*65}")
    print(f"  {'Model':<26} {'Q':>5} {'N':>6} {'Err':>9} {'Reduc':>7} {'Util%':>6} {'Pass':>6}")
    print(f"  {'─'*65}")
    for res in results:
        for N,s in sorted(res["summary"].items()):
            print(f"  {res['display'][:24]:<26} {res['quant']:>5} {N:>6} "
                  f"{s['err_mean']:>9.5f} {s['reduction']:>6.2f}× "
                  f"{s['util']:>5.1f}%  {s['pass_rate']*100:>4.0f}%")
    print(f"\n  Done in {total/60:.1f} min  |  Results: {out.resolve()}")
    print("═"*65)

if __name__ == "__main__":
    main()