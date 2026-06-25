"""
runtime/run_inference.py — HuggingFace Inference with STAR Engine
IIT Jammu 2026
"""
import sys, os, json, time, math, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bridge'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from runtime.hf_intercept import BehavioralSTAR, to_q88, from_q88, _bridge_mod, _rtl_available

RESULTS_DIR = Path(__file__).parent.parent / 'results_v2' / 'inference'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'bert-base':   dict(name='bert-base-uncased',  family='BERT',  nl=12, nh=12, d=768,  dh=64,  df=3072, ms=512,  causal=False, v=30522),
    'bert-large':  dict(name='bert-large-uncased', family='BERT',  nl=24, nh=16, d=1024, dh=64,  df=4096, ms=512,  causal=False, v=30522),
    'gpt2-small':  dict(name='gpt2-small',         family='GPT-2', nl=12, nh=12, d=768,  dh=64,  df=3072, ms=1024, causal=True,  v=50257),
    'gpt2-medium': dict(name='gpt2-medium',        family='GPT-2', nl=24, nh=16, d=1024, dh=64,  df=4096, ms=1024, causal=True,  v=50257),
}

def build(key):
    c = MODELS[key]
    if c['family'] == 'BERT':
        from transformers import BertConfig, BertModel
        m = BertModel(BertConfig(vocab_size=c['v'], hidden_size=c['d'],
                                  num_hidden_layers=c['nl'], num_attention_heads=c['nh'],
                                  intermediate_size=c['df'], max_position_embeddings=c['ms']))
    else:
        from transformers import GPT2Config, GPT2Model
        m = GPT2Model(GPT2Config(vocab_size=c['v'], n_positions=c['ms'],
                                  n_embd=c['d'], n_layer=c['nl'], n_head=c['nh'], n_inner=c['df']))
    m.eval(); return m, c

def star_head(Qn, Kn, Vn, causal, mode, tile=8):
    N, d  = Qn.shape
    shift = max(1, round(math.log2(d)/2))
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(
            torch.tensor(Qn[None,None]), torch.tensor(Kn[None,None]),
            torch.tensor(Vn[None,None]), is_causal=causal).squeeze().numpy()
    t0 = time.perf_counter(); used = mode
    if mode in ('rtl','both') and _rtl_available:
        try:
            br = _bridge_mod.STARBridge(max(128,((N+7)//8)*8), max(64,d), tile)
            br.write_qkv(to_q88(torch.tensor(Qn)), to_q88(torch.tensor(Kn)), to_q88(torch.tensor(Vn)))
            cyc = br.run(N, d, causal=causal, scale_shift=shift)
            out = from_q88(br.read_output(N, d)).numpy()
            st  = br.get_stats(); rdB=st['rd_bytes']; wrB=st['wr_bytes']; used='rtl'
        except Exception as e:
            beh = BehavioralSTAR(tile); O,bst = beh.run(Qn,Kn,Vn,causal)
            out=from_q88(O).numpy(); cyc=bst['cycles']; rdB=bst['rd_bytes']; wrB=bst['wr_bytes']; used='behavioral'
    else:
        beh = BehavioralSTAR(tile); O,bst = beh.run(Qn,Kn,Vn,causal)
        out=from_q88(O).numpy(); cyc=bst['cycles']; rdB=bst['rd_bytes']; wrB=bst['wr_bytes']
    wall=(time.perf_counter()-t0)*1000; totB=rdB+wrB; baseB=(4*N*d+4*N*N)*2
    return dict(output=out,ref=ref,cycles=cyc,rd_bytes=rdB,wr_bytes=wrB,total_bytes=totB,
                baseline_bytes=baseB,reduction=baseB/max(totB,1),
                max_err=float(np.abs(ref-out).max()),mean_err=float(np.abs(ref-out).mean()),
                wall_ms=wall,mode_used=used)

def run_model(model, c, tokens, mode, max_N=48, max_heads=4):
    N=min(len(tokens),max_N); H=c['nh']; d=c['dh']; causal=c['causal']
    ids = torch.tensor([tokens[:N]])
    with torch.no_grad():
        try:    out = model(ids, output_hidden_states=True)
        except: out = model(ids, attention_mask=torch.ones(1,N,dtype=torch.long), output_hidden_states=True)
    hids = out.hidden_states
    layers = [l.attention.self for l in model.encoder.layer] if c['family']=='BERT' else [l.attn for l in model.h]
    all_stats = []
    for li,(layer,hid) in enumerate(zip(layers,hids[:-1])):
        with torch.no_grad():
            B,Ns,D = hid.shape
            if c['family']=='BERT':
                Q=layer.query(hid).view(B,Ns,H,d).permute(0,2,1,3)
                K=layer.key(hid).view(B,Ns,H,d).permute(0,2,1,3)
                V=layer.value(hid).view(B,Ns,H,d).permute(0,2,1,3)
            else:
                qkv=layer.c_attn(hid); Q,K,V=qkv.split(D,dim=-1)
                Q=Q.view(B,Ns,H,d).permute(0,2,1,3); K=K.view(B,Ns,H,d).permute(0,2,1,3); V=V.view(B,Ns,H,d).permute(0,2,1,3)
        ls=[]
        for h in range(min(H,max_heads)):
            r=star_head(Q[0,h].numpy(),K[0,h].numpy(),V[0,h].numpy(),causal,mode)
            r.update(layer=li,head=h,N=N,d_head=d,causal=causal); ls.append(r)
        all_stats.append(ls)
        flat=[s for x in all_stats for s in x]
        print(f"    L{li+1:2d}/{c['nl']}  err={np.mean([s['max_err'] for s in flat]):.5f}  mode={flat[-1]['mode_used']}", end='\r')
    print()
    flat=[s for x in all_stats for s in x]; scale=H/min(H,max_heads)
    starT=sum(s['total_bytes'] for s in flat)*scale; baseT=sum(s['baseline_bytes'] for s in flat)*scale
    return dict(model_name=c['name'],N=N,n_layers=c['nl'],n_heads=H,d_head=d,mode=mode,
                star_MB=starT/1e6,base_MB=baseT/1e6,reduction=baseT/max(starT,1),
                cycles=int(sum(s['cycles'] for s in flat)*scale),
                max_err=float(max(s['max_err'] for s in flat)),
                mean_err=float(np.mean([s['max_err'] for s in flat])),
                pass_accuracy=max(s['max_err'] for s in flat)<0.05,
                per_layer=[[dict(layer=s['layer'],head=s['head'],N=s['N'],cycles=s['cycles'],
                                  star_B=s['total_bytes'],base_B=s['baseline_bytes'],
                                  reduction=s['reduction'],max_err=s['max_err'],
                                  wall_ms=s['wall_ms'],mode=s['mode_used']) for s in ls] for ls in all_stats])

def main(mode='behavioral', max_N=48, max_heads=4):
    prompts = [
        "The STAR Engine hardware accelerator reduces off-chip memory traffic in transformer attention.",
        "Transformer models with long context require efficient memory management for inference.",
    ]
    def tok(text,n): return [ord(c)%28000+1000 for c in text[:n]]
    all_res = {}
    for key in MODELS:
        c = MODELS[key]
        print(f"\n{'='*62}\n  {c['name'].upper()}  [{c['family']}]")
        print(f"  {c['nl']}L × {c['nh']}H × d={c['d']} | causal={c['causal']} | mode={mode}")
        model, _ = build(key); results = []
        for pi,prompt in enumerate(prompts):
            tokens = tok(prompt, max_N)
            print(f"\n  Prompt {pi+1}: {prompt[:55]}... ({len(tokens)} tokens)")
            r = run_model(model, c, tokens, mode, max_N, max_heads); results.append(r)
            print(f"  STAR: {r['star_MB']:.4f}MB  Base: {r['base_MB']:.4f}MB  "
                  f"Reduc: {r['reduction']:.2f}×  MaxErr: {r['max_err']:.5f}  "
                  f"{'✓ PASS' if r['pass_accuracy'] else '✗ FAIL'}")
        all_res[key] = dict(config=c, avg_red=float(np.mean([r['reduction'] for r in results])),
                             avg_err=float(np.mean([r['max_err'] for r in results])), results=results)
        del model

    print(f"\n{'='*62}\n  SUMMARY — mode={mode} | N≤{max_N} | max_heads/layer={max_heads}")
    print(f"  {'Model':<22} {'L':>3} {'H':>3} {'d':>5} {'Reduc':>8} {'MaxErr':>9} {'OK':>3}")
    print(f"  {'-'*57}")
    for key,res in all_res.items():
        c=res['config']
        print(f"  {c['name']:<22} {c['nl']:>3} {c['nh']:>3} {c['d']:>5} {res['avg_red']:>7.2f}× {res['avg_err']:>9.5f} {'✓' if res['avg_err']<0.05 else '✗':>3}")

    out = RESULTS_DIR / f'hf_inference_{mode}.json'
    with open(out,'w') as f:
        json.dump({k:{kk:vv for kk,vv in v.items() if kk!='results'} for k,v in all_res.items()}, f, indent=2, default=str)
    print(f"\n  ✓ Saved {out}")
    return all_res

if __name__=='__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode',choices=['rtl','behavioral','both'],default='behavioral')
    p.add_argument('--max_N',type=int,default=48); p.add_argument('--max_heads',type=int,default=4)
    a = p.parse_args(); main(a.mode, a.max_N, a.max_heads)
