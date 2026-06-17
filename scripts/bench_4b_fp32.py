#!/usr/bin/env python3
"""Re-run ONLY GO-4B in float32 (bf16 produced NaN on CPU). Same protocol as
benchmark_models.py. Prints the 4B row."""
import glob, os, random, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

W = 400
def load_windows(dirp, per, seed):
    rng = random.Random(seed); S=[]; L=[]
    for f in sorted(glob.glob(f"{dirp}/*.txt")):
        nm=os.path.basename(f)[:-4]; s="".join(c for c in open(f).read().upper() if c in "ACGT")
        if len(s) < W+10: continue
        for _ in range(per):
            st=rng.randrange(0,len(s)-W); S.append(s[st:st+W]); L.append(nm)
    return S, np.array(L)

train_s, ytr = load_windows("/tmp/inregion", 8, 7)
test_s, yte = load_windows("/tmp/acctest", 5, 1)
print(f"4B fp32: train {len(ytr)} / test {len(yte)} windows", flush=True)

t0=time.time()
tok = AutoTokenizer.from_pretrained("DOEJGI/GenomeOcean-4B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("DOEJGI/GenomeOcean-4B", trust_remote_code=True,
            torch_dtype=torch.float32, attn_implementation="eager", low_cpu_mem_usage=True)
model.eval()
load_s=time.time()-t0; nparams=sum(p.numel() for p in model.parameters())
print(f"loaded {load_s:.0f}s | params {nparams/1e6:.0f}M", flush=True)

def emb_layers(seq):
    cls=tok.cls_token_id or 1; ids=[cls]+tok(seq,add_special_tokens=False).input_ids; ids=ids[:W]
    with torch.no_grad():
        hs=model.model(input_ids=torch.tensor([ids]),use_cache=False,output_hidden_states=True).hidden_states
    out=[]
    for h in hs:
        v=h[0,1:].mean(0) if h.shape[1]>1 else h[0].mean(0); v=v/(v.norm()+1e-9); out.append(v.float().numpy())
    return out, len(ids)

tr=[emb_layers(s)[0] for s in train_s]
t0=time.time(); toks=0; te=[]
for s in test_s:
    e,n=emb_layers(s); te.append(e); toks+=n
emb_s=time.time()-t0
nl=len(tr[0]); best=(-1,0,0)
for Lyr in range(nl):
    Xtr=np.nan_to_num(np.array([e[Lyr] for e in tr])); Xte=np.nan_to_num(np.array([e[Lyr] for e in te]))
    sc=StandardScaler().fit(Xtr); clf=LogisticRegression(max_iter=3000,C=0.2).fit(sc.transform(Xtr),ytr)
    P=clf.predict_proba(sc.transform(Xte)); cl=clf.classes_; od=np.argsort(-P,1)
    t1=np.mean([yte[i]==cl[od[i,0]] for i in range(len(yte))]); t3=np.mean([yte[i] in cl[od[i,:3]] for i in range(len(yte))])
    if (t3,t1)>(best[2],best[1]): best=(Lyr,t1,t3)
print(f"\nGO-4B fp32: params {nparams/1e6:.0f}M | load {load_s:.0f}s | "
      f"{toks/emb_s:.0f} tok/s | {emb_s/len(test_s):.2f}s/window | "
      f"best layer {best[0]}/{nl-1} top1={best[1]:.2f} top3={best[2]:.2f}", flush=True)
