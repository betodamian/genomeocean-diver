#!/usr/bin/env python3
"""
Benchmark GenomeOcean models (100M / 500M / 4B) on the origin-classification task.

For each model: parameter count, load time, embedding speed (tokens/sec on CPU), and
held-out organism-classification accuracy from its embeddings (best layer, top-1/top-3).
The tetranucleotide-frequency (TNF) baseline is included as the no-model reference.

Reuses train (first-50kb) and test (held-out 600k+) windows already fetched to
/tmp/inregion and /tmp/acctest. Run:
    .venv/bin/python scripts/benchmark_models.py
"""

from __future__ import annotations

import gc
import glob
import itertools
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

MODELS = [
    ("GO-100M", "DOEJGI/GenomeOcean-100M", "float32"),
    ("GO-500M", "pGenomeOcean/GenomeOcean-500M", "float32"),
    ("GO-4B",   "DOEJGI/GenomeOcean-4B", "bfloat16"),
]
W = 400
TRAIN_PER = 12
TEST_PER = 6
KMERS = {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=4))}


def load_windows(dirp, per, seed):
    rng = random.Random(seed)
    S, L = [], []
    for f in sorted(glob.glob(f"{dirp}/*.txt")):
        name = os.path.basename(f)[:-4]
        s = "".join(c for c in open(f).read().upper() if c in "ACGT")
        if len(s) < W + 10:
            continue
        for _ in range(per):
            st = rng.randrange(0, len(s) - W)
            S.append(s[st:st + W]); L.append(name)
    return S, np.array(L)


def tnf(seq):
    v = np.zeros(256)
    for i in range(len(seq) - 3):
        j = KMERS.get(seq[i:i + 4])
        if j is not None:
            v[j] += 1
    return v / (v.sum() + 1e-9)


def probe_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=0.2).fit(sc.transform(Xtr), ytr)
    P = clf.predict_proba(sc.transform(Xte)); cl = clf.classes_; od = np.argsort(-P, 1)
    t1 = np.mean([yte[i] == cl[od[i, 0]] for i in range(len(yte))])
    t3 = np.mean([yte[i] in cl[od[i, :3]] for i in range(len(yte))])
    return float(t1), float(t3)


def embed_all_layers(tok, model, seq):
    import torch
    cls = tok.cls_token_id if tok.cls_token_id is not None else 1
    ids = [cls] + tok(seq, add_special_tokens=False).input_ids
    ids = ids[:W]
    inp = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        hs = model.model(input_ids=inp, use_cache=False, output_hidden_states=True).hidden_states
    out = []
    for h in hs:
        v = h[0, 1:].mean(0) if h.shape[1] > 1 else h[0].mean(0)
        v = v / (v.norm() + 1e-9)
        out.append(v.float().numpy())
    return out, len(ids)


def bench_model(name, repo, dtype, train_s, ytr, test_s, yte):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n=== {name} ({repo}, {dtype}) ===", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, trust_remote_code=True, torch_dtype=getattr(torch, dtype),
        attn_implementation="eager", low_cpu_mem_usage=True)
    model.eval()
    load_time = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  loaded in {load_time:.0f}s | params {n_params/1e6:.0f}M", flush=True)

    tr_emb = [embed_all_layers(tok, model, s)[0] for s in train_s]
    t0 = time.time(); tok_total = 0; te_emb = []
    for s in test_s:
        e, ntok = embed_all_layers(tok, model, s); te_emb.append(e); tok_total += ntok
    embed_time = time.time() - t0
    toks_per_sec = tok_total / embed_time
    sec_per_window = embed_time / len(test_s)
    n_layers = len(tr_emb[0])

    best = (-1, 0.0, 0.0)
    for L in range(n_layers):
        Xtr = np.array([e[L] for e in tr_emb]); Xte = np.array([e[L] for e in te_emb])
        t1, t3 = probe_acc(Xtr, ytr, Xte, yte)
        if (t3, t1) > (best[2], best[1]):
            best = (L, t1, t3)
    print(f"  best layer {best[0]}/{n_layers-1}: top1={best[1]:.2f} top3={best[2]:.2f} "
          f"| {toks_per_sec:.0f} tok/s, {sec_per_window:.2f}s/window", flush=True)

    del model; gc.collect()
    return {"name": name, "params_M": n_params / 1e6, "load_s": load_time,
            "tok_per_s": toks_per_sec, "s_per_window": sec_per_window,
            "best_layer": best[0], "top1": best[1], "top3": best[2]}


def main():
    train_s, ytr = load_windows("/tmp/inregion", TRAIN_PER, 7)
    test_s, yte = load_windows("/tmp/acctest", TEST_PER, 1)
    print(f"train {len(ytr)} / test {len(yte)} windows, {len(set(ytr))} organisms, {W}bp")

    # TNF baseline (no model)
    t1, t3 = probe_acc(np.array([tnf(s) for s in train_s]), ytr,
                       np.array([tnf(s) for s in test_s]), yte)
    print(f"\nTNF baseline (no model): top1={t1:.2f} top3={t3:.2f}")

    rows = [{"name": "Tetranucleotide (baseline)", "params_M": 0, "load_s": 0,
             "tok_per_s": float("inf"), "s_per_window": 0, "best_layer": "-",
             "top1": t1, "top3": t3}]
    for name, repo, dtype in MODELS:
        try:
            rows.append(bench_model(name, repo, dtype, train_s, ytr, test_s, yte))
        except Exception as e:
            print(f"  {name} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            rows.append({"name": name + " (failed)", "params_M": 0, "load_s": 0,
                         "tok_per_s": 0, "s_per_window": 0, "best_layer": "-",
                         "top1": 0, "top3": 0})

    print("\n" + "=" * 84)
    print(f"{'Model':<28}{'Params':>8}{'Load(s)':>9}{'tok/s':>8}{'s/win':>8}{'layer':>7}{'top1':>7}{'top3':>7}")
    print("-" * 84)
    for r in rows:
        p = f"{r['params_M']:.0f}M" if r['params_M'] else "-"
        tps = "inf" if r['tok_per_s'] == float("inf") else f"{r['tok_per_s']:.0f}"
        print(f"{r['name']:<28}{p:>8}{r['load_s']:>9.0f}{tps:>8}{r['s_per_window']:>8.2f}"
              f"{str(r['best_layer']):>7}{r['top1']:>7.2f}{r['top3']:>7.2f}")
    print("=" * 84)


if __name__ == "__main__":
    main()
