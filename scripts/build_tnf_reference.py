#!/usr/bin/env python3
"""
Build the tetranucleotide-frequency (TNF) reference panel for origin classification.

Fetches the same reference organisms from NCBI, slices each genome into fixed windows,
computes the 256-dim TNF vector for each, and saves them to
backend/data/tnf_reference.npz. Unlike the embedding panel, this needs NO model — just
k-mer counting — so it runs fast and without torch.

Run once (needs network):
    cd genomeocean-diver
    .venv/bin/python scripts/build_tnf_reference.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Reuse the organism list + NCBI fetch + window sampler from the embedding builder
# (importing it does not load torch — that only happens if embed() is called).
from scripts.build_reference_embeddings import (  # noqa: E402
    ORGANISMS,
    fetch_sequence,
    sample_windows,
)
from backend.pipeline.composition_origin import PANEL_PATH, tnf  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build TNF reference panel")
    ap.add_argument("--span", type=int, default=300_000)
    ap.add_argument("--window", type=int, default=400, help="fixed window size (bp)")
    ap.add_argument("--per-organism", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(PANEL_PATH))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    vecs, labels, groups = [], [], []
    manifest = {"window_bp": args.window, "per_organism": args.per_organism,
                "span_bp": args.span, "feature": "tetranucleotide_frequency", "organisms": []}

    t0 = time.time()
    for name, acc, group in ORGANISMS:
        print(f"[{name}] fetching {acc} ...")
        seq = fetch_sequence(acc, args.span)
        if seq is None:
            print(f"    SKIP — could not fetch {acc}")
            continue
        windows = sample_windows(seq, args.window, args.window, args.per_organism, rng)
        for w in windows:
            vecs.append(tnf(w))
            labels.append(name)
            groups.append(group)
        manifest["organisms"].append({"name": name, "accession": acc, "group": group,
                                      "windows": len(windows)})
        print(f"    {len(windows)} windows ({args.window} bp) -> TNF "
              f"({time.time() - t0:.0f}s)")
        time.sleep(0.4)

    if not vecs:
        print("ERROR: nothing built (network down?).")
        sys.exit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, tnf=np.stack(vecs).astype(np.float32),
                        labels=np.array(labels, dtype=object),
                        groups=np.array(groups, dtype=object))
    with open(out.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved {len(vecs)} TNF vectors from {len(manifest['organisms'])} organisms -> {out}")


if __name__ == "__main__":
    main()
