#!/usr/bin/env python3
"""
Build the reference-genome embedding panel for embedding-based origin analysis.

Sources the SAME organisms genomeocean-moe-main uses (NCBI RefSeq), fetches a chunk
of each genome directly from NCBI (public — no cluster access needed), slices it into
short windows, embeds each window with GenomeOcean-100M, and saves the panel to
backend/data/reference_embeddings.npz.

Run once (needs torch + transformers + network):
    cd genomeocean-diver
    .venv/bin/python scripts/build_reference_embeddings.py

Re-run with --per-organism / --window to change resolution.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Make the backend package importable when run from anywhere.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from backend.pipeline.embeddings import PANEL_PATH, embed  # noqa: E402

# Organism panel: display name, RefSeq chromosome accession, taxonomic group.
# Names match backend/pipeline/relatedness.py so the GC and embedding signals align.
ORGANISMS = [
    ("Escherichia coli K-12",            "NC_000913.3", "Gammaproteobacteria"),
    ("Bacillus subtilis 168",            "NC_000964.3", "Firmicutes"),
    ("Mycobacterium tuberculosis H37Rv", "NC_000962.3", "Actinobacteria"),
    ("Staphylococcus aureus NCTC8325",   "NC_007795.1", "Firmicutes (low GC)"),
    ("Pseudomonas aeruginosa PAO1",      "NC_002516.2", "Gammaproteobacteria"),
    ("Streptomyces coelicolor A3(2)",    "NC_003888.3", "Actinobacteria (high GC)"),
    ("Helicobacter pylori 26695",        "NC_000915.1", "Epsilonproteobacteria"),
    ("Synechocystis sp. PCC 6803",       "NC_000911.1", "Cyanobacteria"),
    ("Methanocaldococcus jannaschii",    "NC_000909.1", "Archaea (Euryarchaeota)"),
]

EFETCH = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
          "?db=nuccore&id={acc}&rettype=fasta&retmode=text&seq_start=1&seq_stop={span}"
          "&tool=genomeocean-diver")


def fetch_sequence(accession: str, span: int, retries: int = 2) -> str | None:
    # Use curl (system trust store) rather than urllib — works behind SSL-inspecting
    # proxies where Python's default cert bundle fails, and is built in on macOS/Linux.
    url = EFETCH.format(acc=accession, span=span)
    for attempt in range(retries + 1):
        try:
            res = subprocess.run(
                ["curl", "-s", "--max-time", "60", url],
                capture_output=True, text=True, timeout=90,
            )
            lines = res.stdout.splitlines()
            seq = "".join(l.strip() for l in lines if not l.startswith(">"))
            seq = "".join(c for c in seq.upper() if c in "ACGT")
            if len(seq) > 1000:
                return seq
            print(f"    fetch attempt {attempt + 1}: short/empty response")
        except Exception as exc:
            print(f"    fetch attempt {attempt + 1} failed: {exc}")
        time.sleep(1.5)
    return None


def sample_windows(seq: str, wmin: int, wmax: int, n: int, rng: random.Random) -> list[str]:
    """Sample n windows of VARIABLE length in [wmin, wmax].

    Variable length makes the downstream probe robust to the (short, varying) length
    of real user inputs rather than overfitting to one window size.
    """
    out = []
    if len(seq) <= wmin:
        return [seq]
    for _ in range(n):
        w = rng.randint(wmin, min(wmax, len(seq) - 1))
        start = rng.randrange(0, len(seq) - w)
        out.append(seq[start:start + w])
    return out


def main():
    ap = argparse.ArgumentParser(description="Build GenomeOcean reference embedding panel")
    # FIXED window size (must equal embeddings.CHUNK_BP). Variable-length windows break
    # the probe: mean-pooled embedding magnitude is length-dependent, so mixed lengths
    # scramble the signal. Keep panel windows and query chunks the same fixed size.
    ap.add_argument("--span", type=int, default=300_000, help="bp to fetch per genome")
    ap.add_argument("--window-min", type=int, default=400, help="window size (bp), fixed")
    ap.add_argument("--window-max", type=int, default=400, help="window size (bp), fixed")
    ap.add_argument("--per-organism", type=int, default=50, help="windows per organism")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(PANEL_PATH))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    vectors, labels, groups = [], [], []
    manifest = {"window_min_bp": args.window_min, "window_max_bp": args.window_max,
                "per_organism": args.per_organism, "span_bp": args.span, "organisms": []}

    t0 = time.time()
    for name, acc, group in ORGANISMS:
        print(f"[{name}] fetching {acc} ...")
        seq = fetch_sequence(acc, args.span)
        if seq is None:
            print(f"    SKIP — could not fetch {acc}")
            continue
        windows = sample_windows(seq, args.window_min, args.window_max, args.per_organism, rng)
        print(f"    embedding {len(windows)} windows ({args.window_min}-{args.window_max} bp) ...")
        n_ok = 0
        for w in windows:
            try:
                vectors.append(embed(w))
                labels.append(name)
                groups.append(group)
                n_ok += 1
            except Exception as exc:
                print(f"    embed failed: {exc}")
        manifest["organisms"].append(
            {"name": name, "accession": acc, "group": group, "windows": n_ok})
        print(f"    done: {n_ok} embeddings ({time.time() - t0:.0f}s elapsed)")
        time.sleep(0.4)  # be polite to NCBI

    if not vectors:
        print("ERROR: no embeddings built (network down?). Nothing saved.")
        sys.exit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        vectors=np.stack(vectors).astype(np.float32),
        labels=np.array(labels, dtype=object),
        groups=np.array(groups, dtype=object),
    )
    with open(out.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved {len(vectors)} embeddings from {len(manifest['organisms'])} organisms")
    print(f"  -> {out}")
    print(f"  total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
