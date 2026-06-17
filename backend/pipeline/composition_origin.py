"""
Compositional origin classification via tetranucleotide frequency (TNF).

Background: we first tried to classify origin from GenomeOcean-100M embeddings, but
mean-pooled GO-100M embeddings turned out to be too length-sensitive and unreliable in
deployment (~chance on held-out data, validated). Tetranucleotide frequency — the
standard signal for taxonomic classification / binning of short DNA — works robustly
(held-out top-3 ~0.94-0.99 across 200-700 bp) and is length-invariant, deterministic,
and needs no model.

Pipeline: count the 256 possible 4-mers in the sequence -> normalize to frequencies ->
a logistic-regression probe (trained on reference-genome windows) -> probability ranking
over the reference organisms. The probe is trained at panel-load from
backend/data/tnf_reference.npz (built by scripts/build_tnf_reference.py).

This does NOT use the GenomeOcean model. (The model is still used for the DNA "dive
forward" completion.)
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

PANEL_PATH = Path(__file__).resolve().parent.parent / "data" / "tnf_reference.npz"
CHUNK_BP = 400          # window size for chunking long queries (TNF is length-robust,
                        # but chunking keeps very long inputs consistent)

_KMERS = {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=4))}
_panel_cache: dict | None = None


def tnf(seq: str) -> np.ndarray:
    """256-dim tetranucleotide (4-mer) frequency vector."""
    seq = seq.upper()
    v = np.zeros(256, dtype=np.float64)
    for i in range(len(seq) - 3):
        j = _KMERS.get(seq[i:i + 4])
        if j is not None:
            v[j] += 1
    return v / (v.sum() + 1e-9)


def panel_available() -> bool:
    return PANEL_PATH.exists()


def _load_panel() -> dict | None:
    global _panel_cache
    if not panel_available():
        return None
    mtime = PANEL_PATH.stat().st_mtime
    if _panel_cache is not None and _panel_cache.get("_mtime") == mtime:
        return _panel_cache

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    data = np.load(PANEL_PATH, allow_pickle=True)
    X = data["tnf"].astype(np.float64)
    labels = data["labels"].astype(str)
    groups = data["groups"].astype(str)

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=5000, C=0.2).fit(scaler.transform(X), labels)

    _panel_cache = {
        "scaler": scaler,
        "clf": clf,
        "group_of": {l: g for l, g in zip(labels, groups)},
        "n_organisms": int(len(set(labels))),
        "_mtime": mtime,
    }
    return _panel_cache


def _chunks(seq: str, size: int = CHUNK_BP, min_last: int = 150) -> list[str]:
    if len(seq) <= size:
        return [seq]
    out = [seq[i:i + size] for i in range(0, len(seq), size)]
    out = [c for c in out if len(c) >= min_last]
    return out or [seq[:size]]


def origin(seq: str) -> dict | None:
    """Rank reference organisms by tetranucleotide-composition similarity to the input."""
    panel = _load_panel()
    if panel is None:
        return None

    chunks = _chunks(seq)
    probas = [
        panel["clf"].predict_proba(panel["scaler"].transform(tnf(c).reshape(1, -1)))[0]
        for c in chunks
    ]
    proba = np.mean(probas, axis=0)
    classes = panel["clf"].classes_

    order = np.argsort(-proba)
    matches = [{
        "name": str(classes[i]),
        "group": panel["group_of"][classes[i]],
        "probability": round(float(proba[i]), 4),
    } for i in order]

    return {
        "method": ("tetranucleotide-frequency probe vs. reference genomes — a standard "
                   "compositional classifier for short DNA (does NOT use the GenomeOcean "
                   "model; not a sequence alignment)"),
        "n_reference_organisms": panel["n_organisms"],
        "n_windows_used": len(chunks),
        "matches": matches,
    }
