"""
Embedding-based origin analysis using GenomeOcean's learned representation.

This is the part that uses what the model actually *learned*, not just its output
letters. We run the input DNA through GenomeOcean-100M, mean-pool its final hidden
states into a 768-dim vector (an "embedding"), and compare that vector — by cosine
similarity — against a precomputed panel of embeddings from reference genomes.

This mirrors how genomeocean-moe-main uses frozen embeddings for downstream tasks
(eval_downstream.py) and the finding that "the MoE encodes taxonomy in its hidden
state". Origin/taxonomy is exactly what genomic embeddings separate well.

The reference panel is built by scripts/build_reference_embeddings.py and saved to
backend/data/reference_embeddings.npz. If that file is missing, origin-by-embedding
is simply skipped (the app still runs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PANEL_PATH = Path(__file__).resolve().parent.parent / "data" / "reference_embeddings.npz"

EMBED_DIM = 768
_MAX_TOKENS = 400          # cap context for speed on CPU
CHUNK_BP = 400             # window size for both the panel and query chunking.
                           # MUST match the panel build window size: mean-pooled
                           # embeddings are length-sensitive, so panel and query
                           # must be embedded at the same scale.

# Which hidden-state layer to pool. A layer/pooling sweep over reference genomes
# (scripts/build_reference_embeddings.py findings) showed the token-embedding layer
# (0) carries by far the most organism/taxonomic signal in GO-100M — it is the
# model's learned compositional representation. Deeper layers become next-token
# predictive and lose organism identity (last-layer purity ~chance).
EMBED_LAYER = 0

_panel_cache: dict | None = None


def panel_available() -> bool:
    return PANEL_PATH.exists()


def embed(seq: str) -> np.ndarray:
    """Mean-pooled, L2-NORMALIZED GenomeOcean embedding of a DNA sequence (768-dim).

    Pools hidden-state layer EMBED_LAYER. The L2 normalization is important: the raw
    mean-pooled magnitude depends on sequence length (mean of more tokens -> smaller
    norm), which otherwise swamps the organism signal and makes the probe fail on
    inputs whose length differs from the panel windows.
    """
    import torch

    from .generator import load_go100m

    tok, model = load_go100m()
    cls = tok.cls_token_id if tok.cls_token_id is not None else 1

    ids = [cls] + tok(seq, add_special_tokens=False).input_ids
    ids = ids[:_MAX_TOKENS]
    inp = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        hs = model.model(
            input_ids=inp, use_cache=False, output_hidden_states=True
        ).hidden_states
    hidden = hs[EMBED_LAYER][0]                                  # (T, 768)
    pooled = hidden[1:].mean(0) if hidden.shape[0] > 1 else hidden.mean(0)  # skip [CLS]
    vec = pooled.float().numpy()
    return vec / (np.linalg.norm(vec) + 1e-9)


def _load_panel() -> dict | None:
    """Load reference embeddings and train a logistic-regression probe on them.

    Raw cosine / nearest-neighbor on these embeddings performs at chance on held-out
    sequences; a trained linear probe recovers the organism signal (the same approach
    genomeocean-moe-main/eval/eval_downstream.py uses on frozen embeddings). Training
    216-1600 examples of a 9-way LogisticRegression takes well under a second.
    """
    global _panel_cache
    if not panel_available():
        return None

    # Reload if the panel file changed on disk (e.g. it was rebuilt while the server
    # was running) — otherwise a long-lived process would keep serving a stale panel.
    mtime = PANEL_PATH.stat().st_mtime
    if _panel_cache is not None and _panel_cache.get("_mtime") == mtime:
        return _panel_cache

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    data = np.load(PANEL_PATH, allow_pickle=True)
    X = data["vectors"].astype(np.float64)               # (N, 768) raw pooled
    labels = data["labels"].astype(str)
    groups = data["groups"].astype(str)

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=5000, C=0.2).fit(scaler.transform(X), labels)
    group_of = {l: g for l, g in zip(labels, groups)}

    _panel_cache = {
        "scaler": scaler,
        "clf": clf,
        "group_of": group_of,
        "n_examples": int(len(X)),
        "n_organisms": int(len(set(labels))),
        "_mtime": mtime,
    }
    return _panel_cache


def _chunks(seq: str, size: int = CHUNK_BP, min_last: int = 150) -> list[str]:
    """Split a sequence into windows of `size` bp (so the query is embedded at the
    same scale as the panel windows). Drops a trailing window shorter than min_last."""
    if len(seq) <= size:
        return [seq]
    out = [seq[i:i + size] for i in range(0, len(seq), size)]
    out = [c for c in out if len(c) >= min_last]
    return out or [seq[:size]]


def reference_origin(seq: str) -> dict | None:
    """Predict which reference organism the input most resembles, from GO-100M
    embeddings via a trained linear probe. Returns a probability ranking.

    The input is split into CHUNK_BP windows and the probe's probabilities are
    averaged across windows — this keeps the query at the same length scale as the
    panel and makes longer inputs more reliable.
    """
    panel = _load_panel()
    if panel is None:
        return None

    chunks = _chunks(seq)
    probas = []
    for c in chunks:
        xs = panel["scaler"].transform(embed(c).reshape(1, -1))
        probas.append(panel["clf"].predict_proba(xs)[0])
    proba = np.mean(probas, axis=0)
    classes = panel["clf"].classes_

    order = np.argsort(-proba)
    matches = [{
        "name": str(classes[i]),
        "group": panel["group_of"][classes[i]],
        "probability": round(float(proba[i]), 4),
    } for i in order]

    return {
        "method": ("linear probe on GenomeOcean-100M embeddings — which of the "
                   "reference organisms the input most resembles (uses the model's "
                   "learned representation, not GC or sequence alignment)"),
        "model": "DOEJGI/GenomeOcean-100M",
        "n_reference_organisms": panel["n_organisms"],
        "n_windows_used": len(chunks),
        "matches": matches,
    }
