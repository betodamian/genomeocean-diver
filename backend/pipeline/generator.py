"""
DNA auto-completion ("dive forward from the prompt").

A real GenomeOcean model continues a DNA prompt autoregressively, the same way
genomeocean-moe-main/eval/eval_propose_fold.py generates sequences. That model
needs the NeMo container + a GPU + the trained checkpoints on the cluster, so it
cannot run inside this lightweight web app on a laptop.

Two backends therefore exist:

  1. HeuristicGenerator (default) — a codon-frequency model built from the user's
     own input. It is NOT GenomeOcean; it is a transparent placeholder that
     produces a biologically *plausible* continuation (matches the input's codon
     usage, ends on a stop codon) so the 3D view and annotation flow are testable
     end to end with zero heavy dependencies.

  2. GenomeOceanGenerator — loads DOEJGI/GenomeOcean-100M from HuggingFace and
     generates for real. Enabled by setting DIVER_USE_REAL_MODEL=1 (and having
     torch + transformers + the model weights available). This is the seam where
     the cluster model plugs in.

The method string is surfaced in the UI so it is always clear which path ran.
"""

from __future__ import annotations

import hashlib
import os
import random
from collections import Counter

from .sequence_utils import STOP_CODONS, VALID_BASES

# GenomeOcean's TUNED generation config (genomeocean-moe-main model_specs/genomeocean.json).
# The repetition / presence / frequency penalties are NOT optional: without them the model
# collapses into short repetitive loops (e.g. "TTTCGTTTCGTTTCG..."). top_p nucleus sampling
# is part of the recipe too.
GENOMEOCEAN_GEN_PARAMS = {
    "model": "DOEJGI/GenomeOcean-100M",   # dense GO-100M (Mistral arch, vocab 4096)
    "temperature": 0.7394,
    "top_k": 10,
    "top_p": 0.5,
    "repetition_penalty": 1.5846,
    "presence_penalty": 0.9404,
    "frequency_penalty": 0.135,
}


def _seeded_rng(seq: str) -> random.Random:
    """Deterministic RNG seeded from the input, so the same prompt -> same output."""
    digest = hashlib.sha256(seq.encode()).hexdigest()
    return random.Random(int(digest, 16) % (2 ** 32))


# Process-wide cache so the GO-100M weights load exactly once and are shared by
# both the generator and the embedding extractor (embeddings.py).
_GO_MODEL: dict[str, object] = {}


def load_go100m():
    """Return (tokenizer, model) for dense GenomeOcean-100M, loaded once and cached.

    CPU-friendly: float32 + eager attention, so no GPU or flash-attn is needed.
    """
    if "pair" not in _GO_MODEL:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = GENOMEOCEAN_GEN_PARAMS["model"]
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
        model.eval()
        _GO_MODEL["pair"] = (tok, model)
    return _GO_MODEL["pair"]


class HeuristicGenerator:
    """Codon-frequency continuation. Transparent stand-in for the real model."""

    method = "heuristic (codon-frequency model — placeholder for GenomeOcean)"

    def complete(self, seq: str, target_bp: int = 180) -> tuple[str, str]:
        seq = seq.upper()
        rng = _seeded_rng(seq)

        codons = [
            seq[i:i + 3]
            for i in range(0, len(seq) - 2, 3)
            if set(seq[i:i + 3]) <= VALID_BASES
        ]
        coding = [c for c in codons if c not in STOP_CODONS]

        if len(coding) < 5:
            gen = "".join(rng.choice("ACGT") for _ in range(target_bp))
            return gen, "heuristic (random — input too short to model codon usage)"

        counter = Counter(coding)
        pool = list(counter.keys())
        weights = [counter[c] for c in pool]

        n_codons = max(1, target_bp // 3)
        out: list[str] = []
        for k in range(n_codons):
            if k == n_codons - 1:
                out.append(rng.choice(tuple(STOP_CODONS)))   # finish like a real gene
            else:
                out.append(rng.choices(pool, weights=weights, k=1)[0])
        return "".join(out), self.method


class GenomeOceanGenerator:
    """Real autoregressive continuation with GenomeOcean-100M (lazy-loaded).

    GenomeOcean uses a BERT-style tokenizer ([CLS]/[SEP], ~5 bp per BPE token) on a
    Mistral causal-LM backbone. We seed with [CLS] + the prompt's tokens (no trailing
    [SEP]) and let the model continue until [SEP] or the token budget — the same
    convention as genomeocean-moe-main/eval/eval_propose_fold.py. Runs on CPU in
    float32 with eager attention so no GPU / flash-attn is required.
    """

    method = "GenomeOcean-100M (autoregressive)"

    def __init__(self) -> None:
        self._model = None
        self._tok = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._tok, self._model = load_go100m()

    def complete(self, seq: str, target_bp: int = 180) -> tuple[str, str]:
        import torch

        self._ensure_loaded()
        tok, model = self._tok, self._model

        cls_id = tok.cls_token_id if tok.cls_token_id is not None else 1
        sep_id = tok.sep_token_id if tok.sep_token_id is not None else 2

        # [CLS] + prompt tokens, no trailing [SEP] so generation continues the DNA.
        prompt_ids = tok(seq, add_special_tokens=False).input_ids
        ids = [cls_id] + prompt_ids
        start = len(ids)

        # Manual autoregressive sampling loop (mirrors eval_propose_fold.py's
        # full-context fallback). Avoids model.generate(), so it is robust to
        # transformers-version changes in the model's custom remote code. Applies
        # GenomeOcean's tuned penalties so generation doesn't collapse into loops.
        p = GENOMEOCEAN_GEN_PARAMS
        temperature, top_k, top_p = p["temperature"], p["top_k"], p["top_p"]
        rep_pen, pres_pen, freq_pen = (
            p["repetition_penalty"], p["presence_penalty"], p["frequency_penalty"])
        max_new = max(8, target_bp // 5)      # ~5 bp per token
        vocab = getattr(model.config, "vocab_size", 4096)
        neg_inf = float("-inf")
        gen_counts: dict[int, int] = {}

        for _ in range(max_new):
            inp = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                # use_cache=False avoids the model's legacy KV-cache path, which is
                # incompatible with newer transformers (DynamicCache API changed).
                logits = model(input_ids=inp, use_cache=False).logits[0, -1, :vocab].float()

            # Repetition penalty over the whole context (HF-style).
            for t in set(ids):
                if t < vocab:
                    logits[t] = logits[t] / rep_pen if logits[t] > 0 else logits[t] * rep_pen
            # Presence + frequency penalties over already-generated tokens.
            for t, cnt in gen_counts.items():
                logits[t] -= pres_pen + freq_pen * cnt

            logits = logits / temperature

            if top_k and top_k > 0:
                kth = torch.topk(logits, min(top_k, vocab)).values[-1]
                logits[logits < kth] = neg_inf
            if top_p and top_p < 1.0:
                s_logits, s_idx = torch.sort(logits, descending=True)
                cum = torch.cumsum(torch.softmax(s_logits, dim=-1), dim=-1)
                remove = cum > top_p
                remove[0] = False                       # always keep the top token
                logits[s_idx[remove]] = neg_inf

            probs = torch.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
            if nxt == sep_id:
                break
            ids.append(nxt)
            gen_counts[nxt] = gen_counts.get(nxt, 0) + 1

        generated = tok.decode(
            ids[start:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).replace(" ", "").upper()
        generated = "".join(c for c in generated if c in "ACGT")
        return generated, self.method


# Cache backends so the (heavy) GenomeOcean model loads once, not per request.
_GENERATOR_CACHE: dict[str, object] = {}


def get_generator():
    """Pick the backend based on the DIVER_USE_REAL_MODEL environment flag.

    The chosen backend is cached process-wide so the GenomeOcean weights are loaded
    a single time and reused across web requests.
    """
    use_real = os.environ.get("DIVER_USE_REAL_MODEL", "").strip() in ("1", "true", "yes")
    key = "genomeocean" if use_real else "heuristic"
    if key not in _GENERATOR_CACHE:
        if use_real:
            try:
                _GENERATOR_CACHE[key] = GenomeOceanGenerator()
            except Exception:
                _GENERATOR_CACHE[key] = HeuristicGenerator()
        else:
            _GENERATOR_CACHE[key] = HeuristicGenerator()
    return _GENERATOR_CACHE[key]
