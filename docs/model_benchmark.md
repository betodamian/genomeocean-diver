# GenomeOcean Model Benchmark — Origin Classification

**Date:** 2026-06-09
**Task:** Classify short DNA by source organism using each model's frozen embeddings.
**Hardware:** CPU only (Apple Silicon Mac, 32 GB RAM).
**Reproduce:** `scripts/benchmark_models.py` (100M / 500M) and `scripts/bench_4b_fp32.py` (4B).

---

## What was measured

For each model — **GenomeOcean-100M, -500M, -4B** — plus a classical **tetranucleotide-frequency (TNF)** baseline:

- **Accuracy** — organism classification on held-out DNA. 9 reference organisms
  (*E. coli, B. subtilis, M. tuberculosis, S. aureus, P. aeruginosa, S. coelicolor,
  H. pylori, Synechocystis, M. jannaschii*). Train windows from each genome's first 50 kb;
  **test windows from a held-out 600 kb+ region** (no overlap). 400 bp windows.
- **Protocol** — mean-pool the model's hidden states (every layer, L2-normalized) → train a
  logistic-regression probe → report the **best layer's** held-out top-1 / top-3 accuracy.
  This mirrors the frozen-embedding + linear-probe approach in `genomeocean-moe-main`'s
  `eval_downstream.py`. The TNF baseline uses 256-dim 4-mer frequencies + the same probe.
- **Speed** — model load time, embedding throughput (tokens/sec), seconds per 400 bp window.

---

## Results

| Model | Params | Load (w/ download) | Speed | s / window | Best layer | top-1 | top-3 |
|-------|-------:|-------------------:|------:|-----------:|:----------:|------:|------:|
| **Tetranucleotide** (no model) | — | 0 | instant | ~0 | — | **0.81** | **0.98** |
| GenomeOcean-100M | 120 M | 3 s | 1428 tok/s | 0.06 s | 0 | 0.48 | 0.76 |
| GenomeOcean-500M | 541 M | 110 s | 567 tok/s | 0.14 s | 0 | 0.43 | 0.83 |
| GenomeOcean-4B | 4253 M | ~11 min | 92 tok/s | 0.89 s | 0 | 0.40 | 0.93 |

Chance level: top-1 = 0.11, top-3 = 0.33.

---

## Findings

1. **The classical k-mer baseline wins outright.** Tetranucleotide frequency tops every
   GenomeOcean model on both top-1 (0.81 vs 0.40–0.48) and top-3 (0.98). For classifying
   short DNA by organism, simple composition beats the foundation-model embeddings.

2. **Scaling helps top-3 but not top-1.** As model size grows, top-3 climbs monotonically
   (0.76 → 0.83 → 0.93) — the 4B nearly matches TNF at getting the right organism *into the
   top 3*. But top-1 is flat/declining (0.48 → 0.43 → 0.40): bigger models capture more
   organism signal yet do not get sharper at the single best pick.

3. **The best layer is 0 — even for the 4B (out of 24 layers).** The most
   organism-discriminative representation is always the **raw token embeddings**, not the
   deep contextual layers. The networks' deep processing never builds a *better* organism
   representation than their own input embeddings (which are essentially a learned
   composition signature — a fancier TNF).

4. **Compute cost scales steeply.** 120 M → 4.3 B parameters meant per-window inference went
   0.06 s → 0.89 s (**~15× slower**), throughput fell 1428 → 92 tok/s, and first load reached
   ~11 minutes. On CPU the 4B is borderline impractical; its bf16 weights even produced NaNs
   in attention (float32 was required, ~16 GB RAM).

---

## Scope & caveats (read before citing)

- This is **one narrowly-defined task**: organism classification via **frozen, mean-pooled
  embeddings + a linear probe**, on short DNA, on CPU. It is **not** a general claim that
  "4B is worse than 100M" — on *generative* quality (e.g. the propose-fold / ESMFold pLDDT
  metric in `genomeocean-moe-main`), the larger models do win.
- "Best layer" is chosen on the held-out set, so accuracy numbers are an optimistic
  *upper bound* per model (still fair across models, since all get the same treatment).
- Window/region sampling and probe regularization (`C=0.2`) are fixed; numbers shift a few
  points with different seeds, but the ordering is stable.

## Takeaway for gFMaReNa

For organism/taxonomy from short DNA, **mean-pooling a dense GenomeOcean model underperforms
classical k-mers and does not improve with scale on the sharp metric**. The route to beating
k-mers on taxonomy is not a bigger dense model — it is the **MoE routing-fingerprint
approach** (which extracts taxonomy/function from the router, the subject of the
GenomeOcean-MoE project) or task-specific fine-tuning. This is also why the GenomeOcean Diver
app uses the TNF classifier for origin rather than model embeddings.
