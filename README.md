# 🌊 GenomeOcean Diver

A web app for **diving into a DNA sequence**: paste DNA, and the Diver lets the model
**auto-complete the DNA forward**, predicts the genes inside it, estimates where it
comes from (including from GenomeOcean's own embeddings), and writes a **plain-English
breakdown** of what each part likely is — with a one-click **Copy full report** button
so you can paste the whole analysis somewhere to fact-check it.

Built as an extension of [`genomeocean-moe-main`](../genomeocean-moe-main): it reuses
that project's annotation classes (CDS / tRNA / rRNA / ncRNA / intergenic), its
propose-fold-style ORF pipeline, its reference-genome panel, and the GenomeOcean
generation settings.

> **For a non-biologist:** every technical term in the UI comes with a plain-English
> explanation, and there's a glossary on every result.

---

## What you get

A single full-width results page with:

- An **LLM-written summary** (Gemini, or a free rule-based fallback) — headline, likely
  origin, and honest caveats.
- An **Overview**: length, GC content, base composition, predicted gene count, and which
  DNA-completion backend ran.
- **Two origin estimates side by side**: a GenomeOcean **embedding probe** (the model's
  learned representation) and a coarse **GC-content** comparison.
- A **clickable list of regions** with a per-region detail card (predicted protein,
  codons, GC, strand).
- The **full sequence** (your input + the model-completed continuation) and a **glossary**.
- A **Copy full report** button that puts the entire input/output/results on your
  clipboard as plain text — handy for pasting into an LLM to fact-check the analysis.

---

## Quick start

```bash
cd genomeocean-diver
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt

# Optional — turns on rich LLM annotations. Pick ONE:
export GEMINI_API_KEY=...        # FREE — get one at https://aistudio.google.com/
# export ANTHROPIC_API_KEY=sk-ant-...   # Claude (pay-per-token)

./run.sh          # or: uvicorn backend.app:app --reload --port 8000
```

Open **http://localhost:8000**, click **Load example**, then **Submit & Dive**.

Without any API key the app still works — it falls back to a free rule-based annotation
and tells you so in the UI.

### Annotation provider (free vs paid)

The app auto-selects: **Gemini** if `GEMINI_API_KEY` is set (free tier — recommended for
testing), else **Claude** if `ANTHROPIC_API_KEY` is set (pay-per-token), else the free
**rule-based** fallback. Force one with `DIVER_LLM_PROVIDER=gemini|claude|none`.

> Note: a Google **AI *Plus*** subscription (the Gemini chat app) does **not** give API
> access. The free **API key** comes from **Google AI Studio** (aistudio.google.com),
> which is a separate, free-tier developer product.

---

## How it works (the pipeline)

```
 DNA text
    │  clean (keep A/C/G/T)
    ▼
 auto-complete forward ──────────────┐  generator.py
    │  heuristic now / GenomeOcean-100M with DIVER_USE_REAL_MODEL=1
    ▼
 find ORFs on the full sequence ─────┐  sequence_utils.py
    │  pyrodigal if installed, else a 6-frame scanner
    ▼
 segment into colored regions ───────┐  analyze.py
    ▼
 origin: GC-relatedness + embedding probe ┐  relatedness.py / embeddings.py
    ▼
 LLM writes the annotation ──────────┐  annotator.py  (Gemini, or rule-based fallback)
    ▼
 JSON  →  detail panels + Copy-report
```

### Honest scope (so you can describe it accurately)

- **Real biology, computed locally:** GC content, base composition, open-reading-frame
  detection, and translation to protein are all real and run with no model.
- **DNA auto-completion has two backends.** The default is a transparent
  codon-frequency *heuristic* (zero ML dependencies) so the app runs anywhere; the UI
  always says which backend ran. Setting `DIVER_USE_REAL_MODEL=1` (with
  `torch`/`transformers` installed) switches to the **real, dense `GenomeOcean-100M`**
  from HuggingFace — this is tested and runs on a laptop CPU (~8 s first call to load,
  ~1–2 s after). Note: this is the *dense* GO-100M; Junho's **MoE** model is the one
  that still needs the NeMo container + GPU + cluster checkpoints.
- **Origin has two signals.** (1) A coarse **GC-content** proximity (always on, no
  model). (2) An **embedding probe** that uses GenomeOcean's *learned representation*:
  it runs the input through GO-100M, pools the token-embedding layer, and applies a
  logistic-regression probe (the same frozen-embeddings + linear-probe recipe as the
  MoE `eval_downstream.py`) to say which reference organism it most resembles. This is
  on only in real-model mode with a prebuilt panel. Neither is a sequence alignment.
- **Annotations are Claude's inference**, explicitly framed as "consistent with",
  not database facts.

---

## Configuration

| Env var | Default | Purpose |
|---------|---------|---------|
| `GEMINI_API_KEY` | — | Free Gemini annotations (Google AI Studio key). |
| `ANTHROPIC_API_KEY` | — | Claude annotations, pay-per-token (`anthropic` SDK). |
| `DIVER_LLM_PROVIDER` | `auto` | Force `gemini` / `claude` / `none`. |
| `DIVER_GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model. |
| `DIVER_CLAUDE_MODEL` | `claude-opus-4-8` | Claude model. |
| `DIVER_USE_REAL_MODEL` | off | Use real GenomeOcean-100M for DNA completion. |
| `PORT` | `8000` | Server port. |

See `.env.example`.

---

## Project layout

```
genomeocean-diver/
├── backend/
│   ├── app.py                  FastAPI: /api/analyze, /api/health, serves frontend
│   ├── requirements.txt
│   └── pipeline/
│       ├── sequence_utils.py   ORF finding, translation, GC (no model)
│       ├── generator.py        DNA auto-complete (heuristic / GenomeOcean-100M)
│       ├── relatedness.py      GC proximity to reference genomes
│       ├── embeddings.py       GenomeOcean embedding probe (origin)
│       ├── annotator.py        LLM structured-output annotation + fallback
│       └── analyze.py          orchestration + region segmentation
├── frontend/
│   ├── index.html
│   ├── app.js                  fetch + render + region selection + copy-report
│   └── style.css
├── scripts/build_reference_embeddings.py
├── run.sh
└── .env.example
```

No frontend build step — Tailwind loads from a CDN.

---

## Using the real GenomeOcean model (completion + embedding origin)

The dense GenomeOcean-100M is wired in and tested. To turn it on:

```bash
source .venv/bin/activate
pip install torch transformers scikit-learn      # ~minutes, one time
export DIVER_USE_REAL_MODEL=1

# Build the reference embedding panel once (fetches genomes from NCBI, embeds them):
python scripts/build_reference_embeddings.py     # ~45 s, writes backend/data/

./run.sh
```

The first analysis downloads the model (~400 MB) and loads it (~8 s); the model then
stays in memory so later requests take ~1–2 s. The header badge reads
"GenomeOcean model: on". With the flag off, the fast heuristic backend is used and the
embedding-origin panel is skipped.

### How the embedding-origin probe performs (validated)

Held-out organism classification (9 reference organisms, chance = 11% top-1 / 33% top-3):

| Input length | GO-embedding probe (top-1 / top-3) | Tetranucleotide freq (top-1 / top-3) |
|---|---|---|
| 150 bp | 0.36 / 0.71 | 0.56 / 0.96 |
| 250 bp | 0.42 / 0.78 | 0.75 / 0.94 |
| 400 bp | 0.53 / 0.86 | 0.85 / 1.00 |

Takeaways, stated honestly: the GO-100M embedding probe is **well above chance** and
genuinely uses the model's learned representation, but **classic tetranucleotide
composition still beats it** — and **raw cosine / nearest-neighbor on the embeddings
performs at chance** (a trained probe is required). It's a per-window-noisy signal:
trust the top-3 and the probabilities more than the top-1.

## Ideas / next steps

- Wire the cluster **MoE** model (routing fingerprints) in behind the same generator/seam.
- Replace GC-relatedness with a real alignment (DIAMOND) or the MoE routing classifier.
- Fold predicted proteins with ESMFold (as `eval_propose_fold.py` does) and show the
  pLDDT + 3D protein structure for predicted genes.
- Add tRNA/rRNA detection (Infernal/tRNAscan) so non-coding regions get real calls.
- Show per-base expert-routing fingerprints from the MoE model.
```
