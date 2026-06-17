"""
LLM annotation layer.

Takes the deterministic analysis (composition, predicted ORFs, GC-relatedness) and
asks an LLM to write a plain-English, biologist-grade interpretation for a user with
no biology background.

Three providers, chosen automatically (see active_provider):
  - "gemini"  — Google Gemini via the free `google-genai` SDK. Reads GEMINI_API_KEY
                (or GOOGLE_API_KEY). Get a FREE key at https://aistudio.google.com/ .
  - "claude"  — Anthropic via the `anthropic` SDK. Reads ANTHROPIC_API_KEY. Pay-per-token.
  - None      — no key configured -> rule-based fallback (free, no LLM).

Force a provider with DIVER_LLM_PROVIDER=gemini|claude|none. Default "auto" prefers
Gemini (the free option) if its key is set, then Claude, then the fallback.

The response always reports which path produced it via `source`.
"""

from __future__ import annotations

import json
import os

from pydantic import BaseModel

CLAUDE_MODEL = os.environ.get("DIVER_CLAUDE_MODEL", "claude-opus-4-8")
GEMINI_MODEL = os.environ.get("DIVER_GEMINI_MODEL", "gemini-2.5-flash")

# Plain-English glossary used in the rule-based fallback and merged with the LLM's.
BASE_GLOSSARY = {
    "ORF": "Open Reading Frame — a stretch of DNA that starts with a start codon and runs in-frame to a stop codon, i.e. a candidate gene.",
    "CDS": "Coding Sequence — the portion of an ORF that actually gets translated into protein.",
    "codon": "A group of three DNA letters that codes for one amino acid (or a stop signal).",
    "start codon": "The codon (usually ATG) that marks where protein translation begins.",
    "stop codon": "One of TAA, TAG, or TGA — marks where translation ends.",
    "reading frame": "Which of the three possible groupings-into-triplets you read the DNA in.",
    "GC content": "The fraction of the DNA that is G or C. It varies by organism and hints at origin.",
    "intergenic": "DNA between genes that does not appear to code for a protein.",
    "strand": "DNA is double-stranded; genes can be read off the forward (+) or reverse (-) strand.",
    "base pair": "One rung of the DNA ladder — a single letter position (A, C, G, or T).",
}


# --- Structured output schema the LLM must fill ----------------------------

class RegionNote(BaseModel):
    region_id: str
    plain_summary: str        # one sentence, no jargon
    likely_function: str      # best-guess functional category
    confidence: str           # "low" | "medium" | "high"


class RelatednessNote(BaseModel):
    organism: str
    relationship: str         # plain-English note on the connection


class GlossaryTerm(BaseModel):
    term: str
    definition: str


class Annotation(BaseModel):
    headline: str             # short title for the whole sequence
    summary: str              # 2-4 sentence overview for a non-biologist
    likely_origin: str        # e.g. "a high-GC bacterium such as an actinobacterium"
    origin_reasoning: str     # why, referencing GC / codon usage / ORF density
    region_notes: list[RegionNote]
    relatedness_notes: list[RelatednessNote]
    glossary: list[GlossaryTerm]
    caveats: str              # what this analysis can and cannot conclude


SYSTEM_PROMPT = """You are the annotation engine inside "GenomeOcean Diver", a tool that \
explains DNA sequences to users who have NO biology background.

You are given a computational analysis of a DNA sequence: its composition, the open \
reading frames (ORFs) predicted from it, the proteins those ORFs would translate to, \
and a coarse GC-content comparison to reference genomes.

Your job: write a clear, accurate, plain-English interpretation.

Rules:
- Use correct biological terminology, but ALWAYS pair each technical term with a short \
plain-English explanation the first time it appears.
- Be explicit and honest about evidence. These conclusions are INFERENCES from sequence \
composition and predicted ORFs — they are NOT database alignments, structural folds, or \
experimental results. Never state an organism identity as fact; say "consistent with" or \
"resembles".
- Calibrate confidence. Short ORFs and GC-only signals are weak evidence; say so.
- For each region you are given, write one jargon-free sentence plus a best-guess \
functional category (e.g. "likely protein-coding gene", "non-coding spacer", \
"too short to call"). Use the exact region_id you were given.
- Keep the glossary to the terms you actually used.
- Write for curiosity and clarity, not for an expert. Short sentences."""


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------

def _has_gemini_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _has_claude_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def active_provider() -> str | None:
    """Which LLM provider will be used given the current environment."""
    forced = os.environ.get("DIVER_LLM_PROVIDER", "auto").strip().lower()
    if forced == "gemini":
        return "gemini" if _has_gemini_key() else None
    if forced == "claude":
        return "claude" if _has_claude_key() else None
    if forced in ("none", "off"):
        return None
    # auto: prefer the free option (Gemini), then Claude.
    if _has_gemini_key():
        return "gemini"
    if _has_claude_key():
        return "claude"
    return None


def active_model() -> str | None:
    p = active_provider()
    return {"gemini": GEMINI_MODEL, "claude": CLAUDE_MODEL}.get(p)


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

def _build_payload(composition: dict, regions: list[dict], relatedness: dict,
                   input_len: int, generated_len: int,
                   composition_origin: dict | None = None) -> dict:
    slim_regions = []
    for r in regions:
        slim_regions.append({
            "id": r["id"],
            "type": r["type"],
            "strand": r.get("strand"),
            "start": r["start"],
            "end": r["end"],
            "length_bp": r["end"] - r["start"],
            "in_generated_region": r["in_generated"],
            "protein_preview": (r.get("protein") or "")[:100],
            "protein_length_aa": r.get("length_aa", 0),
            "gc_content": r.get("details", {}).get("gc_content"),
        })
    payload = {
        "input_length_bp": input_len,
        "model_completed_length_bp": generated_len,
        "composition": composition,
        "gc_relatedness": relatedness,
        "regions": slim_regions,
    }
    if composition_origin:
        # Top-3 organisms from the tetranucleotide-composition classifier (k-mer based,
        # NOT an AI model). This is the more reliable origin signal; weigh it heavily.
        payload["tetranucleotide_composition_origin"] = {
            "method": composition_origin["method"],
            "note": "This is a k-mer composition classifier, not an AI/embedding model.",
            "top_matches": composition_origin["matches"][:3],
        }
    return payload


def _user_text(payload: dict) -> str:
    return ("Here is the analysis of one DNA sequence. Produce the annotation.\n\n"
            + json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

def _gemini_annotate(payload: dict) -> Annotation | None:
    try:
        from google import genai
    except ImportError:
        return None
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    try:
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=_user_text(payload),
            config={
                "system_instruction": SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "response_schema": Annotation,
                "temperature": 0.4,
            },
        )
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, Annotation):
            return parsed
        # Some SDK versions return a dict / JSON text instead of a model instance.
        if isinstance(parsed, dict):
            return Annotation(**parsed)
        if getattr(resp, "text", None):
            return Annotation(**json.loads(resp.text))
        return None
    except Exception:
        return None


def _claude_annotate(payload: dict) -> Annotation | None:
    try:
        import anthropic
    except ImportError:
        return None
    if not _has_claude_key():
        return None
    try:
        client = anthropic.Anthropic()
        response = client.messages.parse(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _user_text(payload)}],
            output_format=Annotation,
        )
        return response.parsed_output
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Rule-based fallback (free, no LLM)
# ---------------------------------------------------------------------------

def _rule_based_annotate(payload: dict, regions: list[dict],
                         relatedness: dict) -> Annotation:
    gc = relatedness["input_gc"]
    top = relatedness["matches"][0] if relatedness["matches"] else None
    coding = [r for r in regions if r["type"] in ("CDS", "generated-CDS")]

    if gc >= 0.6:
        gc_phrase = "high — consistent with organisms like actinobacteria (e.g. Mycobacterium, Streptomyces)"
    elif gc <= 0.4:
        gc_phrase = "low — consistent with organisms like Staphylococcus or Helicobacter"
    else:
        gc_phrase = "moderate — consistent with many common bacteria such as E. coli"

    summary = (
        f"This sequence is {payload['input_length_bp']} base pairs long with a GC content of "
        f"{gc:.0%} ({gc_phrase.split(' — ')[0]}). The analysis found "
        f"{len(coding)} predicted protein-coding region(s) (open reading frames). "
        "These calls come from reading-frame analysis of the sequence itself, not from "
        "comparison to a database."
    )

    region_notes = []
    for r in regions:
        if r["type"] in ("CDS", "generated-CDS"):
            aa = r.get("length_aa", 0)
            fn = "likely protein-coding gene" if aa >= 50 else "short candidate gene (weak evidence)"
            note = (f"A possible gene about {aa} amino acids long on the "
                    f"{r.get('strand', '+')} strand.")
        else:
            fn = "non-coding spacer"
            note = "DNA between genes with no clear protein-coding signal."
        region_notes.append(RegionNote(region_id=r["id"], plain_summary=note,
                                       likely_function=fn, confidence="low"))

    relatedness_notes = []
    for m in relatedness["matches"][:3]:
        relatedness_notes.append(RelatednessNote(
            organism=m["name"],
            relationship=(f"GC content is within {m['gc_distance']:.0%} of this organism's "
                          f"genome — a coarse compositional resemblance only."),
        ))

    glossary = [GlossaryTerm(term=k, definition=v) for k, v in BASE_GLOSSARY.items()]

    return Annotation(
        headline=(f"{gc:.0%}-GC DNA with {len(coding)} predicted gene(s)"),
        summary=summary,
        likely_origin=(top["group"] if top else "an unidentified microbe"),
        origin_reasoning=(f"GC content of {gc:.0%} is closest to {top['name']} "
                          f"({top['reference_gc']:.0%})." if top else "Insufficient signal."),
        region_notes=region_notes,
        relatedness_notes=relatedness_notes,
        glossary=glossary,
        caveats=("This is a composition- and reading-frame-based inference, not a database "
                 "match or a 3D structure prediction. Treat organism guesses as rough hints."),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def annotate(composition: dict, regions: list[dict], relatedness: dict,
             input_len: int, generated_len: int,
             composition_origin: dict | None = None) -> dict:
    payload = _build_payload(composition, regions, relatedness, input_len,
                             generated_len, composition_origin)

    provider = active_provider()
    result = None
    if provider == "gemini":
        result = _gemini_annotate(payload)
        source = f"gemini ({GEMINI_MODEL})" if result else None
    elif provider == "claude":
        result = _claude_annotate(payload)
        source = f"claude ({CLAUDE_MODEL})" if result else None
    else:
        source = None

    if result is None:
        result = _rule_based_annotate(payload, regions, relatedness)
        source = "rule-based (no LLM key set, or the call failed)"

    out = result.model_dump()
    out["source"] = source
    out["provider"] = provider if (result and provider) else "none"
    return out
