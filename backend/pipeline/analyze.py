"""
End-to-end analysis orchestration for GenomeOcean Diver.

Flow (mirrors the spirit of the MoE propose-fold pipeline):
    clean input -> auto-complete (dive) -> find ORFs on the input and the generated
    DNA SEPARATELY -> segment into colored regions -> GC + embedding origin
    -> LLM annotation -> assemble one JSON payload the frontend renders.

ORFs are found on the input and the generated continuation separately so the genes
called in the user's DNA do not depend on the model's random continuation.
"""

from __future__ import annotations

from . import annotator, composition_origin as comp, relatedness as relatedness_mod
from .generator import get_generator
from .sequence_utils import (
    AMINO_ACID_NAMES,
    BACTERIAL_STARTS,
    STOP_CODONS,
    base_counts,
    clean_sequence,
    find_orfs,
    gc_content,
    reverse_complement,
)

# Palette for predicted coding regions (intergenic uses a neutral gray).
CDS_PALETTE = [
    "#2dd4bf", "#60a5fa", "#a78bfa", "#f472b6",
    "#facc15", "#fb923c", "#4ade80", "#38bdf8",
]
INTERGENIC_COLOR = "#5b6472"

MIN_LEN = 12
MAX_LEN = 8000
DEFAULT_COMPLETION_BP = 180


def _select_nonoverlapping(orfs):
    """Greedy longest-first interval selection -> clean linear segmentation."""
    chosen = []
    for orf in sorted(orfs, key=lambda o: o.length_bp, reverse=True):
        if all(orf.end <= c.start or orf.start >= c.end for c in chosen):
            chosen.append(orf)
    chosen.sort(key=lambda o: o.start)
    return chosen


def _region_details(seq_slice: str, orf=None) -> dict:
    details = {
        "gc_content": round(gc_content(seq_slice), 3),
        "length_bp": len(seq_slice),
    }
    if orf is not None:
        # Read codons off the strand the gene is actually on. For a minus-strand
        # gene the coding sequence is the reverse complement of the forward slice,
        # so the start/stop codons must be read from there (this was the bug that
        # showed "stop CAA" — the reverse complement of a TTG start).
        coding = reverse_complement(seq_slice) if orf.strand == "-" else seq_slice
        sc = coding[:3] if len(coding) >= 3 else ""
        stc = coding[-3:] if len(coding) >= 3 else ""
        details["start_codon"] = sc if sc in BACTERIAL_STARTS else (f"{sc} (partial)" if sc else "")
        details["stop_codon"] = (
            stc if stc in STOP_CODONS
            else (f"{stc} (no stop — gene runs off the edge)" if stc else "")
        )
        details["codon_count"] = len(seq_slice) // 3
        first_aa = orf.protein[:1]
        details["first_amino_acid"] = (
            f"{first_aa} ({AMINO_ACID_NAMES.get(first_aa, 'unknown')})" if first_aa else ""
        )
    return details


def _segment_subsequence(subseq: str, offset: int, in_generated: bool,
                         start_cds_idx: int) -> tuple[list[dict], int]:
    """Find ORFs within `subseq` and tile [offset, offset+len) with regions.

    Coordinates in the returned regions are global (offset-adjusted). CDS numbering
    continues from `start_cds_idx`. Returns (regions, next_cds_idx).
    """
    n = len(subseq)
    chosen = _select_nonoverlapping(find_orfs(subseq, min_aa=20))
    regions: list[dict] = []
    cursor = 0
    cds_idx = start_cds_idx

    def add_intergenic(lo: int, hi: int):
        if hi <= lo:
            return
        regions.append({
            "id": f"intergenic-{offset + lo}",
            "type": "generated-intergenic" if in_generated else "intergenic",
            "label": "Intergenic region (between genes)",
            "start": offset + lo,
            "end": offset + hi,
            "strand": None,
            "in_generated": in_generated,
            "protein": None,
            "length_aa": 0,
            "color": INTERGENIC_COLOR,
            "details": _region_details(subseq[lo:hi]),
        })

    for orf in chosen:
        add_intergenic(cursor, orf.start)
        cds_idx += 1
        color = CDS_PALETTE[(cds_idx - 1) % len(CDS_PALETTE)]
        regions.append({
            "id": f"orf-{cds_idx}",
            "type": "generated-CDS" if in_generated else "CDS",
            "label": f"Open reading frame {cds_idx} (predicted gene)",
            "start": offset + orf.start,
            "end": offset + orf.end,
            "strand": orf.strand,
            "in_generated": in_generated,
            "protein": orf.protein,
            "length_aa": orf.length_aa,
            "color": color,
            "details": _region_details(subseq[orf.start:orf.end], orf),
        })
        cursor = orf.end

    add_intergenic(cursor, n)
    return regions, cds_idx


def analyze(raw_sequence: str, generate: bool = True,
            completion_bp: int = DEFAULT_COMPLETION_BP) -> dict:
    clean, removed = clean_sequence(raw_sequence)

    if len(clean) < MIN_LEN:
        raise ValueError(
            f"Sequence too short after cleaning ({len(clean)} usable bases). "
            f"Provide at least {MIN_LEN} bases of A/C/G/T."
        )
    if len(clean) > MAX_LEN:
        raise ValueError(
            f"Sequence too long ({len(clean)} bases). Limit is {MAX_LEN} for this demo."
        )

    # 1. Auto-complete ("dive forward").
    generated, gen_method = ("", "none")
    if generate:
        generator = get_generator()
        generated, gen_method = generator.complete(clean, target_bp=completion_bp)

    full = clean + generated

    # 2. Find ORFs and segment — INPUT and GENERATED analyzed SEPARATELY so the genes
    # in the user's DNA do not depend on the model's random continuation.
    regions, cds_idx = _segment_subsequence(clean, 0, in_generated=False, start_cds_idx=0)
    if generated:
        gen_regions, cds_idx = _segment_subsequence(
            generated, len(clean), in_generated=True, start_cds_idx=cds_idx)
        regions += gen_regions

    # 3. Composition + relatedness.
    composition = {
        "length_bp": len(full),
        "input_length_bp": len(clean),
        "generated_length_bp": len(generated),
        "gc_content": round(gc_content(full), 3),
        "base_counts": base_counts(full),
        "chars_removed_from_input": removed,
    }
    rel = relatedness_mod.relatedness(full)

    # 3b. Compositional origin: a tetranucleotide-frequency probe vs reference genomes.
    # This is the accurate origin signal (held-out top-3 ~0.96-0.99). It does NOT use the
    # GenomeOcean model — the earlier GO-100M embedding probe was too unreliable.
    # Run on the *input* DNA (not the model-generated tail).
    composition_origin = None
    if comp.panel_available():
        try:
            composition_origin = comp.origin(clean)
        except Exception:
            composition_origin = None

    # 4. Natural-language annotation (LLM, or rule-based fallback).
    annotation = annotator.annotate(
        composition=composition,
        regions=regions,
        relatedness=rel,
        input_len=len(clean),
        generated_len=len(generated),
        composition_origin=composition_origin,
    )

    coding = [r for r in regions if r["type"] in ("CDS", "generated-CDS")]

    return {
        "input": {
            "sequence": clean,
            "length": len(clean),
            "chars_removed": removed,
        },
        "completion": {
            "generated": generated,
            "full_sequence": full,
            "generated_length": len(generated),
            "method": gen_method,
        },
        "composition": composition,
        "stats": {
            "num_regions": len(regions),
            "num_predicted_genes": len(coding),
            "coding_density": round(
                sum(r["end"] - r["start"] for r in coding) / len(full), 3
            ) if full else 0.0,
        },
        "regions": regions,
        "relatedness": rel,
        "composition_origin": composition_origin,
        "annotation": annotation,
    }
