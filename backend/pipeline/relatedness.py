"""
"How does this DNA relate to familiar genomes?"

A rigorous answer needs sequence alignment against a database (BLAST/DIAMOND) or
the MoE routing-fingerprint classifier from genomeocean-moe-main. Neither runs in
this lightweight app, so we provide an honest, coarse, *compositional* signal:
GC-content proximity to a panel of well-studied reference genomes — the same
organisms used as references in genomeocean-moe-main
(scripts/download_reference_genomes.sh).

This is a weak signal and the UI labels it as such. Claude (annotator.py) provides
the richer narrative interpretation on top of these numbers.
"""

from __future__ import annotations

from .sequence_utils import gc_content

# Reference organisms (subset of genomeocean-moe-main's panel) with approximate
# genome-wide GC fraction and taxonomic group.
REFERENCE_ORGANISMS = [
    {"name": "Escherichia coli K-12",          "gc": 0.508, "group": "Gammaproteobacteria"},
    {"name": "Bacillus subtilis 168",          "gc": 0.435, "group": "Firmicutes"},
    {"name": "Mycobacterium tuberculosis H37Rv","gc": 0.656, "group": "Actinobacteria"},
    {"name": "Staphylococcus aureus NCTC8325", "gc": 0.329, "group": "Firmicutes (low GC)"},
    {"name": "Pseudomonas aeruginosa PAO1",    "gc": 0.666, "group": "Gammaproteobacteria"},
    {"name": "Streptomyces coelicolor A3(2)",  "gc": 0.720, "group": "Actinobacteria (high GC)"},
    {"name": "Helicobacter pylori 26695",      "gc": 0.389, "group": "Epsilonproteobacteria"},
    {"name": "Synechocystis sp. PCC 6803",     "gc": 0.477, "group": "Cyanobacteria"},
    {"name": "Methanocaldococcus jannaschii",  "gc": 0.314, "group": "Archaea (Euryarchaeota)"},
]

# GC fractions span roughly 0.30–0.72 in this panel; normalize distance by this.
_GC_SPREAD = 0.42


def relatedness(seq: str) -> dict:
    gc = gc_content(seq)
    matches = []
    for org in REFERENCE_ORGANISMS:
        dist = abs(gc - org["gc"])
        similarity = max(0.0, 1.0 - dist / _GC_SPREAD)
        matches.append({
            "name": org["name"],
            "group": org["group"],
            "reference_gc": round(org["gc"], 3),
            "gc_distance": round(dist, 3),
            "similarity": round(similarity, 3),
        })
    matches.sort(key=lambda m: m["similarity"], reverse=True)
    return {
        "input_gc": round(gc, 3),
        "method": "GC-content proximity to reference genomes (coarse compositional signal)",
        "matches": matches,
    }
