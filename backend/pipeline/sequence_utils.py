"""
Core DNA biology utilities for GenomeOcean Diver.

This module is the "real biology" layer — it does not call any neural model.
It mirrors the conventions used in genomeocean-moe-main:
  - the same annotation classes (CDS / tRNA / rRNA / ncRNA / intergenic),
  - ORF extraction analogous to eval_propose_fold.py (which uses pyrodigal),
    but with a dependency-free pure-Python fallback so the app runs anywhere.

If `pyrodigal` is installed (it's in the NeMo container the MoE repo uses),
we use it for higher-quality gene calls. Otherwise we use a 6-frame scanner.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_BASES = set("ACGT")
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

START_CODONS = {"ATG"}                      # canonical start
BACTERIAL_STARTS = {"ATG", "GTG", "TTG"}    # prokaryotes also use GTG / TTG
STOP_CODONS = {"TAA", "TAG", "TGA"}

# Standard genetic code (codon -> single-letter amino acid; * = stop)
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Amino-acid single-letter -> full name (used to humanize annotations)
AMINO_ACID_NAMES = {
    "A": "Alanine", "R": "Arginine", "N": "Asparagine", "D": "Aspartate",
    "C": "Cysteine", "E": "Glutamate", "Q": "Glutamine", "G": "Glycine",
    "H": "Histidine", "I": "Isoleucine", "L": "Leucine", "K": "Lysine",
    "M": "Methionine", "F": "Phenylalanine", "P": "Proline", "S": "Serine",
    "T": "Threonine", "W": "Tryptophan", "Y": "Tyrosine", "V": "Valine",
    "*": "Stop",
}


@dataclass
class ORF:
    """An open reading frame in forward-strand coordinates (0-based, half-open)."""
    start: int
    end: int            # exclusive; includes the stop codon
    strand: str         # "+" or "-"
    protein: str        # translated amino acids (stop excluded)
    start_codon: str
    frame: int = 0

    @property
    def length_bp(self) -> int:
        return self.end - self.start

    @property
    def length_aa(self) -> int:
        return len(self.protein)


# ---------------------------------------------------------------------------
# Basic sequence operations
# ---------------------------------------------------------------------------

def clean_sequence(raw: str) -> tuple[str, int]:
    """Uppercase and strip anything that isn't A/C/G/T.

    Returns (clean_sequence, num_chars_removed). N and whitespace are dropped
    so downstream codon math stays simple.
    """
    if not raw:
        return "", 0
    upper = raw.upper()
    kept = [c for c in upper if c in VALID_BASES]
    clean = "".join(kept)
    removed = len(upper.replace("\n", "").replace(" ", "").replace("\r", "").replace("\t", "")) - len(clean)
    return clean, max(0, removed)


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq)


def base_counts(seq: str) -> dict[str, int]:
    return {b: seq.count(b) for b in "ACGT"}


def translate(dna: str) -> str:
    """Translate a DNA coding sequence to protein. Trailing partial codon ignored.

    A terminal stop codon, if present, is dropped from the returned protein.
    """
    protein = []
    for i in range(0, len(dna) - 2, 3):
        aa = CODON_TABLE.get(dna[i:i + 3], "X")
        protein.append(aa)
    out = "".join(protein)
    if out.endswith("*"):
        out = out[:-1]
    return out


# ---------------------------------------------------------------------------
# ORF finding
# ---------------------------------------------------------------------------

def _scan_strand(seq: str, min_aa: int, starts: set[str]) -> list[tuple[int, int, int]]:
    """Find non-overlapping (per frame) ORFs in a single strand.

    Returns list of (start, end_exclusive_including_stop, frame).
    """
    n = len(seq)
    out: list[tuple[int, int, int]] = []
    for frame in range(3):
        i = frame
        while i <= n - 3:
            if seq[i:i + 3] in starts:
                j = i
                stop = None
                while j <= n - 3:
                    if seq[j:j + 3] in STOP_CODONS:
                        stop = j
                        break
                    j += 3
                if stop is not None:
                    end = stop + 3
                    length_aa = (end - i) // 3 - 1  # minus the stop codon
                    if length_aa >= min_aa:
                        out.append((i, end, frame))
                    i = end          # jump past this ORF in this frame
                    continue
                else:
                    break            # no stop ahead in this frame -> done with frame
            i += 3
    return out


def _find_orfs_python(seq: str, min_aa: int, starts: set[str]) -> list[ORF]:
    n = len(seq)
    orfs: list[ORF] = []

    for (i, end, frame) in _scan_strand(seq, min_aa, starts):
        coding = seq[i:end - 3]
        orfs.append(ORF(start=i, end=end, strand="+", protein=translate(coding),
                        start_codon=seq[i:i + 3], frame=frame))

    rc = reverse_complement(seq)
    for (i, end, frame) in _scan_strand(rc, min_aa, starts):
        coding = rc[i:end - 3]
        # map reverse-complement coords back to forward-strand coords
        f_start = n - end
        f_end = n - i
        orfs.append(ORF(start=f_start, end=f_end, strand="-", protein=translate(coding),
                        start_codon=rc[i:i + 3], frame=frame))

    return orfs


def _find_orfs_pyrodigal(seq: str, min_aa: int) -> list[ORF] | None:
    """Use pyrodigal (metagenome mode) if available, mirroring eval_propose_fold.py."""
    try:
        import pyrodigal
    except ImportError:
        return None
    if len(seq) < 90:
        return None
    try:
        finder = pyrodigal.GeneFinder(meta=True)
        genes = finder.find_genes(seq.encode())
    except Exception:
        return None

    orfs: list[ORF] = []
    for gene in genes:
        protein = gene.translate()
        if protein.endswith("*"):
            protein = protein[:-1]
        if len(protein) < min_aa:
            continue
        # pyrodigal coords are 1-based inclusive
        start = gene.begin - 1
        end = gene.end
        strand = "+" if gene.strand == 1 else "-"
        orfs.append(ORF(start=start, end=end, strand=strand, protein=protein,
                        start_codon=seq[start:start + 3] if strand == "+" else "ATG"))
    return orfs


def find_orfs(seq: str, min_aa: int = 25, bacterial_starts: bool = True) -> list[ORF]:
    """Return ORFs on both strands, preferring pyrodigal when installed."""
    seq = seq.upper()
    via_pyrodigal = _find_orfs_pyrodigal(seq, min_aa)
    if via_pyrodigal is not None:
        return via_pyrodigal
    starts = BACTERIAL_STARTS if bacterial_starts else START_CODONS
    return _find_orfs_python(seq, min_aa, starts)
