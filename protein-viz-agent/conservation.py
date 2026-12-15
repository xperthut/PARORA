# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : Per-residue evolutionary conservation (S14.1).
#
#             MMseqs2 (Steinegger & Söding 2017) searches a chain's sequence
#             against a local protein database (UniProtKB/Swiss-Prot by
#             default, ~1 GB on disk); the hits are stacked into a
#             query-anchored alignment and every query position is scored by
#             Jensen-Shannon divergence against a BLOSUM62 background (Capra &
#             Singh 2007, "Predicting functionally important residues from
#             sequence conservation"): sequence-weighted (Henikoff & Henikoff
#             1994), penalised by the column's gap fraction, 0 = no more
#             conserved than background, 1 = invariant.
#
#             Grades 1-9 are ranks within the chain (equal-count bins, 9 = the
#             most conserved ninth), the colouring convention ConSurf made
#             familiar — relative to this chain, not an absolute threshold.
#             Positions the homologs barely cover get no grade.
#
#             Optional external binary, discovered at runtime and reported
#             "unavailable" when missing — same pattern as fpocket / Foldseek:
#             MMSEQS_BIN env var, else PATH, else a conda env whose name
#             mentions mmseqs. Database: MMSEQS_DB, else
#             protein-viz-agent/mmseqs_db/swissprot. Runs locally; the
#             sequence never leaves the machine.
#
#             No Streamlit import, so it is testable standalone; app.py owns
#             the @st.cache_data wrapping.
# =============================================================================

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1

APP_DIR = Path(__file__).parent
DEFAULT_DB = APP_DIR / "mmseqs_db" / "swissprot"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# BLOSUM62 background amino-acid frequencies, as in Capra & Singh's score_conservation.py.
_BG = {"A": 0.078, "R": 0.051, "N": 0.041, "D": 0.052, "C": 0.024, "Q": 0.034,
       "E": 0.059, "G": 0.083, "H": 0.025, "I": 0.062, "L": 0.092, "K": 0.056,
       "M": 0.024, "F": 0.044, "P": 0.043, "S": 0.059, "T": 0.055, "W": 0.014,
       "Y": 0.034, "V": 0.072}
_BG_SUM = sum(_BG.values())
BACKGROUND = {a: _BG[a] / _BG_SUM for a in AMINO_ACIDS}
PSEUDOCOUNT = 1e-6

EVALUE = 1e-3          # hits weaker than this are not homologs worth counting
MIN_ALN = 30           # aligned residues; shorter local hits are motif noise
MAX_HITS = 500         # strongest hits kept for the alignment
LOW_DEPTH = 30         # fewer homologs than this → LOW CONFIDENCE
# A position covered by fewer homologs than this gets no grade (ConSurf's
# "insufficient data"): a column of three residues is not a conservation score.
MIN_COVER = 5
MIN_COVER_FRACTION = 0.2

CONDA_ROOTS = [
    "/opt/anaconda3/envs", "/opt/miniconda3/envs",
    "/opt/homebrew/Caskroom/miniconda/base/envs",
    os.path.expanduser("~/anaconda3/envs"), os.path.expanduser("~/miniconda3/envs"),
    os.path.expanduser("~/mambaforge/envs"), os.path.expanduser("~/miniforge3/envs"),
]

# ConSurf's nine-grade palette: 1 variable (turquoise) … 5 average (white) … 9 conserved (maroon).
GRADE_COLORS = {1: "#10C8D1", 2: "#8CFFFF", 3: "#D7FFFF", 4: "#EAFFFF", 5: "#FFFFFF",
                6: "#FCEDF4", 7: "#FAC9DE", 8: "#F07DAB", 9: "#A02560"}


# ── Discovery ────────────────────────────────────────────────────────────────

_cached_bin = None


def find_mmseqs(force_rescan: bool = False):
    """A working `mmseqs` binary: MMSEQS_BIN, PATH, then a conda env named *mmseqs*."""
    global _cached_bin
    if _cached_bin and not force_rescan:
        return _cached_bin
    candidates = [os.getenv("MMSEQS_BIN"), shutil.which("mmseqs")]
    for root in CONDA_ROOTS:
        if os.path.isdir(root):
            candidates += [os.path.join(root, n, "bin", "mmseqs")
                           for n in sorted(os.listdir(root)) if "mmseqs" in n.lower()]
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and r.stdout.strip():
                _cached_bin = exe
                return exe
        except Exception:
            continue
    return None


def database_path() -> Path:
    return Path(os.getenv("MMSEQS_DB") or DEFAULT_DB)


def database_name() -> str:
    """'UniProtKB/Swiss-Prot release 2026_04' from the .source/.version files `mmseqs databases` writes."""
    db = database_path()
    src = Path(f"{db}.source")
    ver = Path(f"{db}.version")
    source = src.read_text(errors="replace") if src.exists() else ""
    version = ver.read_text(errors="replace") if ver.exists() else ""
    if "sprot" in source or "Swiss-Prot" in version:
        m = re.search(r"Swiss-Prot Release (\S+)", version)
        return "UniProtKB/Swiss-Prot" + (f" release {m.group(1)}" if m else "")
    if "uniref" in source.lower():
        m = re.search(r"(UniRef\d+)", source, re.I)
        return m.group(1) if m else "UniRef"
    return db.name


def available() -> bool:
    return find_mmseqs() is not None and Path(f"{database_path()}.dbtype").exists()


def unavailable_reason() -> str:
    if find_mmseqs() is None:
        return ("Conservation scoring unavailable — MMseqs2 is not installed. Set MMSEQS_BIN, "
                "or install it: conda create -n mmseqs2 -c conda-forge -c bioconda mmseqs2 "
                "(bash run.sh does this for you).")
    return (f"Conservation scoring unavailable — no MMseqs2 sequence database at "
            f"{database_path()}. Create it once (~90 MB download, ~1 GB on disk): "
            f"mmseqs databases UniProtKB/Swiss-Prot {database_path()} /tmp/mm "
            "(bash run.sh does this for you), or set MMSEQS_DB.")


# ── Alignment ────────────────────────────────────────────────────────────────

def _search(exe: str, sequence: str, timeout: int) -> list:
    """MMseqs2 hits for one sequence: [{target, header, fident, evalue, qstart, qaln, taln}]."""
    cols = "target,theader,fident,evalue,qstart,qend,alnlen,qaln,taln"
    with tempfile.TemporaryDirectory(prefix="mmseqs_") as tmp:
        q = Path(tmp) / "query.fasta"
        q.write_text(">query\n" + sequence + "\n")
        out = Path(tmp) / "hits.m8"
        cmd = [exe, "easy-search", str(q), str(database_path()), str(out), str(Path(tmp) / "tmp"),
               "-s", "7.5", "-e", str(EVALUE), "--max-seqs", "2000",
               "--format-output", cols, "--threads", str(max(1, (os.cpu_count() or 2) - 1)),
               "-v", "1"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not out.exists():
            tail = (r.stderr or r.stdout).strip()[-300:]
            raise RuntimeError(f"mmseqs exited {r.returncode}: {tail}")
        hits = []
        for line in out.read_text(errors="replace").splitlines():
            f = line.split("\t")
            if len(f) != 9:
                continue
            try:
                hits.append({"target": f[0], "header": f[1], "fident": float(f[2]),
                             "evalue": float(f[3]), "qstart": int(f[4]), "alnlen": int(f[6]),
                             "qaln": f[7], "taln": f[8]})
            except ValueError:
                continue
    hits.sort(key=lambda h: h["evalue"])
    return [h for h in hits if h["alnlen"] >= MIN_ALN][:MAX_HITS]


def _rows(hits: list, n: int) -> list:
    """Query-anchored alignment rows: one length-n string per hit, '-' where it does not align."""
    rows = []
    for h in hits:
        row = ["-"] * n
        qi = h["qstart"] - 1
        for qc, tc in zip(h["qaln"], h["taln"]):
            if qc == "-":            # insertion in the hit: no query column for it
                continue
            if 0 <= qi < n:
                row[qi] = tc.upper() if tc.upper() in AMINO_ACIDS else "-"
            qi += 1
        rows.append(row)
    return rows


def _henikoff(rows: list, n: int) -> list:
    """Position-based sequence weights (Henikoff & Henikoff 1994), summing to 1."""
    w = [0.0] * len(rows)
    for i in range(n):
        counts = {}
        for r in rows:
            counts[r[i]] = counts.get(r[i], 0) + 1
        k = len(counts)
        for j, r in enumerate(rows):
            w[j] += 1.0 / (k * counts[r[i]])
    total = sum(w) or 1.0
    return [x / total for x in w]


def _jsd(column: list, weights: list) -> float:
    """Capra & Singh 2007 Jensen-Shannon divergence vs BLOSUM62 background, gap-penalised."""
    freq = {a: PSEUDOCOUNT for a in AMINO_ACIDS}
    gap_w = 0.0
    for c, w in zip(column, weights):
        if c in freq:
            freq[c] += w
        else:
            gap_w += w
    total = sum(freq.values())
    p = {a: freq[a] / total for a in AMINO_ACIDS}
    m = {a: 0.5 * (p[a] + BACKGROUND[a]) for a in AMINO_ACIDS}
    d = 0.0
    for a in AMINO_ACIDS:
        if p[a] > 0:
            d += 0.5 * p[a] * math.log2(p[a] / m[a])
        d += 0.5 * BACKGROUND[a] * math.log2(BACKGROUND[a] / m[a])
    total_w = sum(weights) or 1.0
    return max(0.0, d) * (1.0 - gap_w / total_w)


def score_sequence(sequence: str, timeout: int = 600) -> tuple:
    """
    Conservation of every position of one protein sequence.

    Args:
        sequence: One-letter sequence; 'X' for unknown/unobserved positions.
        timeout : Seconds before MMseqs2 is killed.

    Returns:
        (ok, message, result). result = {scores: [float|None], grades:
        [int|None], covered: [int], residues: [query letter], n_hits,
        top_hits: [{target, name, identity, evalue}], database, low_depth}.
        scores/grades are None where the homologs cover too little.
    """
    exe = find_mmseqs()
    if exe is None or not available():
        return False, unavailable_reason(), {}
    seq = "".join(c if c.upper() in AMINO_ACIDS else "X" for c in sequence.upper())
    if len(seq.replace("X", "")) < 20:
        return False, "Sequence too short for a conservation search (fewer than 20 residues).", {}
    try:
        hits = _search(exe, seq, timeout)
    except subprocess.TimeoutExpired:
        return False, f"MMseqs2 search timed out after {timeout} s.", {}
    except Exception as e:
        return False, f"MMseqs2 search failed: {e}", {}

    n = len(seq)
    rows = _rows(hits, n)
    # The query is a row of its own (as in any MSA it seeds): an exact
    # Swiss-Prot entry for it is then just one more weighted sequence.
    rows.insert(0, list(seq.replace("X", "-")))
    weights = _henikoff(rows, n)
    need = max(MIN_COVER, int(MIN_COVER_FRACTION * len(hits)))
    scores, covered = [], []
    for i in range(n):
        col = [r[i] for r in rows]
        cov = sum(1 for c in col[1:] if c != "-")
        covered.append(cov)
        scores.append(None if seq[i] == "X" or cov < need else round(_jsd(col, weights), 4))

    graded = sorted(s for s in scores if s is not None)
    grades = []
    for s in scores:
        if s is None or not graded:
            grades.append(None)
            continue
        # Rank of s among the chain's scores → equal-count ninths.
        below = sum(1 for g in graded if g < s)
        grades.append(min(9, 1 + int(9 * below / len(graded))))

    top = [{"target": h["target"], "name": _protein_name(h["header"]),
            "identity": round(h["fident"], 2), "evalue": h["evalue"]} for h in hits[:5]]
    return True, "", {"scores": scores, "grades": grades, "covered": covered,
                      "residues": list(seq), "n_hits": len(hits), "top_hits": top,
                      "database": database_name(), "low_depth": len(hits) < LOW_DEPTH}


def _protein_name(header: str) -> str:
    """'sp|P68871|HBB_HUMAN Hemoglobin subunit beta OS=Homo sapiens ...' → 'Hemoglobin subunit beta (Homo sapiens)'."""
    parts = header.split(" ", 1)
    if len(parts) < 2:
        return header
    text = parts[1]
    name, _, rest = text.partition(" OS=")
    org = rest.split(" OX=")[0].strip() if rest else ""
    return f"{name.strip()} ({org})" if org else name.strip()
