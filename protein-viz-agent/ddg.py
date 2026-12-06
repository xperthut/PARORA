# =============================================================================
# Summary   : Mutation ΔΔG from a real force field (S14.4) — FoldX or Rosetta
#             cartesian_ddg, when the user has one installed.
#
#             PARORA's default stability answer is the P11 proxy (ESM-2 score
#             + relative solvent accessibility), which is explicitly not a
#             ΔΔG. This module is the upgrade path: if a licensed FoldX
#             binary or a Rosetta cartesian_ddg build is on this machine, the
#             agent computes a ΔΔG in kcal/mol with it and says which engine
#             produced the number; if not, the proxy answer stands and says
#             so. Nothing here is ever installed automatically — both engines
#             need a licence the user has to accept themselves (FoldX:
#             foldxsuite.crg.eu, academic licence; Rosetta/PyRosetta:
#             rosettacommons.org, free for non-commercial use).
#
#             Discovery: FOLDX_BIN (and FOLDX_ROTABASE for FoldX 4's
#             rotabase.txt), ROSETTA_DDG_BIN, else PATH, else a conda env
#             whose name mentions foldx or rosetta.
#
#             Sign convention, both engines and this module: ΔΔG > 0 =
#             destabilizing (the mutant folds less favourably than the wild
#             type), < 0 = stabilizing. FoldX reports that directly;
#             Rosetta's REF2015 cartesian_ddg score is in Rosetta energy
#             units and is divided by REU_PER_KCAL to read as kcal/mol
#             (Park et al. 2016; Frenz et al. 2020 use the same scaling).
#
#             Both are empirical predictions with published error around
#             1 kcal/mol, correlating ~0.5-0.7 with experiment — better
#             framed as "destabilizing or not" than as a precise number, and
#             app.py says that in the reply.
#
#             No Streamlit import; app.py owns caching.
# =============================================================================

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1

# Rosetta energy units per kcal/mol for REF2015 cartesian_ddg (Park et al.
# 2016, "Simultaneous optimization of biomolecular energy functions on
# features from small molecules and macromolecules"); Frenz et al. 2020 use
# the same factor for cartesian ΔΔG.
REU_PER_KCAL = 2.94
# Published mean absolute error of both engines on ΔΔG benchmarks, kcal/mol.
TYPICAL_ERROR = 1.0
# |ΔΔG| below this is inside the engines' own error: "no clear effect".
NOISE = 0.5
DESTABILIZING = 1.0      # the usual threshold for calling a mutation destabilizing

FOLDX_RUNS = 3           # BuildModel runs averaged; FoldX's own suggestion
ROSETTA_ITERATIONS = 3

CONDA_ROOTS = [
    "/opt/anaconda3/envs", "/opt/miniconda3/envs",
    "/opt/homebrew/Caskroom/miniconda/base/envs",
    os.path.expanduser("~/anaconda3/envs"), os.path.expanduser("~/miniconda3/envs"),
    os.path.expanduser("~/mambaforge/envs"), os.path.expanduser("~/miniforge3/envs"),
]

_ROSETTA_NAMES = ["cartesian_ddg", "cartesian_ddg.default.macosclangrelease",
                  "cartesian_ddg.static.linuxgccrelease",
                  "cartesian_ddg.default.linuxgccrelease",
                  "cartesian_ddg.mpi.linuxgccrelease"]

_cached = {}


def _env_binaries(pattern: str, names: list) -> list:
    """Candidate paths for a binary inside conda envs whose name matches pattern."""
    out = []
    for root in CONDA_ROOTS:
        if not os.path.isdir(root):
            continue
        for env in sorted(os.listdir(root)):
            if re.search(pattern, env, re.I):
                out += [os.path.join(root, env, "bin", n) for n in names]
    return out


# ── FoldX ────────────────────────────────────────────────────────────────────

def find_foldx(force_rescan: bool = False):
    """A working FoldX binary, or None. FoldX prints its banner and exits 0 with no command."""
    if "foldx" in _cached and not force_rescan:
        return _cached["foldx"]
    candidates = [os.getenv("FOLDX_BIN"), shutil.which("foldx"), shutil.which("FoldX")]
    candidates += _env_binaries("foldx", ["foldx", "FoldX"])
    _cached["foldx"] = None
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
            if "foldx" in (r.stdout + r.stderr).lower():
                _cached["foldx"] = exe
                break
        except Exception:
            continue
    return _cached["foldx"]


def _foldx_mutation(chain: str, wt: str, resseq: int, icode: str, mut: str) -> str:
    """FoldX individual_list line: 'HA92I;' — wild type, chain, number, mutant."""
    return f"{wt}{chain}{resseq}{icode}{mut};"


def _parse_foldx_dif(path: Path) -> list:
    """
    ΔΔG per mutant (kcal/mol) from a FoldX Dif_*.fxout file.

    The file is tab-separated with a header block; the data rows start with
    the model file name and the second column is the total energy difference
    (mutant - wild type), which is FoldX's ΔΔG.
    """
    out = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip() or line.startswith(("FoldX", "Pdb", "\t", "*")):
            continue
        fields = line.split("\t")
        if len(fields) < 2 or not fields[0].strip().lower().endswith(".pdb"):
            continue
        try:
            out.append(float(fields[1]))
        except ValueError:
            continue
    return out


def foldx_ddg(pdb_path: str, mutations: list, repair: bool = True,
              runs: int = FOLDX_RUNS, timeout: int = 3600) -> tuple:
    """
    ΔΔG of one or more point mutations with FoldX BuildModel.

    Args:
        pdb_path : Local PDB file.
        mutations: [(chain, wt_one_letter, resseq, icode, mut_one_letter)].
                   Every mutation in one list is applied TOGETHER, as FoldX
                   reads a single individual_list line; call once per
                   mutation for independent estimates.
        repair   : Run RepairPDB first (FoldX's own recommendation — the
                   energies are only comparable on a repaired structure).

    Returns:
        (ok, message, result). result = {ddg, runs: [...], engine, version,
        repaired}.
    """
    exe = find_foldx()
    if exe is None:
        return False, UNAVAILABLE, {}
    if not mutations:
        return False, "No mutation given.", {}
    src = Path(pdb_path)
    if not src.exists():
        return False, f"Structure file not found: {pdb_path}", {}

    with tempfile.TemporaryDirectory(prefix="foldx_") as tmp:
        work = Path(tmp)
        pdb = work / "input.pdb"
        pdb.write_text(src.read_text(errors="replace"))
        rota = os.getenv("FOLDX_ROTABASE")
        if rota and Path(rota).exists():       # FoldX 4 needs it beside the binary
            shutil.copy(rota, work / "rotabase.txt")
        target = pdb.name
        repaired = False
        if repair:
            r = subprocess.run([exe, "--command=RepairPDB", f"--pdb={pdb.name}"],
                               cwd=work, capture_output=True, text=True, timeout=timeout)
            fixed = work / "input_Repair.pdb"
            if fixed.exists():
                target, repaired = fixed.name, True
            elif r.returncode != 0:
                tail = (r.stderr or r.stdout).strip()[-300:]
                return False, f"FoldX RepairPDB failed: {tail}", {}

        (work / "individual_list.txt").write_text(
            ",".join(_foldx_mutation(*m) for m in mutations).replace(";,", ",") + "\n")
        cmd = [exe, "--command=BuildModel", f"--pdb={target}",
               "--mutant-file=individual_list.txt", f"--numberOfRuns={int(runs)}"]
        try:
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"FoldX timed out after {timeout} s.", {}
        difs = sorted(work.glob("Dif_*.fxout"))
        difs = [d for d in difs if not d.name.startswith("._")]      # exFAT sidecars
        if not difs:
            tail = (r.stderr or r.stdout).strip()[-400:]
            return False, f"FoldX BuildModel produced no ΔΔG output (exit {r.returncode}): {tail}", {}
        values = _parse_foldx_dif(difs[0])
        if not values:
            return False, f"Could not read a ΔΔG from {difs[0].name}.", {}
    return True, "", {"ddg": round(sum(values) / len(values), 2),
                      "runs": [round(v, 2) for v in values], "engine": "FoldX",
                      "version": foldx_version(), "repaired": repaired}


def foldx_version() -> str:
    exe = find_foldx()
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
        m = re.search(r"FoldX\s*(?:version)?\s*([\d.]+)", r.stdout + r.stderr, re.I)
        return m.group(1) if m else "installed"
    except Exception:
        return "installed"


# ── Rosetta cartesian_ddg ────────────────────────────────────────────────────

def find_rosetta(force_rescan: bool = False):
    """A working Rosetta cartesian_ddg binary, or None."""
    if "rosetta" in _cached and not force_rescan:
        return _cached["rosetta"]
    candidates = [os.getenv("ROSETTA_DDG_BIN")]
    candidates += [shutil.which(n) for n in _ROSETTA_NAMES]
    home = os.getenv("ROSETTA_HOME") or os.getenv("ROSETTA")
    if home:
        for sub in ("bin", "main/source/bin"):
            candidates += [str(Path(home) / sub / n) for n in _ROSETTA_NAMES]
    candidates += _env_binaries("rosetta", _ROSETTA_NAMES)
    _cached["rosetta"] = None
    for exe in candidates:
        if not exe or not Path(exe).exists() or not os.access(exe, os.X_OK):
            continue
        _cached["rosetta"] = exe
        break
    return _cached["rosetta"]


def _parse_rosetta_ddg(text: str) -> tuple:
    """
    (ddg_kcal, wt_scores, mut_scores) from cartesian_ddg's .ddg output.

    Each line is 'COMPLEX:   Round<N>: WT_: <total> <term> <value> ...' for
    the wild type and 'MUT_<pos><aa>:' for the mutant; the ΔΔG is the mean
    mutant total minus the mean wild-type total, in Rosetta energy units.
    """
    wt, mut = [], []
    for line in text.splitlines():
        m = re.search(r"(WT_|MUT_\S*?):\s+(-?\d+\.\d+)", line)
        if not m:
            continue
        value = float(m.group(2))
        (wt if m.group(1) == "WT_" else mut).append(value)
    if not wt or not mut:
        return None, wt, mut
    reu = sum(mut) / len(mut) - sum(wt) / len(wt)
    return reu / REU_PER_KCAL, wt, mut


def rosetta_ddg(pdb_path: str, mutations: list, iterations: int = ROSETTA_ITERATIONS,
                timeout: int = 14400) -> tuple:
    """
    ΔΔG of point mutations with Rosetta cartesian_ddg (REF2015 cart).

    The structure should already be cartesian-relaxed; this runs the protocol
    on the file as given, which is the usual quick path and is reported as
    such. Mutations are applied together, as in one Rosetta mutfile.

    Returns:
        (ok, message, result). result = {ddg, ddg_reu, wt_scores,
        mut_scores, engine, iterations}.
    """
    exe = find_rosetta()
    if exe is None:
        return False, UNAVAILABLE, {}
    if not mutations:
        return False, "No mutation given.", {}
    src = Path(pdb_path)
    if not src.exists():
        return False, f"Structure file not found: {pdb_path}", {}

    with tempfile.TemporaryDirectory(prefix="rosetta_ddg_") as tmp:
        work = Path(tmp)
        pdb = work / "input.pdb"
        pdb.write_text(src.read_text(errors="replace"))
        # Rosetta's mutfile numbers residues by its own pose numbering, which
        # for a single-chain file read straight from PDB is the residue order.
        lines = [f"total {len(mutations)}", f"{len(mutations)}"]
        for _, wt, resseq, _icode, mut in mutations:
            lines.append(f"{wt} {resseq} {mut}")
        (work / "mut.txt").write_text("\n".join(lines) + "\n")
        cmd = [exe, "-s", pdb.name, "-ddg:mut_file", "mut.txt",
               "-ddg:iterations", str(int(iterations)),
               "-ddg:cartesian", "-ddg:dump_pdbs", "false",
               "-fa_max_dis", "9.0", "-score:weights", "ref2015_cart",
               "-ddg:bbnbrs", "1", "-ignore_unrecognized_res", "-ex1", "-ex2"]
        try:
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, (f"Rosetta cartesian_ddg timed out after {timeout} s — it is a "
                           "minutes-to-hours protocol on a full structure."), {}
        text = r.stdout
        for extra in sorted(work.glob("*.ddg")):
            if not extra.name.startswith("._"):
                text += "\n" + extra.read_text(errors="replace")
        ddg, wt_scores, mut_scores = _parse_rosetta_ddg(text)
        if ddg is None:
            tail = (r.stderr or r.stdout).strip()[-400:]
            return False, (f"Rosetta cartesian_ddg produced no ΔΔG (exit {r.returncode}): "
                           f"{tail}"), {}
    return True, "", {"ddg": round(ddg, 2), "ddg_reu": round(ddg * REU_PER_KCAL, 2),
                      "wt_scores": [round(v, 2) for v in wt_scores],
                      "mut_scores": [round(v, 2) for v in mut_scores],
                      "engine": "Rosetta cartesian_ddg (REF2015 cart)",
                      "iterations": int(iterations)}


# ── Engine choice ────────────────────────────────────────────────────────────

UNAVAILABLE = (
    "No ΔΔG force field is installed, so a real ΔΔG cannot be computed here. Both engines "
    "need a licence you accept yourself, and neither is installed automatically: FoldX "
    "(academic licence, foldxsuite.crg.eu — then set FOLDX_BIN) or Rosetta cartesian_ddg "
    "(free for non-commercial use, rosettacommons.org — then set ROSETTA_DDG_BIN). Without "
    "one, PARORA answers stability questions with its ESM-2 + burial proxy, which is not a "
    "ΔΔG.")


def engines() -> list:
    """Names of the ΔΔG engines available on this machine, preferred first."""
    found = []
    if find_foldx():
        found.append("foldx")
    if find_rosetta():
        found.append("rosetta")
    return found


def available() -> bool:
    return bool(engines())


def compute(pdb_path: str, mutations: list, engine: str = "auto", **kwargs) -> tuple:
    """
    ΔΔG with whichever engine is installed (FoldX first: seconds, not hours).

    Returns:
        (ok, message, result) from the engine that ran.
    """
    engine = (engine or "auto").strip().lower()
    have = engines()
    if not have:
        return False, UNAVAILABLE, {}
    if engine in ("auto", ""):
        engine = have[0]
    if engine not in have:
        return False, (f"{engine} is not installed here. Available: {', '.join(have)}."), {}
    if engine == "foldx":
        return foldx_ddg(pdb_path, mutations, **kwargs)
    return rosetta_ddg(pdb_path, mutations, **kwargs)


def reading(ddg: float) -> str:
    """How to read a ΔΔG, with the engines' own error band in mind."""
    if abs(ddg) < NOISE:
        return ("no clear effect — the value is inside the engines' own error, so this "
                "mutation is predicted neither stabilizing nor destabilizing")
    if ddg >= 2 * DESTABILIZING:
        return "strongly destabilizing predicted"
    if ddg >= DESTABILIZING:
        return "destabilizing predicted"
    if ddg > NOISE:
        return "mildly destabilizing predicted"
    if ddg <= -DESTABILIZING:
        return "stabilizing predicted"
    return "mildly stabilizing predicted"
