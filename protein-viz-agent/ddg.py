# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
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
#             whose name mentions foldx or rosetta. A FoldX whose licence has
#             expired is passed over as if it were not installed, since it
#             runs and exits 0 but computes nothing: see find_foldx.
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

import hashlib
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

# RepairPDB dominates the cost of a FoldX run and depends only on the input
# structure, not on the mutation: 4HHB took 167 s per mutation, ~160 s of it
# repair, while crambin took 7 s. The repaired file is therefore kept outside
# the per-run temp dir and reused for every later mutation of the same file.
# gitignored (it is derived FoldX output, and the licence forbids
# redistributing anything of FoldX's anyway).
REPAIR_CACHE = Path("./foldx_repaired")

CONDA_ROOTS = [
    "/opt/anaconda3/envs", "/opt/miniconda3/envs",
    "/opt/homebrew/Caskroom/miniconda/base/envs",
    os.path.expanduser("~/anaconda3/envs"), os.path.expanduser("~/miniconda3/envs"),
    os.path.expanduser("~/mambaforge/envs"), os.path.expanduser("~/miniforge3/envs"),
]

_ROSETTA_NAMES = ["cartesian_ddg",
                  # The official 3.15 binary bundles ship `static` builds:
                  # the m1/Mac bundle's bin/ holds only
                  # cartesian_ddg.static.macosclangrelease (a symlink into
                  # source/build/...), never a `default` one.
                  "cartesian_ddg.static.macosclangrelease",
                  "cartesian_ddg.default.macosclangrelease",
                  "cartesian_ddg.static.linuxgccrelease",
                  "cartesian_ddg.default.linuxgccrelease",
                  "cartesian_ddg.mpi.linuxgccrelease"]

# A licensed engine the user unpacked beside the repo. run.sh and
# discover_tools.sh look here too, but these finders must as well: without
# them `streamlit run app.py` by hand (no launcher, so no exported env var)
# reported both engines missing while run.sh found them. FoldX/ and Rosetta/
# are gitignored, so this only ever finds what this one user put there — it
# installs and downloads nothing, which is the whole point of the licensed
# backends.
REPO_ROOT = Path(__file__).resolve().parent.parent

_cached = {}


def _repo_binaries(folder: str, patterns: list, depth: int = 6) -> list:
    """Executables matching any glob under a gitignored folder beside the repo."""
    base = REPO_ROOT / folder
    if not base.is_dir():
        return []
    out = []
    for pattern in patterns:
        for d in range(1, depth + 1):
            for hit in base.glob("/".join(["*"] * (d - 1) + [pattern])):
                # exFAT/SMB AppleDouble sidecars are not binaries (CLAUDE.md).
                if not hit.name.startswith("._") and os.access(hit, os.X_OK):
                    out.append(str(hit))
    return sorted(set(out))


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

# The FoldX academic licence is time-limited and the expiry is compiled into
# the binary: past its date the executable still runs, still prints its own
# name, and still exits 0 — it just refuses to compute anything. The banner
# test below therefore used to accept an expired binary, `engines()` reported
# FoldX present, and every ΔΔG died several minutes later inside BuildModel
# with "produced no ΔΔG output", which tells the user nothing about the real
# cause and, when Rosetta was also installed, skipped the engine that would
# have worked. A binary that says it has expired is not a working binary, so
# it is passed over here and reported as unavailable, which is what a missing
# optional backend must do (CLAUDE.md rule 7).
_FOLDX_EXPIRED = re.compile(
    r"time\s+has\s+expired|licen[cs]e\s+(?:has\s+)?expired|expired\s+licen[cs]e", re.I)
# "Your foldX time has expired on 2026-Dec-31" — the date is worth quoting back.
_FOLDX_EXPIRY_DATE = re.compile(r"expired\s+on\s+([0-9A-Za-z][-0-9A-Za-z]{4,20})", re.I)


def _expiry_note(exe: str, output: str) -> str:
    """Why an installed-but-expired FoldX was passed over, for the user to act on."""
    m = _FOLDX_EXPIRY_DATE.search(output)
    when = f" on {m.group(1)}" if m else ""
    return (f"A FoldX binary is installed at {exe}, but it reports that its licence "
            f"expired{when}, so it can no longer compute. FoldX licences are dated: sign in "
            "to the same academic account at foldxsuite.crg.eu, download the current build, "
            "and unpack it beside the old one — PARORA picks up the newer binary by itself.")


def find_foldx(force_rescan: bool = False):
    """A working FoldX binary, or None. FoldX prints its banner and exits 0 with no command."""
    if "foldx" in _cached and not force_rescan:
        return _cached["foldx"]
    candidates = [os.getenv("FOLDX_BIN"), shutil.which("foldx"), shutil.which("FoldX")]
    candidates += _env_binaries("foldx", ["foldx", "FoldX"])
    candidates += _repo_binaries("FoldX", ["foldx[0-9]*", "foldx", "FoldX"], depth=3)
    _cached["foldx"] = None
    _cached["foldx_expired"] = ""
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
            out = r.stdout + r.stderr
            if "foldx" not in out.lower():
                continue
            if _FOLDX_EXPIRED.search(out):
                # Keep looking: a current build may be unpacked beside the old one.
                if not _cached["foldx_expired"]:
                    _cached["foldx_expired"] = _expiry_note(exe, out)
                continue
            _cached["foldx"] = exe
            break
        except Exception:
            continue
    if _cached["foldx"]:
        _cached["foldx_expired"] = ""
    return _cached["foldx"]


def foldx_expired() -> str:
    """An installed FoldX's expiry message, or "" — empty once a current one is found."""
    if "foldx" not in _cached:
        find_foldx()
    return _cached.get("foldx_expired", "")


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


def _repair_key(src: Path, version: str) -> str:
    """
    Cache identity of a repaired structure: which file, as it is now, repaired
    by which FoldX. mtime + size mean an edited or re-prepared structure
    (prepare.py rewrites the records in place) is repaired again rather than
    scored against a stale repair.
    """
    st = src.stat()
    stamp = f"{src.resolve()}|{int(st.st_mtime)}|{st.st_size}|{version}"
    return hashlib.sha1(stamp.encode()).hexdigest()[:16]


def repair_structure(pdb_path: str, timeout: int = 3600,
                     cache_dir: Path = None) -> tuple:
    """
    FoldX RepairPDB output for a structure, from cache when it is already there.

    Returns (ok, message, path, cached). `cached` is True when no FoldX call
    was needed — app.py reports that, since the first repair of a multi-chain
    structure costs minutes and every later mutation of it costs seconds.
    """
    exe = find_foldx()
    if exe is None:
        return False, unavailable_message(), None, False
    src = Path(pdb_path)
    if not src.exists():
        return False, f"Structure file not found: {pdb_path}", None, False

    cache = Path(cache_dir) if cache_dir else REPAIR_CACHE
    key = _repair_key(src, foldx_version() or "unknown")
    out = cache / f"{src.stem}_{key}_Repair.pdb"
    if out.exists() and out.stat().st_size > 0:
        return True, "", out, True

    with tempfile.TemporaryDirectory(prefix="foldx_repair_") as tmp:
        work = Path(tmp)
        pdb = work / "input.pdb"
        pdb.write_text(src.read_text(errors="replace"))
        _copy_rotabase(work)
        try:
            r = subprocess.run([exe, "--command=RepairPDB", f"--pdb={pdb.name}"],
                               cwd=work, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"FoldX RepairPDB timed out after {timeout} s.", None, False
        fixed = work / "input_Repair.pdb"
        if not fixed.exists():
            tail = (r.stderr or r.stdout).strip()[-300:]
            return False, f"FoldX RepairPDB failed: {tail}", None, False
        try:
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copy(fixed, out)
        except OSError as exc:        # read-only volume: use it once, uncached
            return True, f"(repair not cached: {exc})", fixed, False
    return True, "", out, False


def _copy_rotabase(work: Path) -> None:
    """FoldX 4 needs rotabase.txt beside the structure; FoldX 5 embeds it."""
    rota = os.getenv("FOLDX_ROTABASE")
    if rota and Path(rota).exists():
        shutil.copy(rota, work / "rotabase.txt")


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
                   Cached per structure by `repair_structure`, so only the
                   first mutation of a file pays for it.

    Returns:
        (ok, message, result). result = {ddg, runs: [...], engine, version,
        repaired, repair_cached}.
    """
    exe = find_foldx()
    if exe is None:
        return False, unavailable_message(), {}
    if not mutations:
        return False, "No mutation given.", {}
    src = Path(pdb_path)
    if not src.exists():
        return False, f"Structure file not found: {pdb_path}", {}

    repaired = False
    repair_cached = False
    source = src
    if repair:
        ok, msg, fixed, repair_cached = repair_structure(str(src), timeout=timeout)
        if not ok:
            return False, msg, {}
        source, repaired = fixed, True

    with tempfile.TemporaryDirectory(prefix="foldx_") as tmp:
        work = Path(tmp)
        # BuildModel writes its output beside the structure it reads, so the
        # cached repair is copied in rather than mutated in place.
        pdb = work / "input.pdb"
        pdb.write_text(source.read_text(errors="replace"))
        _copy_rotabase(work)
        target = pdb.name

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
                      "version": foldx_version(), "repaired": repaired,
                      "repair_cached": repair_cached}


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
    candidates += _repo_binaries("Rosetta", ["cartesian_ddg*"])
    _cached["rosetta"] = None
    for exe in candidates:
        if not exe or not Path(exe).exists() or not os.access(exe, os.X_OK):
            continue
        _cached["rosetta"] = exe
        break
    return _cached["rosetta"]


def rosetta_database(exe: str = None) -> str:
    """
    Rosetta's `database/` directory, or "" if it cannot be found.

    A Rosetta binary run from outside its own tree does not always locate the
    database on its own, and every protocol dies without it, so it is passed
    explicitly when found. ROSETTA3_DB wins; otherwise the bundle layout is
    walked up from the executable — bin/ is a symlink farm into
    source/build/..., so the real path is resolved first and both
    `<...>/main/database` and `<...>/database` are tried.
    """
    env = os.getenv("ROSETTA3_DB") or os.getenv("ROSETTA_DB")
    if env and Path(env).is_dir():
        return env
    exe = exe or find_rosetta()
    if not exe:
        return ""
    for start in {Path(exe).resolve(), Path(exe).absolute()}:
        for parent in start.parents:
            for cand in (parent / "main" / "database", parent / "database"):
                if (cand / "chemical").is_dir():
                    return str(cand)
    return ""


def _parse_rosetta_ddg(text: str) -> tuple:
    """
    (ddg_kcal, wt_scores, mut_scores) from cartesian_ddg's .ddg output.

    Each line of the .ddg file is
    'COMPLEX:   Round1: WT:   -76.255  fa_atr: ... cart_bonded: 51.385' for
    the wild type and the same with 'MUT_2ALA:' for the mutant (one pair per
    round). The ΔΔG is the mean mutant total minus the mean wild-type total,
    in Rosetta energy units.

    The label is 'WT:', not 'WT_:' — checked against real cartesian_ddg
    3.15 output (2026-12-06); an earlier regex demanding the underscore
    matched nothing at all and the tool reported "produced no ΔΔG".
    """
    wt, mut = [], []
    for line in text.splitlines():
        m = re.search(r"\b(WT|MUT_\S*?):\s+(-?\d+\.\d+)", line)
        if not m:
            continue
        value = float(m.group(2))
        (wt if m.group(1) == "WT" else mut).append(value)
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
        return False, unavailable_message(), {}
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
        db = rosetta_database(exe)
        if db:
            cmd += ["-database", db]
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


def unavailable_message() -> str:
    """
    UNAVAILABLE, plus why an installed FoldX was passed over when one was.

    The base text is left byte-identical in the ordinary case: it reaches the
    model as a tool result, and a changed wording there moves eval cases that
    have nothing to do with ΔΔG (CLAUDE.md rule 5).
    """
    note = foldx_expired()
    return f"{UNAVAILABLE} {note}" if note else UNAVAILABLE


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
        return False, unavailable_message(), {}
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
