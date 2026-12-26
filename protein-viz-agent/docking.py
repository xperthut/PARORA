# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : Ligand docking (S14.2) — AutoDock Vina, run here, not just
#             written as input files.
#
#             Streamlit-side bridge: resolves the ligand to a SMILES string,
#             works out the search box, writes a receptor copy, and drives
#             dock_worker.py in the docking interpreter (vina + meeko + rdkit:
#             VINA_PYTHON, else a conda env whose name mentions vina/adtools).
#             Nothing here imports vina, meeko or rdkit — same split as
#             esm_tools.py / pymol_render.py, so the Streamlit env and the
#             Docker image stay unchanged.
#
#             Vina's score is a scoring-function estimate in kcal/mol, not a
#             measured affinity and not a free energy; app.py says so in every
#             reply. Redocking a ligand the file already holds reports the top
#             pose's RMSD to the crystal pose, which is the one number that
#             tells the user whether docking reproduced a known answer here
#             (benzamidine into 3PTB: 0.41 Å).
#
#             SMILES resolution: an explicit SMILES is used as given; a
#             3-letter PDB component code comes from the local table or the
#             lookup cache, else RCSB; a chemical name goes to PubChem, with
#             the local sources as the offline fallback. Only the identifier
#             leaves the machine — never the structure, never a sequence.
# =============================================================================

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import requests

SCHEMA_VERSION = 1

RESULT_MARKER = "__DOCK_RESULT__"
WORKER = Path(__file__).parent / "dock_worker.py"
DOCK_DIR = Path("./docking")

# Vina's own defaults are exhaustiveness 8 / 9 poses; 16 is the usual choice
# for a real run and still seconds on this hardware.
DEFAULT_EXHAUSTIVENESS = 16
DEFAULT_POSES = 9
# A box much larger than the site wastes the search; much smaller clips the
# ligand. Padding is around the ligand or the pocket's alpha spheres.
BOX_PADDING = 8.0
MIN_BOX = 16.0
MAX_BOX = 40.0
# Vina's own guidance: boxes beyond ~27000 Å³ per run need more exhaustiveness.
GOOD_RMSD = 2.0          # the field's conventional "reproduced the pose" cut-off

CONDA_ROOTS = [
    "/opt/anaconda3/envs", "/opt/miniconda3/envs",
    "/opt/homebrew/Caskroom/miniconda/base/envs",
    os.path.expanduser("~/anaconda3/envs"), os.path.expanduser("~/miniconda3/envs"),
    os.path.expanduser("~/mambaforge/envs"), os.path.expanduser("~/miniforge3/envs"),
]

_WATERS = {"HOH", "WAT", "DOD", "H2O", "SOL"}

_PROBE = "import vina, meeko, rdkit; print('ok')"
_cached = {}


# ── Discovery ────────────────────────────────────────────────────────────────

def find_dock_python(force_rescan: bool = False):
    """An interpreter that can import vina + meeko + rdkit, or None."""
    if "exe" in _cached and not force_rescan:
        return _cached["exe"]
    candidates = [os.getenv("VINA_PYTHON"), sys.executable]
    for root in CONDA_ROOTS:
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                if re.search(r"vina|adtools|autodock|dock", name, re.I):
                    candidates.append(os.path.join(root, name, "bin", "python"))
    _cached["exe"] = None
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe, "-c", _PROBE], capture_output=True, text=True, timeout=120)
        except Exception:
            continue
        if r.returncode == 0 and r.stdout.strip() == "ok":
            _cached["exe"] = exe
            break
    return _cached["exe"]


def available() -> bool:
    return find_dock_python() is not None


UNAVAILABLE = ("Docking unavailable — no Python environment with AutoDock Vina, Meeko and "
               "RDKit was found. Set VINA_PYTHON, or install one: conda create -n vina "
               "-c conda-forge python=3.12 vina meeko rdkit (bash run.sh does this for you).")


def vina_version() -> str:
    exe = find_dock_python()
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, "-c", "import vina; print(vina.__version__)"],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip()
    except Exception:
        return ""


# ── Ligand identity → SMILES ─────────────────────────────────────────────────

_SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\.%*]+$")
# Every atom SMILES may write outside brackets: the organic subset, aromatic
# lower case included. Anything else spelled in letters is a name.
_SMILES_ATOMS = re.compile(r"Cl|Br|[BCNOPSFIbcnops]")


def looks_like_smiles(text: str) -> bool:
    """
    True when the string is a SMILES rather than a name or a PDB code.

    A SMILES needs a structural character, and every letter outside brackets
    must be an organic-subset atom: 'erlotinib' and 'ATP' are names to look
    up, and 'nonexistentmolecule123' is not a molecule just because it has
    letters and digits.
    """
    t = (text or "").strip()
    if len(t) < 2 or not _SMILES_CHARS.match(t):
        return False
    if not re.search(r"[=#\[\]()/\\@+]|\d", t):
        return False
    bare = re.sub(r"\[[^\]]*\]", "", t)          # bracket atoms may be anything
    return not _SMILES_ATOMS.sub("", re.sub(r"[^A-Za-z]", "", bare))


def smiles_from_pdb_code(code: str) -> tuple:
    """(smiles, name) for a 1-3 character PDB chemical component id, from RCSB."""
    code = (code or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,5}", code):
        return "", ""
    try:
        r = requests.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}", timeout=20)
        if r.status_code != 200:
            return "", ""
        d = r.json()
    except Exception:
        return "", ""
    desc = d.get("rcsb_chem_comp_descriptor") or {}
    smiles = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
    return smiles, (d.get("chem_comp") or {}).get("name", "") or code


def smiles_from_name(name: str) -> tuple:
    """(smiles, resolved name) for a chemical name, from PubChem."""
    term = (name or "").strip()
    if not term:
        return "", ""
    # PubChem renamed these properties in 2025: SMILES (was IsomericSMILES)
    # and ConnectivitySMILES (was CanonicalSMILES). Ask for all of them and
    # read whichever the service returns.
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
           + requests.utils.quote(term)
           + "/property/SMILES,ConnectivitySMILES,IsomericSMILES,Title/JSON")
    try:
        r = requests.get(url, timeout=25)
        if r.status_code != 200:
            return "", ""
        props = (r.json().get("PropertyTable") or {}).get("Properties") or []
    except Exception:
        return "", ""
    if not props:
        return "", ""
    p = props[0]
    return (p.get("SMILES") or p.get("IsomericSMILES") or p.get("ConnectivitySMILES") or "",
            p.get("Title") or term)


# ── Offline resolution: built-in table and the lookup cache (A5b) ────────────
#
# A booth with no network could not dock at all: `dock_ligand("BEN")` on a
# loaded 3PTB went to data.rcsb.org and PubChem for the SMILES even though
# BEN's atoms are in the file (A2, 2026-12-26). These two local sources answer
# a *component code* before the network is touched, and every successful
# network lookup is cached for the next one.
#
# The table is RCSB's own `SMILES_stereo` for each demo component, copied
# verbatim on 2026-12-26, so an offline answer is byte-identical to the online
# one and nothing the model sees changes with the network (CLAUDE.md rule 5).
# A chemical *name* still goes to PubChem first, since only PubChem knows what
# a name means; the aliases below are the offline fallback for the demo names.
BUILTIN_LIGAND_SMILES = {
    "BEN": ("[H]/N=C(\\c1ccccc1)/N", "BENZAMIDINE"),
    "ERL": ("CCCC[C@@H]([C@H](O)S(=O)(=O)O)N",
            "(1S,2S)-2-azanyl-1-oxidanyl-hexane-1-sulfonic acid"),
    "AQ4": ("COCCOc1cc2c(cc1OCCOC)ncnc2Nc3cccc(c3)C#C",
            "[6,7-BIS(2-METHOXY-ETHOXY)QUINAZOLINE-4-YL]-(3-ETHYNYLPHENYL)AMINE"),
    "ATP": ("c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@@](=O)(O)O[P@]"
            "(=O)(O)OP(=O)(O)O)O)O)N", "ADENOSINE-5'-TRIPHOSPHATE"),
    "HEM": ("CC1=C(C2=CC3=[N]4C(=CC5=C(C(=C6[N-]5[Fe]47[N-]2C1=CC8=[N]7C(=C6)"
            "C(=C8C=C)C)C)CCC(=O)O)C(=C3C)CCC(=O)O)C=C",
            "PROTOPORPHYRIN IX CONTAINING FE"),
}
BUILTIN_LIGAND_NAMES = {"benzamidine": "BEN", "erlotinib": "AQ4",
                        "tarceva": "AQ4", "atp": "ATP", "heme": "HEM",
                        "haem": "HEM", "adenosine triphosphate": "ATP"}

# Beside the structure cache: both are runtime data for the same molecules,
# both gitignored, both survive a restart.
LIGAND_CACHE = Path("./structures/ligand_smiles.json")


def _ligand_cache() -> dict:
    """Past successful lookups, keyed by the query as asked (upper case)."""
    try:
        data = json.loads(LIGAND_CACHE.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def cache_ligand(query: str, smiles: str, name: str, source: str) -> None:
    """Remember one resolution, so the next one needs no network."""
    key = (query or "").strip().upper()
    if not key or not smiles:
        return
    data = _ligand_cache()
    data[key] = {"smiles": smiles, "name": name, "source": source}
    try:
        LIGAND_CACHE.parent.mkdir(parents=True, exist_ok=True)
        LIGAND_CACHE.write_text(json.dumps(data, indent=1, sort_keys=True))
    except Exception:
        pass                                  # a cache miss is not an error


def ligand_offline(query: str) -> tuple:
    """
    (smiles, name, source) from the cache or the built-in table, else ("","","").

    The cache is checked first: it holds exactly what the service returned for
    this query, while the table holds only the demo components.
    """
    key = (query or "").strip().upper()
    hit = _ligand_cache().get(key)
    if hit and hit.get("smiles"):
        return hit["smiles"], hit.get("name", ""), hit.get("source") or "pdb"
    if key in BUILTIN_LIGAND_SMILES:
        smiles, name = BUILTIN_LIGAND_SMILES[key]
        return smiles, name, "pdb"
    code = BUILTIN_LIGAND_NAMES.get(key.lower())
    if code:
        smiles, name = BUILTIN_LIGAND_SMILES[code]
        return smiles, name, "pdb"
    return "", "", ""


def resolve_ligand(text: str) -> dict:
    """
    Work out what to dock from whatever the user said.

    A component code is answered from the local table or the lookup cache
    before the network, so a booth with no wifi still docks the ligand that is
    already in the file; a name goes to PubChem first and falls back to the
    local sources only when the lookup fails.

    Returns:
        {smiles, name, source, query}; smiles is "" when nothing resolved.
        source: "given" (a SMILES), "pdb" (RCSB component), "pubchem".
    """
    q = (text or "").strip()
    if not q:
        return {"smiles": "", "name": "", "source": "", "query": q}
    if looks_like_smiles(q) and not re.fullmatch(r"[A-Z0-9]{1,3}", q.upper()):
        return {"smiles": q, "name": "", "source": "given", "query": q}
    if re.fullmatch(r"[A-Za-z0-9]{1,3}", q):
        smiles, name, source = ligand_offline(q)
        if smiles:
            return {"smiles": smiles, "name": name, "source": source, "query": q}
        smiles, name = smiles_from_pdb_code(q)
        if smiles:
            cache_ligand(q, smiles, name, "pdb")
            return {"smiles": smiles, "name": name, "source": "pdb", "query": q}
    smiles, name = smiles_from_name(q)
    if smiles:
        cache_ligand(q, smiles, name, "pubchem")
        return {"smiles": smiles, "name": name, "source": "pubchem", "query": q}
    smiles, name = smiles_from_pdb_code(q)
    if smiles:
        cache_ligand(q, smiles, name, "pdb")
        return {"smiles": smiles, "name": name, "source": "pdb", "query": q}
    smiles, name, source = ligand_offline(q)
    if smiles:
        return {"smiles": smiles, "name": name, "source": source, "query": q}
    return {"smiles": "", "name": "", "source": "", "query": q}


# ── Receptor and box ─────────────────────────────────────────────────────────

def split_receptor(pdb_path: str, keep_hetero: list, drop_resname: str = "") -> tuple:
    """
    (receptor_lines, crystal_lines) for the first model.

    receptor: protein ATOM records, plus any hetero group named in
    keep_hetero (a cofactor or metal the user wants kept as part of the
    site). crystal: the records of drop_resname, so a redock can be scored
    against the deposited pose. Water and hydrogens never enter either.
    """
    keep = {k.strip().upper() for k in keep_hetero or []}
    drop = (drop_resname or "").strip().upper()
    receptor, crystal = [], []
    with open(pdb_path, errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line[16] not in " A1":
                continue
            el = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if el in ("H", "D"):
                continue
            resname = line[17:20].strip().upper()
            if resname in _WATERS:
                continue
            if resname == drop:
                crystal.append(line)
                continue
            if line.startswith("ATOM  ") or resname in keep:
                receptor.append(line)
    return receptor, crystal


def _bounds(lines: list) -> tuple:
    xyz = []
    for line in lines:
        try:
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    if not xyz:
        return None, None
    lo = [min(p[i] for p in xyz) for i in range(3)]
    hi = [max(p[i] for p in xyz) for i in range(3)]
    return lo, hi


def box_around(lines: list, padding: float = BOX_PADDING) -> tuple:
    """(center, size) of a padded box enclosing these atoms, clamped to MIN/MAX_BOX."""
    lo, hi = _bounds(lines)
    if lo is None:
        return None, None
    center = [round((lo[i] + hi[i]) / 2, 2) for i in range(3)]
    size = [round(min(MAX_BOX, max(MIN_BOX, hi[i] - lo[i] + 2 * padding)), 1) for i in range(3)]
    return center, size


def box_from_points(points: list, padding: float = BOX_PADDING) -> tuple:
    """(center, size) around explicit coordinates — a pocket's alpha-sphere centres."""
    if not points:
        return None, None
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    center = [round((lo[i] + hi[i]) / 2, 2) for i in range(3)]
    size = [round(min(MAX_BOX, max(MIN_BOX, hi[i] - lo[i] + 2 * padding)), 1) for i in range(3)]
    return center, size


# ── Running ──────────────────────────────────────────────────────────────────

def run_docking(receptor_lines: list, smiles: str, center: list, size: list, out_dir: Path,
                crystal_lines: list = None, resname: str = "LIG",
                exhaustiveness: int = DEFAULT_EXHAUSTIVENESS, n_poses: int = DEFAULT_POSES,
                seed: int = 42, timeout: int = 1800) -> tuple:
    """
    Dock one ligand into one box.

    Returns:
        (ok, message, result). result carries poses
        [{pose, score, inter, intra, crystal_rmsd}], deleted_residues,
        ligand_heavy_atoms, rotatable_bonds and files {complex, poses_sdf,
        poses_pdbqt, receptor_pdbqt, ligand_pdbqt}.
    """
    exe = find_dock_python()
    if exe is None:
        return False, UNAVAILABLE, {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = out_dir / "receptor.pdb"
    rec.write_text("".join(receptor_lines) + "END\n")
    job = {"receptor_pdb": str(rec), "smiles": smiles, "center": list(center),
           "size": list(size), "out_dir": str(out_dir), "resname": resname,
           "exhaustiveness": int(exhaustiveness), "n_poses": int(n_poses), "seed": int(seed)}
    if crystal_lines:
        crystal = out_dir / "crystal_ligand.pdb"
        crystal.write_text("".join(crystal_lines) + "END\n")
        job["crystal_ligand_pdb"] = str(crystal)
    try:
        proc = subprocess.run([exe, str(WORKER)], input=json.dumps(job), capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"Docking timed out after {timeout} s.", {}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                res = json.loads(line[len(RESULT_MARKER):])
            except ValueError:
                break
            if not res.get("ok"):
                return False, f"Docking failed: {res.get('error', 'unknown error')}", {}
            return True, "", res
    tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-4:])
    return False, f"Docking produced no result (exit {proc.returncode}). {tail}", {}
