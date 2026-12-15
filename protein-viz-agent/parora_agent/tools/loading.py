# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Downloading and loading structures, clearing/replacing the scene.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.jobs import *  # noqa: F401,F403


DEFAULT_REPS = [
    {"type": "cartoon", "selection": "protein", "color": "residueindex",
     "transparency": 0.0, "sid": None},
]


def download_pdb(pdb_id: str):
    """
    Fetch a PDB entry into STRUCTURES_DIR, reusing the cached copy if present.

    Returns:
        (Path, None) on success, or (None, error message).
    """
    pdb_id = pdb_id.upper().strip()
    dest = STRUCTURES_DIR / f"{pdb_id}.pdb"
    if dest.exists() and dest.stat().st_size > 0:
        return dest, None
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest, None
    except Exception as e:
        return None, f"Error downloading {pdb_id}: {e}"


def download_alphafold(accession: str):
    """
    Fetch the AlphaFold DB predicted model for a UniProt accession into
    STRUCTURES_DIR, reusing the cached copy if present.

    Fallback path for `tool_load_protein` when a protein has no experimental
    PDB deposition at all — most of UniProt does not. AlphaFold DB covers
    essentially every UniProt accession with a per-residue confidence
    (pLDDT) model, so this is the difference between "no structure" and a
    usable one for the majority of proteins someone might name.

    Returns:
        (Path, None) on success, or (None, error message).
    """
    accession = accession.upper().strip()
    dest = STRUCTURES_DIR / f"AF_{accession}.pdb"
    if dest.exists() and dest.stat().st_size > 0:
        return dest, None
    try:
        r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{accession}",
                         timeout=30)
        r.raise_for_status()
        hits = r.json()
        if not hits:
            return None, f"AlphaFold DB has no predicted model for {accession}."
        pdb_url = hits[0].get("pdbUrl")
        if not pdb_url:
            return None, f"AlphaFold DB entry for {accession} has no PDB file."
        r2 = requests.get(pdb_url, timeout=30)
        r2.raise_for_status()
        dest.write_bytes(r2.content)
        return dest, None
    except Exception as e:
        return None, f"Error downloading the AlphaFold model for {accession}: {e}"


def _recolor_for_comparison() -> str:
    """
    Switch a default rainbow cartoon to per-structure colouring.

    Called when a second structure joins the scene. Two structures both drawn
    rainbow-by-residue are impossible to tell apart, which is the opposite of
    what someone loading a second structure wants; colouring by structure makes
    the comparison readable immediately. Only the untouched default layer is
    rewritten, so a deliberately chosen colour scheme is never overridden.
    """
    changed = False
    for rep in state.representations:
        if (rep.get("color") == "residueindex" and rep.get("sid") in (None, "", "*")
                and rep.get("selection") in ("protein", "polymer", "all")):
            rep["color"] = BY_STRUCTURE
            changed = True
    return " Cartoons are now coloured by structure so the two can be told apart." \
        if changed else ""


def clear_scene() -> None:
    """
    Unload everything: structures, selections, layers, measurements, fits.

    Only ever reached from an explicit user action — the "Replace" button, the
    "Clear scene" button, or asking for it in words. Loading a structure never
    calls this.
    """
    reset_structures()
    forget_focus_structures()
    state.selections = {}
    state.representations = [dict(r, id=uuid.uuid4().hex[:8])
                                        for r in DEFAULT_REPS]
    state.camera_target = None
    state.superpose_msg = None
    state.measurements = []
    state.interactions = []
    state.annotations = []


def tool_fetch_structure(pdb_id: str) -> ToolResult:
    """
    Load a PDB structure from RCSB, keeping whatever is already in the scene.

    Loading is additive. Throwing away work the user has already done —
    selections, styling, superpositions, measurements — because they named a
    second structure is never what they meant, so nothing here clears the
    scene; that takes an explicit "Replace" or "Clear scene".

    Args:
        pdb_id: 4-character PDB accession code (case-insensitive).

    Returns:
        Confirmation string, or an error message.
    """
    return tool_add_structure(pdb_id)


def tool_replace_scene(pdb_id: str) -> ToolResult:
    """
    Unload everything and load one structure in its place.

    Args:
        pdb_id: 4-character PDB accession code.

    Returns:
        Confirmation string, or an error message.
    """
    pdb_id = pdb_id.upper().strip()
    dest, err = download_pdb(pdb_id)
    if err:
        return _fail(err, {"pdb_id": pdb_id})
    clear_scene()
    register_structure(pdb_id, dest, source="rcsb")
    return _ok(f"Cleared the scene and loaded {pdb_id}.", {"loaded": pdb_id}, files=[dest])


def tool_clear_scene() -> ToolResult:
    """Unload every structure and reset the scene."""
    had = [s["pdb_id"] for s in structures()]
    clear_scene()
    return _ok("Cleared the scene" + (f" (was: {', '.join(had)})" if had else "")
               + ". Nothing is loaded now.", {"removed": had})


def tool_add_structure(pdb_id: str) -> ToolResult:
    """
    Load a PDB structure *alongside* whatever is already in the scene.

    This is the entry point for comparing structures: both stay loaded with
    their deposited coordinates, and superpose_structures then fits one onto
    the other. Existing selections and representation layers are left alone.

    Args:
        pdb_id: 4-character PDB accession code (case-insensitive).

    Returns:
        Confirmation string, or an error message.
    """
    pdb_id = pdb_id.upper().strip()
    if find_structure(pdb_id):
        return _ok(f"{pdb_id} is already in the scene.", {"loaded": pdb_id, "already": True})
    dest, err = download_pdb(pdb_id)
    if err:
        return _fail(err, {"pdb_id": pdb_id})

    first = not structures()
    note = "" if first else _recolor_for_comparison()
    entry = register_structure(pdb_id, dest, source="rcsb")
    state.camera_target = None
    if first:
        if not state.representations:
            state.representations = [dict(r, id=uuid.uuid4().hex[:8])
                                                for r in DEFAULT_REPS]
        return _ok(f"Loaded {pdb_id} → {dest}", {"loaded": pdb_id}, files=[dest])
    others = [s["pdb_id"] for s in structures() if s["sid"] != entry["sid"]]
    return _ok(f"Added {pdb_id} alongside {', '.join(others)} — the earlier "
               f"structures are still loaded. It is drawn at its deposited "
               f"coordinates; superpose it to compare them.{note}",
               {"loaded": pdb_id, "also_loaded": others}, files=[dest],
               hints=[f"superpose_structures {pdb_id} onto {others[0]}"] if others else None)


def tool_load_local(filepath: str, replace: bool = True) -> ToolResult:
    """
    Load a PDB structure from a local file path into the viewer.

    Uses the file stem (without extension) as the label.

    Args:
        filepath: Absolute or relative path to a .pdb file.
        replace : True to make it the only structure, False to add it alongside
                  the structures already loaded.

    Returns:
        Confirmation string, or an error if the file is not found.
    """
    p = Path(filepath)
    if not p.exists():
        return _fail(f"File not found: {filepath}")
    if replace or not structures():
        reset_structures()
        state.selections = {}
        state.representations = [dict(r, id=uuid.uuid4().hex[:8])
                                            for r in DEFAULT_REPS]
        state.camera_target = None
        state.superpose_msg = None
        register_structure(p.stem, p, source="local")
        return _ok(f"Loaded local file: {p.name}", {"loaded": p.stem, "replaced": True})
    note = _recolor_for_comparison()
    register_structure(p.stem, p, source="local")
    return _ok(f"Added local file {p.name} to the scene.{note}", {"loaded": p.stem})


def tool_remove_structure(target: str) -> ToolResult:
    """
    Remove one structure from the scene, along with its representation layers.

    Args:
        target: PDB id, label or sid of the structure to remove.

    Returns:
        Confirmation string, or an error if no such structure is loaded.
    """
    s = find_structure(target)
    if not s:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    label = s["pdb_id"]
    drop_structure(s["sid"])
    left = [x["pdb_id"] for x in structures()]
    return _ok(f"Removed {label}. Still loaded: {', '.join(left) or 'none'}.",
               {"removed": label, "loaded": left})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
