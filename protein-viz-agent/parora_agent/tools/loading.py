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
        # A 404 here is not a network problem: RCSB serves no PDB-format file for
        # entries that are too large for the format or were deposited mmCIF-only
        # (9SA8, the top insulin-receptor hit, is one). Everything downstream —
        # prepare.py, sequence_utils.py, structure_report.py — reads PDB records by
        # column, so there is nothing to fall back to within the entry; say so
        # plainly instead of reporting an HTTP error, and let the caller move to
        # the next candidate.
        if r.status_code == 404:
            return None, (f"{pdb_id} has no PDB-format file at RCSB — the entry is "
                          f"mmCIF-only (usually too large for the PDB format).")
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


def tool_set_active_structure(target: str) -> ToolResult:
    """
    Point the analysis and selection tools at one of the loaded structures.

    With more than one structure in the scene, "the active one" is what an
    unqualified request applies to. The viewer's own structure pen does this
    too (apply_viewer_event, "set_active"); this is the same change asked for
    in words.

    Args:
        target: PDB id, label or sid of the structure to make active.

    Returns:
        Confirmation string, or an error if no such structure is loaded.
    """
    s = find_structure(target)
    if not s:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    if s["sid"] == state.active_sid:
        return _ok(f"{s['pdb_id']} is already the active structure.",
                   {"active": s["pdb_id"], "already": True})
    was = active_structure()
    state.active_sid = s["sid"]
    _sync_active()
    return _ok(f"{s['pdb_id']} is now the active structure"
               + (f" (was {was['pdb_id']})" if was else "")
               + " — selections and analysis apply to it.",
               {"active": s["pdb_id"], "was": was["pdb_id"] if was else None})


def tool_show_structure(target: str = "", visible: bool = True) -> ToolResult:
    """
    Draw or stop drawing a whole loaded structure, without unloading it.

    Different from `hide`, which drops the representations of a *selection*:
    this flips one structure's own visibility flag, so everything it draws
    goes away together and comes back unchanged. That is what comparing two
    structures needs — look at one, then the other, with the layers and the
    superposition still set up.

    Args:
        target : PDB id, label or sid. "all" for every loaded structure.
        visible: True to draw it, False to hide it.

    Returns:
        Confirmation string, or an error if no such structure is loaded.
    """
    want = bool(visible)
    if (target or "").strip().lower() in ("", "all"):
        hits = structures()
        if not hits:
            return _fail(NO_STRUCTURE)
    else:
        s = find_structure(target)
        if not s:
            return _fail(f"No structure called '{target}' is loaded. Loaded: "
                         + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
        hits = [s]
    changed = [x["pdb_id"] for x in hits if x.get("visible", True) != want]
    for x in hits:
        x["visible"] = want
    word = "Showing" if want else "Hid"
    if not changed:
        return _ok(f"{', '.join(x['pdb_id'] for x in hits)} "
                   f"{'is already drawn' if want else 'is already hidden'}.",
                   {"visible": want, "changed": []})
    drawn = [x["pdb_id"] for x in structures() if x.get("visible", True)]
    return _ok(f"{word} {', '.join(changed)}. Drawn now: {', '.join(drawn) or 'nothing'}. "
               f"Nothing was unloaded.",
               {"visible": want, "changed": changed, "drawn": drawn})


def tool_clear_measurements(kind: str = "all") -> ToolResult:
    """
    Remove the dashed measurement and interaction lines from the viewer.

    Both kinds of line are stored, not drawn once, so they stay on every
    later view until something takes them off. The structures, selections
    and representation layers are untouched.

    Args:
        kind: "measurements" for distances, angles and dihedrals,
              "interactions" for the interaction lines, "all" for both.

    Returns:
        Confirmation string.
    """
    k = (kind or "all").strip().lower()
    if k.startswith(("dist", "measure", "angle", "dihedral", "torsion")):
        k = "measurements"
    elif k.startswith(("inter", "bond", "contact", "salt", "hbond", "hydrogen")):
        k = "interactions"
    elif k not in ("measurements", "interactions"):
        k = "all"
    gone = {}
    if k in ("measurements", "all"):
        gone["measurements"] = len(state.measurements)
        state.measurements = []
    if k in ("interactions", "all"):
        gone["interactions"] = len(state.interactions)
        state.interactions = []
        state.interaction_msg = None
    total = sum(gone.values())
    if not total:
        return _ok("There are no " + " or ".join(gone) + " lines on the scene to remove.",
                   {"removed": gone})
    parts = [f"{n} {name[:-1] if n == 1 else name} line" + ("" if n == 1 else "s")
             for name, n in gone.items() if n]
    return _ok("Removed " + " and ".join(parts) + ". The structure itself is unchanged.",
               {"removed": gone})


def register_uploaded_structure(filename: str, data: bytes,
                                replace: bool = False) -> ToolResult:
    """
    Take a structure file uploaded from a browser into the scene.

    Not an LLM tool: the bytes come from the front end (Streamlit's uploader,
    the server's /api/upload), never from a model. The file is written into
    structures/ under a sanitised name so the viewer and every later tool can
    reach it by path like any downloaded entry.

    Args:
        filename: The name the browser sent. Only its stem and suffix are used.
        data    : The file's bytes.
        replace : True to make it the only structure in the scene.

    Returns:
        A ToolResult naming the label it was loaded as.
    """
    name = Path(filename or "").name
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).stem)[:40] or "upload"
    suffix = Path(name).suffix.lower()
    if suffix not in (".pdb", ".ent", ".cif", ".mmcif"):
        return _fail(f"'{name}' is not a .pdb, .ent or .cif file.")
    if not data:
        return _fail(f"'{name}' is empty.")
    dest = STRUCTURES_DIR / f"{stem}{suffix}"
    dest.write_bytes(data)
    if find_structure(stem) and not replace:
        entry = find_structure(stem)
        entry["path"] = str(dest)
        return _ok(f"Replaced the contents of {stem} with the uploaded file.",
                   {"loaded": stem}, files=[str(dest)])
    return tool_load_local(str(dest), replace=replace)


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
