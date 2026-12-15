# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Superposition, zoom, background, save, solvent removal, hydrogens.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.geometry import *  # noqa: F401,F403


def _ensure_loaded(target: str):
    """
    Resolve a structure name for superposition, fetching it if it is not loaded.

    Superposing is the one operation people reach for with a structure they
    have not opened yet ("superpose 1UBI onto 1UBQ"), so an accession that is
    not in the scene is downloaded and added rather than rejected.

    Returns:
        (entry, None) or (None, error message).
    """
    s = find_structure(target)
    if s:
        return s, None
    name = (target or "").strip()
    if len(name) != 4:
        return None, (f"No structure called '{target}' is loaded, and it is not "
                      f"a 4-character PDB accession that could be fetched.")
    dest, err = download_pdb(name)
    if err:
        return None, err
    _recolor_for_comparison()
    return register_structure(name, dest, source="rcsb", make_active=False), None


def tool_superpose(mobile: str, reference: str, method: str = "auto",
                   mobile_selection: str = "protein",
                   reference_selection: str = "protein") -> ToolResult:
    """
    Superimpose one loaded structure onto another so they share a coordinate frame.

    The mobile structure's file is not modified. The fit is stored as a 4x4
    transform on its registry entry and applied by the viewer, so it can be
    undone, recomputed against a different reference, or restricted to a chain
    without ever touching the deposited coordinates.

    Args:
        mobile             : Structure to move (PDB id, label or sid).
        reference          : Structure to keep fixed.
        method             : "auto" pairs residues by number and falls back to
                             sequence alignment when the numbering disagrees;
                             "resnum" and "sequence" force one or the other.
        mobile_selection   : MDAnalysis selection limiting the mobile fit atoms,
                             e.g. "protein and segid A".
        reference_selection: The same for the reference structure.

    Returns:
        A line giving the RMSD, how many residues were matched and how they
        were paired, or an error message.
    """
    if not sup.available():
        return _fail("MDAnalysis is unavailable, so structures cannot be superposed.",
                     {"unavailable": "mdanalysis"})

    mob, err = _ensure_loaded(mobile)
    if err:
        return _fail(err)
    ref, err = _ensure_loaded(reference)
    if err:
        return _fail(err)
    if mob["sid"] == ref["sid"]:
        return _fail("The mobile and reference structures must be different.")

    result = sup.superpose(
        mob["path"], ref["path"],
        mobile_sel=mobile_selection or "protein",
        reference_sel=reference_selection or "protein",
        method=method or "auto",
    )
    if not result["ok"]:
        state.superpose_msg = result["message"]
        return _fail(result["message"])

    mob["matrix"] = result["matrix"]
    mob["fit"] = result["message"]
    mob["fit_reference"] = ref["pdb_id"]
    mob["rmsd"] = result["rmsd"]
    state.camera_target = None      # refit the camera on both
    msg = _ok(f"Superposed {mob['pdb_id']} onto {ref['pdb_id']} — {result['message']}.",
              {"mobile": mob["pdb_id"], "reference": ref["pdb_id"],
               "rmsd": None if result["rmsd"] is None else round(result["rmsd"], 2),
               "matched": result.get("n_atoms"), "identity": result.get("identity"),
               "method": result.get("method")})
    state.superpose_msg = msg
    return msg


def tool_clear_superposition(target: str = "all") -> ToolResult:
    """
    Put superposed structures back at their deposited coordinates.

    Args:
        target: A structure name, or "all" to reset every one of them.

    Returns:
        Confirmation string.
    """
    if (target or "all").strip().lower() == "all":
        hits = [s for s in structures() if s["matrix"]]
    else:
        s = find_structure(target)
        if not s:
            return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
        hits = [s] if s["matrix"] else []

    if not hits:
        return _ok("No structure is currently superposed.", {"reset": []})
    for s in hits:
        s["matrix"] = None
        s["fit"] = None
        s.pop("fit_reference", None)
        s.pop("rmsd", None)
    state.superpose_msg = None
    return _ok("Reset " + ", ".join(s["pdb_id"] for s in hits) +
               " to the deposited coordinates.", {"reset": [s["pdb_id"] for s in hits]})


def tool_zoom(selection: str) -> ToolResult:
    """
    Focus the NGL camera on a selection after the next page render.

    Stores the target NGL selection in session state; the HTML renderer picks
    it up and calls comp.setSelection() before autoView().

    Args:
        selection: Named selection key or raw NGL expression to zoom into.

    Returns:
        Confirmation string.
    """
    ngl_sel = resolve_selection(selection)
    state.camera_target = ngl_sel
    return _ok(f"Camera focused on '{selection}'", {"ngl": ngl_sel})


def tool_set_background(color: str) -> ToolResult:
    """
    Set the NGL viewer background color.

    Accepted values: "black", "white", "grey"/"gray". Unknown values fall
    back to "black".

    Args:
        color: Desired background color string.

    Returns:
        Confirmation string with the applied color.
    """
    valid = {"black", "white", "grey", "gray"}
    c = color.lower()
    if c not in valid:
        c = "black"
    state.background = c
    return _ok(f"Background set to {c}", {"background": c})


def tool_save_structure(filename: str) -> ToolResult:
    """
    Copy the currently loaded PDB file to a new filename in STRUCTURES_DIR.

    Args:
        filename: Target filename (e.g. "my_protein.pdb").

    Returns:
        Confirmation string with the output path, or an error message.
    """
    path = state.pdb_path
    if not path or not Path(path).exists():
        return _fail("No structure loaded")
    out = STRUCTURES_DIR / filename
    shutil.copy2(path, out)
    return _ok(f"Saved to {out}", files=[out])


_COORD_RECORDS = ("ATOM", "HETATM", "MODEL", "ENDMDL", "TER", "END", "CONECT", "MASTER",
                  "CRYST1", "ORIGX", "SCALE", "MTRIX", "ANISOU")


def _carry_header(src, dst) -> None:
    """
    Put back the header records MDAnalysis's PDB writer drops (DBREF, HETNAM,
    HETSYN, MODRES, SOURCE, ...): without them a de-solvated 1M17 no longer
    says AQ4 is erlotinib (S8's name lookup asked instead) nor which UniProt
    entry each chain is. Inserted before the first coordinate record.
    """
    try:
        old = Path(src).read_text(errors="replace").splitlines(keepends=True)
        new = Path(dst).read_text(errors="replace").splitlines(keepends=True)
    except OSError:
        return
    have = {ln[:6].strip() for ln in new}
    extra = [ln for ln in old
             if ln[:6].strip() not in have and not ln.startswith(_COORD_RECORDS)]
    if not extra:
        return
    at = next((i for i, ln in enumerate(new) if ln.startswith(_COORD_RECORDS)), len(new))
    Path(dst).write_text("".join(new[:at] + extra + new[at:]))


def tool_remove_solvent() -> ToolResult:
    """
    Strip all water molecules from the current structure and save the result.

    Uses MDAnalysis to select non-water atoms, writes them to
    <pdb_id>_no_solvent.pdb, and repoints the active structure at the new file.

    The registry entry is switched to source="local" as well. A structure
    fetched from RCSB is streamed into the viewer by accession, so without that
    switch the viewer would keep drawing the deposited file, waters and all,
    while every server-side analysis saw the de-solvated one.

    Returns:
        Confirmation with the output filename, or an error/unavailability message.
    """
    u = get_universe()
    if not u:
        return _fail("MDAnalysis unavailable", {"unavailable": "mdanalysis"})
    entry = active_structure()
    if not entry:
        return _fail("No structure loaded")
    try:
        waters = len(u.select_atoms("water").residues)
        no_water = u.select_atoms("not water")
        out_path = STRUCTURES_DIR / f"{state.pdb_id}_no_solvent.pdb"
        no_water.write(str(out_path))
        _carry_header(entry["path"], out_path)
        entry["path"] = str(out_path)
        entry["source"] = "local"
        state.pdb_path = str(out_path)
        state.universe = None   # Force reload from the new de-solvated file
        return _ok(f"Removed solvent. Saved to {out_path.name}",
                   {"pdb_id": entry["pdb_id"], "waters_removed": waters}, files=[out_path])
    except Exception as e:
        return _fail(f"Error: {e}")


def tool_add_hydrogens() -> ToolResult:
    """
    Placeholder for hydrogen addition (requires OpenBabel or RDKit).

    Returns an informative message instead of silently failing.
    """
    return _fail("Hydrogen addition requires OpenBabel or RDKit (not installed). "
                 "Install openbabel-python to enable.", {"unavailable": "openbabel"},
                 hints=["prepare_structure with add_hydrogens"])


__all__ = [n for n in list(globals()) if not n.startswith("__")]
