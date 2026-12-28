# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S9 confirm-before-write and undo; write/parallel/scene-wipe tool sets.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.loading import *  # noqa: F401,F403


# ── Undo and confirm-before-write (S9) ───────────────────────────────────────
# The hide and write gates used to match English keywords: "get rid of the
# waters" was blocked, and nothing could tell a request from a hypothetical.
# Now a scene change is never blocked — run_agent keeps the scene from before
# each request that changed it, and undo puts it back. Writes run when the
# user's words name them; otherwise the call is held and the user gets a
# Yes / No card instead of a refusal. Files a request wrote are moved to
# UNDO_TRASH on undo, not deleted.

# Everything a request can change that the user would see: the viewer, the
# loaded files and the records that point at prepared / parameterised copies.
SCENE_KEYS = ("structures", "active_sid", "pdb_id", "pdb_path", "selections",
              "representations", "background", "camera_target", "superpose_msg",
              "measurements", "interactions", "annotations", "active_only",
              "prepared", "oriented", "ligand_params")
UNDO_DEPTH = 20
UNDO_TRASH = Path("./.undo_trash")

# Tools that write files, each with the words that name it. A write named in
# the user's own request runs; anything else is held for a Yes / No.
WRITE_TOOLS = {
    "save_structure":        r"\bsave|\bwrite|\bexport|\bcopy\b|\.pdb\b",
    "remove_solvent":        r"(remov|strip|delet|drop|get rid|clean|without|\bno\b|exclud)"
                             r"\w*\b.{0,40}\b(waters?|solvents?|hoh|wat)\b|\bdesolvat|\bdehydrat|"
                             r"\bdry\b",
    # Preparing and parameterising are steps of a named simulation setup too:
    # setup_amber's own error sends the model to them.
    "prepare_structure":     r"\bprep|\bclean|\bfix|protonat|hydrogen|altloc|\bcap\b|"
                             r"ready for|\bamber|tleap|\bmd\b|simulat|gromacs|rosetta|\bdock|"
                             r"oniom|qm/mm",
    "parameterize_ligand":   r"parameteri[sz]|\bgaff|antechamber|frcmod|mol2|\bcharges?\b|"
                             r"\bamber|tleap|\bmd\b|simulat|oniom|qm/mm",
    "setup_amber":           r"\bamber|tleap|prmtop|\bmd\b|molecular dynamics|simulat",
    "run_simulation":        r"\bmd\b|molecular dynamics|simulat|minimi[sz]|relax|"
                             r"trajector|\bps\b|picosecond|\bns\b",
    "cancel_job":            r"cancel|\bstop|\bkill|abort|terminat",
    "cancel_membrane_build": r"cancel|\bstop|\bkill|abort|terminat",
    "setup_gromacs":         r"gromacs|\bmdp\b|\bgmx\b",
    "setup_rosetta_docking": r"rosetta|\bdock",
    "setup_qm":              r"\bqm\b|quantum|\bdft\b|gaussian|\borca\b|psi4|b3lyp|wb97|"
                             r"\bhf\b|basis set|semi-?empirical",
    "setup_oniom":           r"oniom|qm/mm",
    "orient_membrane":       r"orient|\bopm\b|memembed|membrane",
    "build_membrane":        r"membrane|bilayer|lipid|popc|pope|packmol",
    "render_image":          r"render|image|figure|picture|\bpng\b|ray ?trac|snapshot",
    # S14: docking writes poses and a complex; prediction writes a model.
    "dock_ligand":           r"\bdock|vina|autodock|\bpose|virtual screen|"
                             r"(would|could|can) .{0,20}\bbind\b",
    "predict_structure":     r"predict|\bfold\b|esmfold|model (this|the|my)|"
                             r"from (the )?sequence",
    # S15: a recipe file under recipes/user/.
    "save_recipe":           r"\bsave|remember|\bstore|\bkeep|\brecord|recipe|workflow|"
                             r"routine|protocol",
}
# Tools one batch may run side by side (S12): read-only on the scene, and
# their time goes to a subprocess (fpocket, Foldseek, DSSP, ESM-2) or HTTP
# (SIFTS, UniProt, RCSB), so threads overlap the waiting. Salt bridges and
# H-bonds only read the shared Universe. Anything that draws, writes or picks
# a selection stays sequential. PARORA_PARALLEL=0 runs everything in turn.
PARALLEL_TOOLS = {"find_pockets", "find_structural_neighbors", "describe_fold",
                  "predict_mutation_effect", "protein_function", "protein_structures",
                  "detect_salt_bridges", "detect_hydrogen_bonds", "bfactor_summary",
                  "summarize_chains",
                  # T1/D1: burial is a read of the file's own coordinates
                  # (Shrake-Rupley in Python, ~0.3 s on 164 residues).
                  "find_buried_residues",
                  # S14: Europe PMC over HTTP, and a ΔΔG engine in its own
                  # process. score_conservation colours the viewer, dock_ligand
                  # and predict_structure write files and add a structure, so
                  # all three stay sequential.
                  "search_literature", "compute_ddg"}
PARALLEL_MAX = max(1, int(os.environ.get("PARORA_PARALLEL", "4") or 1))
# Of those, the ones that take nothing from another tool's result (no residue
# or selection argument): a plan step of one never depends on another.
WHOLE_STRUCTURE_TOOLS = PARALLEL_TOOLS - {"predict_mutation_effect", "compute_ddg",
                                          "search_literature"}

# Scene changes that wipe the view: asked first only when confirm_before is
# "always". In "auto" undo covers them.
SCENE_WIPE_TOOLS = {"hide_all", "clear_scene", "replace_scene", "remove_structure"}

# A question about an outcome is not an order to produce it: "what would this
# look like without water" ran remove_solvent and wrote a file.
_HYPOTHETICAL = re.compile(
    r"\bwhat (would|if|happens)\b|\bhow (would|does|do|much|many)\b|"
    r"\b(would|could|does|is) (it|this|that|the structure)\b|\bshould i\b|"
    r"\bdo i need\b|\bis (it|this|the structure) [\w ]*enough\b|\bwhich\b.*\?|"
    r"\bwhy\b|\bexplain\b")

_WRITE_WHAT = {
    "save_structure":        "save a copy of the structure",
    "remove_solvent":        "remove the waters and write a solvent-free copy",
    "prepare_structure":     "write a cleaned-up (prepared) copy of the structure",
    "parameterize_ligand":   "write ligand parameter files (mol2/frcmod)",
    "setup_amber":           "write Amber simulation input files",
    "run_simulation":        "start a simulation job",
    "cancel_job":            "cancel a running job",
    "cancel_membrane_build": "cancel the running membrane build",
    "setup_gromacs":         "write GROMACS simulation input files",
    "setup_rosetta_docking": "write Rosetta docking input files",
    "setup_qm":              "write a QM input file",
    "setup_oniom":           "write a QM/MM (ONIOM) input file",
    "orient_membrane":       "write a membrane-oriented copy of the structure",
    "build_membrane":        "build and write a membrane system",
    "render_image":          "render and save an image",
    "dock_ligand":           "run a docking job and write the poses",
    "predict_structure":     "predict a structure and write the model",
    "hide_all":              "hide every representation",
    "clear_scene":           "unload every structure",
    "replace_scene":         "unload everything and load another structure",
    "remove_structure":      "unload a structure",
}


def _confirm_reason(name: str, args: dict, prompt_lower: str) -> str:
    """
    Why this call should wait for a Yes / No, or "" to run it now.

    "never" runs everything; "always" asks before every write or scene wipe;
    "auto" asks only before a write the request did not name, or one asked
    as a question, or a save that would overwrite an existing file.
    """
    mode = state.get("confirm_before", "auto")
    if mode == "never" or (name not in WRITE_TOOLS and name not in SCENE_WIPE_TOOLS):
        return ""
    if name == "save_structure":
        # Overwriting is the one write undo cannot take back. A byte-identical
        # file loses nothing (an eval rerun saving the same copy).
        target = STRUCTURES_DIR / str(args.get("filename") or "output.pdb")
        source = state.get("pdb_path")
        if target.exists() and not (source and Path(source).exists()
                                    and filecmp.cmp(source, target, shallow=False)):
            return f"{target} already exists and would be overwritten"
    if mode == "always":
        return "you asked to confirm every write and scene wipe"
    if name in JOB_TOOLS:
        # S13: a job costs minutes to hours of this machine; always asked,
        # with the estimate, even when the request named it.
        if not re.search(WRITE_TOOLS[name], prompt_lower):
            return "the request did not ask for it"
        return "it uses this computer for a while"
    if name not in WRITE_TOOLS:
        return ""
    request = prompt_lower.split(" — clarification:")[0]
    if not re.search(WRITE_TOOLS[name], prompt_lower):
        return "the request did not ask for it"
    if _HYPOTHETICAL.search(request) and not re.search(
            r"\b(please|go ahead|do it|then)\b|^(can|could|would) you\b", request):
        return "the request reads as a question, not an instruction"
    return ""


def _confirm_question(holds: list) -> tuple:
    """The Yes / No card for calls held by _confirm_reason: (question, options)."""
    pdb = state.get("pdb_id") or "the structure"
    parts = []
    for name, args, reason in holds:
        what = _WRITE_WHAT.get(name, name.replace("_", " "))
        if name == "save_structure":
            what = f"save {pdb} as structures/{args.get('filename') or 'output.pdb'}"
        elif name == "remove_solvent":
            what = f"remove the waters from {pdb} and write {pdb}_no_solvent.pdb"
        elif name in JOB_TOOLS:
            what = _job_confirm_text(args)
        parts.append(f"{what} ({reason})")
    tools = ", ".join(dict.fromkeys(h[0] for h in holds))
    overwrite = any("overwritten" in h[2] for h in holds)
    question = ("Before I go on — should I " + "; and ".join(parts) + "? "
                + ("The old file cannot be brought back by undo." if overwrite
                   else "Anything written can be undone afterwards."))
    return question, [
        {"label": "Yes", "meaning": f"yes — I confirm: run {tools} as proposed"},
        {"label": "No", "meaning": f"no — do not run {tools} and do not write any file; "
                                   "answer the rest of the request without it"}]


def _scene_snapshot() -> dict:
    """A deep copy of everything SCENE_KEYS names."""
    snap = {}
    for k in SCENE_KEYS:
        v = state.get(k)
        try:
            snap[k] = copy.deepcopy(v)
        except Exception:                   # an uncopyable record — keep the reference
            snap[k] = v
    return snap


def _scene_fingerprint(snap: dict) -> str:
    return repr(snap)


def _push_undo(label: str, scene: dict, files: list) -> None:
    """Remember the scene from before a request, and the files it wrote."""
    stack = state.setdefault("undo_stack", [])
    stack.append({"label": label.strip()[:80], "scene": scene, "files": list(files),
                  "request": state.get("request_no", 0)})
    del stack[:-UNDO_DEPTH]


def _trash(files: list) -> list:
    """Move files into UNDO_TRASH/<stamp>/; returns the names moved."""
    dest = UNDO_TRASH / time.strftime("%Y%m%d-%H%M%S")
    moved = []
    for f in files:
        p = Path(f)
        if not p.is_file():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / p.name
        n = 1
        while target.exists():
            target, n = dest / f"{p.stem}_{n}{p.suffix}", n + 1
        try:
            shutil.move(str(p), str(target))
            moved.append(p.name)
        except OSError as e:
            log.warning("Undo could not move %s: %s", p, e)
    return moved


def tool_undo_last() -> ToolResult:
    """
    Put the scene back as it was before the last request that changed it.

    Restores structures, layers, selections, labels and measurements, and
    moves the files that request wrote into UNDO_TRASH (never deletes them).
    """
    stack = state.get("undo_stack") or []
    if not stack:
        state["_undo_base"] = _scene_snapshot()
        return _ok("Nothing to undo — no earlier request changed the scene or wrote a file "
                   "in this session.", {"undone": None})
    entry = stack.pop()
    for k, v in entry["scene"].items():
        state[k] = copy.deepcopy(v)
    state.universe = None        # the active file may have changed back
    moved = _trash(entry["files"])
    # Results of writes that were undone are no longer facts (S5 memory).
    state.facts = [f for f in state.get("facts", [])
                              if not (f.get("request") == entry["request"]
                                      and f.get("tool") in WRITE_TOOLS)]
    state["_undo_base"] = _scene_snapshot()
    loaded = ", ".join(s["pdb_id"] for s in structures()) or "nothing"
    text = (f"Undid “{entry['label']}”: the scene is back as it was before it "
            f"(loaded: {loaded}; {len(state.representations)} layer(s) drawn).")
    if moved:
        text += f" Moved {', '.join(moved)} to {UNDO_TRASH}/."
    if stack:
        text += f" {len(stack)} earlier step(s) can still be undone."
    return _ok(text, {"undone": entry["label"], "files_moved": moved,
                      "loaded": [s["pdb_id"] for s in structures()],
                      "undo_left": len(stack)})


def _written_since(path: str, t0: float) -> bool:
    try:
        # ctime too: save_structure's copy2 keeps the source's old mtime.
        s = Path(path).stat()
        return Path(path).is_file() and max(s.st_mtime, s.st_ctime) >= t0 - 1
    except OSError:
        return False


__all__ = [n for n in list(globals()) if not n.startswith("__")]
