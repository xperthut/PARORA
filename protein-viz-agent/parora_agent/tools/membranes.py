# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Membrane orientation and building tools.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.preparation import *  # noqa: F401,F403


# ── Membrane embedding ───────────────────────────────────────────────────────
# Two steps with very different costs: orienting the protein across the
# bilayer takes seconds and is done inline, packing the lipids takes minutes
# to hours and runs as a background job. See membrane.py for why.

# NGL selections for the parts of a packed system. Everything that is not
# protein, water, ion or a membrane-plane marker is lipid.
LIPID_SELECTION = "not protein and not water and not ion and not DUM"
PLANE_SELECTION = "DUM"


def _membrane_layers(sid: str, planes: bool = True) -> None:
    """
    Style a structure that has a membrane: lipids as sticks, planes as points.

    Without this a packed system renders as the default protein cartoon
    floating in an empty box -- every lipid loaded, none of them drawn.
    """
    add_representation("licorice", LIPID_SELECTION, "element", 0.0, sid)
    if planes:
        # The DUM markers are a dense grid on both bilayer planes, so drawn as
        # points they read as the membrane slab itself -- the cheapest
        # possible way to see whether the protein sits in it properly.
        add_representation("point", PLANE_SELECTION, "lightgrey", 0.5, sid)


def _load_oriented(entry: dict, record: dict) -> str:
    """
    Put an oriented copy in the scene and hide the structure it came from.

    Hiding rather than replacing: the oriented copy is the same protein in a
    different pose, so leaving both visible draws the molecule twice at two
    angles, which looks like a superposition that went wrong. The original
    stays loaded and one click away in the Structures tab.
    """
    label = f"{entry['pdb_id']}_mem"
    reg = register_structure(label, record["path"], source="local")
    _membrane_layers(reg["sid"])
    if reg["sid"] != entry["sid"]:
        entry["visible"] = False
    return label


def _oriented_entry(target: str = ""):
    """The oriented copy recorded for a structure, or None."""
    entry = find_structure(target) if target else active_structure()
    if not entry:
        return None, None
    return entry, state.oriented.get(entry["pdb_id"])


def orient_structure(target: str = "", source: str = "auto", n_ter: str = "in",
                     barrel: bool = False):
    """
    Orient a loaded structure across the membrane and remember the result.

    Args:
        target: PDB id or label. Empty means the active structure.
        source: "opm" (published orientation), "memembed" (computed here) or
                "auto" — OPM when the entry is in it, MEMEMBED otherwise.
        n_ter : "in" or "out" — which side of the membrane residue 1 starts on.
        barrel: Beta-barrel mode, for porins and outer-membrane proteins.

    Returns:
        (record, error). The record holds the oriented file's path, where the
        orientation came from, and the bilayer thickness it implies.
    """
    entry = find_structure(target) if target else active_structure()
    if not entry:
        return None, "No structure is loaded to orient."
    pdb_id = entry["pdb_id"]
    job_dir = MEMBRANES_DIR / f"{pdb_id}_oriented"
    job_dir.mkdir(parents=True, exist_ok=True)

    if mem.is_oriented(entry["path"]):
        record = {"path": entry["path"], "source": "the file itself",
                  "info": {"planes": mem.membrane_planes(entry["path"])}}
        state.oriented[pdb_id] = record
        return record, None

    if source in ("auto", "opm"):
        path, info, err = mem.fetch_opm(pdb_id, job_dir)
        if path and not err:
            record = {"path": path, "source": "OPM", "info": info}
            state.oriented[pdb_id] = record
            return record, None
        if source == "opm":
            return None, err or f"{pdb_id} is not in OPM."

    path, info, err = mem.orient(entry["path"], job_dir, n_ter=n_ter, barrel=barrel)
    if err:
        return None, err
    record = {"path": path, "source": "MEMEMBED", "info": info}
    state.oriented[pdb_id] = record
    return record, None


def tool_orient_membrane(target: str = "", source: str = "auto",
                         n_ter: str = "in", barrel: bool = False) -> ToolResult:
    """
    Place a membrane protein in the bilayer and show it there.

    Uses OPM's published orientation when the entry is in that database and
    computes one with MEMEMBED otherwise. The oriented copy is loaded into the
    viewer with the two membrane planes drawn, so the orientation can be
    checked before anything expensive is done with it.

    Args:
        target: PDB id of the structure to orient. Empty for the active one.
        source: "auto" (default), "opm" or "memembed".
        n_ter : "in" or "out" — which side residue 1 starts on.
        barrel: True for beta-barrel outer-membrane proteins.

    Returns:
        A description of the orientation, or an error message.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    record, err = orient_structure(target, source, n_ter, bool(barrel))
    if err:
        return _fail(err)
    entry = find_structure(target) if target else active_structure()
    label = _load_oriented(entry, record)
    planes = record["info"].get("planes")
    thickness = (round(planes[1] - planes[0], 1) if planes else None)
    bits = [f"Oriented {entry['pdb_id']} in the membrane using {record['source']}",
            f"loaded as {label}"]
    if thickness:
        bits.append(f"hydrophobic thickness {thickness} Å")
    if record["source"] == "OPM" and record["info"].get("name"):
        bits.append(f"OPM calls it {record['info']['name']}")
    if record["source"] == "MEMEMBED":
        bits.append("this is a computed orientation — check it before building on it")
    return _ok(". ".join(bits) + ".",
               {"pdb_id": entry["pdb_id"], "loaded": label, "source": record["source"],
                "thickness": thickness},
               files=[record["path"]], hints=["build_membrane to pack lipids around it"])


def tool_build_membrane(target: str = "", composition: str = "popc",
                        salt_concentration: float = 0.15,
                        lipids: str = "", ratios: str = "") -> ToolResult:
    """
    Start packing a lipid bilayer around a membrane protein.

    The build runs in the background because it takes minutes to hours. This
    returns as soon as it has started; call membrane_status to find out how it
    is getting on.

    Args:
        target            : PDB id to embed. Empty for the active structure.
        composition       : A preset key (popc, popc_chol, plasma_sym,
                            plasma_asym, raft, ecoli, er, mito, dppc, dmpc).
        salt_concentration: Molar. 0 for no salt.
        lipids            : Explicit PACKMOL-Memgen lipid string, overriding the
                            preset, e.g. "POPC:CHL1" or "POPE:POPG//POPC".
        ratios            : Matching ratio string, e.g. "3:1".

    Returns:
        Confirmation that the build started, or an error message.
    """
    if not mem.available():
        return _fail(mem.backend_report(), {"unavailable": "packmol-memgen"})
    if not structures():
        return _fail(NO_STRUCTURE)
    job = state.membrane_job
    if job and job.get("status") == "running":
        return _fail(f"A membrane build for {job['label']} is already running "
                     f"({job.get('stage', 'running')}). Wait for it or cancel it first.",
                     hints=["membrane_status"])

    entry = find_structure(target) if target else active_structure()
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")

    record, err = orient_structure(entry["pdb_id"])
    if err:
        return _fail(f"Could not orient {entry['pdb_id']}: {err}")

    if lipids and ratios:
        lip, rat, described = lipids, ratios, f"{lipids} in {ratios}"
    else:
        preset = mem.PRESET_BY_KEY.get((composition or "popc").lower())
        if not preset:
            return _fail("Unknown composition. Available presets: "
                         + ", ".join(p["key"] for p in mem.PRESETS))
        lip, rat = mem.composition_args(preset["lower"], preset["upper"])
        described = preset["label"]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    job = mem.start_build(
        record["path"], MEMBRANES_DIR / f"{entry['pdb_id']}_{stamp}", lip, rat,
        label=entry["pdb_id"], preoriented=True,
        salt=bool(salt_concentration), salt_concentration=salt_concentration or 0.15)
    state.membrane_job = job
    if job["status"] == "failed":
        return _fail(job["error"])
    return _ok(f"Started packing {described} around {entry['pdb_id']} "
               f"(oriented by {record['source']}). This runs in the background and "
               f"takes minutes to hours depending on the protein — ask for the "
               f"membrane status to check on it, or watch the Membrane tab.",
               {"pdb_id": entry["pdb_id"], "lipids": lip, "ratios": rat,
                "status": "running"},
               hints=["membrane_status"])


def tool_membrane_status() -> ToolResult:
    """
    Report how the membrane build is getting on, and load it when it is done.

    Returns:
        A status line, or a description of the finished system.
    """
    job = state.membrane_job
    if not job:
        return _ok("No membrane build has been started in this session.", {"status": None})
    mem.poll(job)
    minutes = job.get("elapsed", 0) / 60
    data = {"pdb_id": job["label"], "status": job["status"], "minutes": round(minutes, 1)}
    if job["status"] == "running":
        return _ok(f"Building a membrane for {job['label']}: {job['stage']}, "
                   f"{minutes:.1f} minutes in.", data)
    if job["status"] == "cancelled":
        return _ok(f"The membrane build for {job['label']} was cancelled.", data)
    if job["status"] == "failed":
        # The status report itself worked; the build it reports on did not.
        return _ok(f"The membrane build for {job['label']} failed: {job['error']}", data)
    summary = job.get("summary") or mem.system_summary(job["output"])
    return _ok(f"The membrane system for {job['label']} finished in "
               f"{minutes:.1f} minutes. {mem.summary_text(summary)} "
               f"It is at {job['output']}; load it from the Membrane tab "
               f"(the viewer copy leaves the water out).", data, files=[job["output"]])


def tool_cancel_membrane_build() -> ToolResult:
    """
    Stop a running PACKMOL-Memgen build and everything it spawned.

    The packing runs for minutes to hours in its own process group, so a
    build started on the wrong structure or the wrong composition otherwise
    holds a core until it finishes. Its files stay on disk.

    Returns:
        Confirmation string, or an error if there is nothing to cancel.
    """
    job = state.membrane_job
    if not job:
        return _fail("No membrane build has been started in this session.")
    mem.poll(job)
    if job["status"] not in ("running", "queued"):
        return _fail(f"The membrane build for {job['label']} is already "
                     f"{job['status']}; nothing to cancel.",
                     {"pdb_id": job["label"], "status": job["status"]},
                     hints=["membrane_status"])
    mem.cancel(job)
    minutes = job.get("elapsed", 0) / 60
    return _ok(f"Cancelled the membrane build for {job['label']} after "
               f"{minutes:.1f} minutes. Its files stay in {Path(job['output']).parent}.",
               {"pdb_id": job["label"], "status": job["status"],
                "minutes": round(minutes, 1)})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
