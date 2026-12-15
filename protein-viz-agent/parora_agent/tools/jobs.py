# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S13 jobs: run_simulation, job_status, cancel_job, analyze_trajectory.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.sim_setup import *  # noqa: F401,F403


# ═══════════════════════════════════════════════════════════════════════════════
# Jobs (S13): run minimisation / short MD, watch it, analyse the trajectory
# ═══════════════════════════════════════════════════════════════════════════════
# The agent loop is one request; a job outlives it. run_simulation queues a
# job (jobs.py, md_worker.py) and returns at once; the chat polls
# (_jobs_poll_ui) and, when a job whose request asked for results finishes,
# sends that request back as a follow-up so analyze_trajectory runs without
# the user asking again.

JOB_TOOLS = {"run_simulation"}          # always confirmed first (cost, time)
_JOB_WANTS_ANALYSIS = re.compile(
    r"whether|\bstay|stable|stabil|rmsd|rmsf|analy[sz]|tell me|flexib|h-?bond|"
    r"pocket|\bmove|drift|report|result|what happens|unfold|dissociat|leave")


def _reusable_build(name: str, ff: str):
    """The last tleap build when it is this structure's, with this force field."""
    b = state.get("amber_build")
    if (b and b.get("ok") and b.get("name") == name and Path(b["prmtop"]).exists()
            and f"leaprc.protein.{ff}" in (b.get("script") or "")):
        return b
    return None


def _run_args(args: dict) -> dict:
    """run_simulation's arguments, normalised the way the tool reads them."""
    protocol = "minimize" if re.match(r"min", str(args.get("protocol") or "md").lower()) else "md"
    ps = min(max(_num(args.get("picoseconds"), md_run.DEFAULT_PS), 1.0), md_run.MAX_PS)
    return {"protocol": protocol, "picoseconds": ps,
            "force_field": _pick_option(args.get("force_field") or "", sim.PROTEIN_FFS,
                                        "ff19SB") or "ff19SB"}


def _job_estimate(args: dict) -> dict:
    """Atoms and wall time for a run_simulation call, before it runs."""
    a = _run_args(args)
    name, entry = simulation_target(args.get("target") or "")
    if not entry:
        return {}
    build = _reusable_build(name, a["force_field"])
    atoms = (build or {}).get("atoms")
    if not atoms:
        # Waters (4 sites for OPC/TIP4P) + the solute with hydrogens.
        heavy = sum(1 for l in prp.read_lines(entry["path"]) if l.startswith("ATOM"))
        sites = 4 if sim.PROTEIN_FFS[a["force_field"]]["water"] in ("opc", "tip4pew") else 3
        atoms = sim.estimate_waters(entry["path"], 12.0, "octahedron") * sites + 2 * heavy
    est = md_run.estimate(int(atoms), a["protocol"], a["picoseconds"], build is None)
    est.update(a, structure=name)
    return est


def _job_confirm_text(args: dict) -> str:
    est = _job_estimate(args)
    if not est:
        return "start a simulation job"
    what = ("minimise" if est["protocol"] == "minimize" else
            f"minimise, heat, equilibrate and run {est['picoseconds']:g} ps of MD on")
    return (f"{what} {est['structure']} as a background job (~{est['atoms']:,} atoms, "
            f"roughly {md_run.human_time(est['seconds'])} on {est['platform']})")


def tool_run_simulation(target: str = "", protocol: str = "md", picoseconds: float = 100.0,
                        temperature: float = 300.0, pressure: float = 1.0,
                        force_field: str = "ff19SB", water_model: str = "",
                        salt_concentration: float = 0.15) -> ToolResult:
    """
    Minimise, or minimise + heat + equilibrate + short production MD, as a job.

    Builds the Amber system with tleap first unless this structure's build
    with the same force field exists. Returns the job id at once.
    """
    if str(state.get("current_request") or "").startswith("[job finished]"):
        return _blocked("Blocked — this is the automatic follow-up of a finished job. Do "
                        "not start another simulation: call analyze_trajectory.")
    why = md_run.available()
    if why:
        return _fail(f"Cannot run a simulation here: {why}.")
    if not structures():
        return _fail(NO_STRUCTURE)
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    a = _run_args({"protocol": protocol, "picoseconds": picoseconds,
                   "force_field": force_field})
    ff = a["force_field"]
    asked_ps = _num(picoseconds, md_run.DEFAULT_PS)
    params, missing = stored_ligand_params(name, entry)
    if missing:
        return _fail(f"Cannot simulate {name} yet: {', '.join(missing)} has no parameters. "
                     f"Call parameterize_ligand for each (it needs the net charge), then "
                     f"run_simulation again.", {"missing_parameters": list(missing)},
                     hints=[f"parameterize_ligand {c}" for c in missing])
    build = _reusable_build(name, ff)
    notes = [_unprepared_note(name).strip()] if _unprepared_note(name) else []
    if not build:
        if not sim.available():
            return _fail("Cannot run a simulation: AmberTools (tleap) is not installed, so "
                         "no topology can be built. Install it (setup_tools.sh) and ask again.")
        water = _pick_option(water_model, sim.WATER_MODELS, sim.PROTEIN_FFS[ff]["water"]) \
            or sim.PROTEIN_FFS[ff]["water"]
        build = build_amber_system(name, entry, params, ff, water, "octahedron", 12.0,
                                   min(max(_num(salt_concentration, 0.15), 0.0), 1.0),
                                   "Na+/Cl-")
        if not build["ok"]:
            return _fail(f"tleap failed to build a topology for {name}: "
                         + ("; ".join(build["errors"][:3]) or "see leap.log"),
                         {"structure": name})
        notes.append(f"Built the Amber system ({ff}, {water}, octahedral box, 12 Å buffer): "
                     f"{build['atoms']:,} atoms, net charge {build['charge']:+.3f}.")
    else:
        notes.append(f"Reused the Amber system already built for {name} "
                     f"({build['atoms']:,} atoms).")
    job = md_run.start(name, build, a["protocol"], a["picoseconds"], _num(temperature, 300.0),
                       _num(pressure, 1.0), [c for c, _, _ in params], entry["path"])
    est = md_run.estimate(build["atoms"], a["protocol"], a["picoseconds"], False)
    request = state.get("current_request") or ""
    analyze = bool(_JOB_WANTS_ANALYSIS.search(request.lower())) or a["protocol"] == "md"
    state.setdefault("job_watch", {})[job["id"]] = {
        "request": request.split(" — clarification:")[0], "analyze": analyze,
        "notified": False}
    steps = ("two minimisations (solute restrained, then free)" if a["protocol"] == "minimize"
             else f"two minimisations, heating to {_num(temperature, 300.0):g} K over "
                  f"{md_run.HEAT_PS:g} ps, {md_run.EQUIL_PS:g} ps NPT equilibration, "
                  f"{a['picoseconds']:g} ps production")
    if asked_ps > md_run.MAX_PS:
        notes.append(f"{asked_ps:g} ps is longer than this runner's {md_run.MAX_PS:g} ps cap "
                     f"for local jobs; use setup_amber's files on a cluster for that.")
    text = (" ".join(notes) + f" Started job {job['id']} ({job['status']}): {steps} of "
            f"{name} on OpenMM ({est['platform']}). Estimated ~{md_run.human_time(est['seconds'])}. "
            f"It runs in the background — NOT finished yet; no results exist until it is. "
            + ("When it finishes I will analyse the trajectory automatically. "
               if analyze else "")
            + "Ask 'job status' to check on it.")
    return _ok(text, {"job_id": job["id"], "status": job["status"], "structure": name,
                      "protocol": a["protocol"], "picoseconds": a["picoseconds"],
                      "atoms": build["atoms"], "estimate_s": est["seconds"],
                      "platform": est["platform"], "summary": text},
               hints=[f"job_status {job['id']}", f"cancel_job {job['id']}"])


def _job_or_latest(job_id: str):
    job_id = (job_id or "").strip().lower().replace(" ", "")
    if job_id and re.fullmatch(r"\d+", job_id):
        job_id = f"job{int(job_id):03d}"
    return jobs.status(job_id) if job_id else jobs.latest()


def tool_job_status(job_id: str = "") -> ToolResult:
    """One job's state (stage, progress, ETA), or every job's."""
    if job_id:
        job = _job_or_latest(job_id)
        if not job:
            known = ", ".join(j["id"] for j in jobs.list_jobs()) or "none"
            return _fail(f"There is no job called '{job_id}'. Jobs: {known}.")
        found = [job]
    else:
        found = [j for j in jobs.list_jobs() if j["status"] != "reserved"][-8:]
        if not found:
            return _ok("No jobs have been started.", {"jobs": []})
    lines = [md_run.describe(j) for j in found]
    for j in found:
        if j["status"] in ("failed", "interrupted"):
            tail = jobs.log_tail(j["id"], 6)
            if tail:
                lines.append(f"Last log lines of {j['id']}:\n{tail}")
    hints = [f"analyze_trajectory {j['id']}" for j in found
             if j["status"] == "done" and j.get("kind") == "md"][:1]
    return _ok("\n".join(lines),
               {"jobs": [{"id": j["id"], "status": j["status"],
                          "stage": (j.get("progress") or {}).get("stage"),
                          "eta_s": (j.get("progress") or {}).get("eta_s")} for j in found]},
               hints=hints)


def tool_cancel_job(job_id: str = "") -> ToolResult:
    job = _job_or_latest(job_id)
    if not job:
        return _fail(f"There is no job called '{job_id}'." if job_id else "No jobs to cancel.")
    if job["status"] not in ("queued", "running"):
        return _fail(f"{job['id']} is already {job['status']}; nothing to cancel.")
    job = jobs.cancel(job["id"])
    return _ok(f"Cancelled {job['id']}. Its files stay in {job['dir']}.",
               {"job_id": job["id"], "status": job["status"]})


def tool_analyze_trajectory(job_id: str = "", ligand: str = "") -> ToolResult:
    """RMSD, RMSF, and per-ligand pocket retention / H-bonds from a finished MD job."""
    job = (_job_or_latest(job_id) if job_id
           else jobs.latest("md", final_only=True) or jobs.latest("md"))
    if not job:
        return _fail("No simulation job has been run yet — start one with run_simulation.",
                     hints=["run_simulation"])
    if job["status"] in ("queued", "running"):
        return _fail(f"{md_run.describe(job)}. It has not finished, so there is no "
                     f"trajectory to analyse yet.", {"job_id": job["id"],
                                                    "status": job["status"]})
    if job["status"] != "done":
        return _fail(f"{md_run.describe(job)} — there are no results to analyse.",
                     {"job_id": job["id"], "status": job["status"]})
    md_run.record_rate(job)
    code = re.sub(r"[^A-Za-z0-9]", "", ligand or "")[:3].upper()
    try:
        a = md_run.analyze(job, code)
    except Exception as e:
        log.exception("analyze_trajectory %s", job["id"])
        return _fail(f"Tool error: could not analyse {job['id']}: {e}")
    lines = md_run.summary_lines(a)
    text = "\n".join(lines)
    final = Path(job["dir"]) / "final.pdb"
    return _ok(text, {**{k: a.get(k) for k in ("job", "structure", "protocol", "frames",
                                               "simulated_ps", "backbone_rmsd_A", "rmsf_A",
                                               "ligands", "energy_kcal",
                                               "residue_numbering")},
                      "summary": text},
               files=[str(Path(job["dir"]) / "analysis.json")],
               hints=[f"load_local {final}"] if final.exists() else None)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
