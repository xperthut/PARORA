# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Simulation setup helpers and tools: Amber, GROMACS, Rosetta, QM, ONIOM, ligand parameters.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.membranes import *  # noqa: F401,F403


# ── Simulation setup ─────────────────────────────────────────────────────────
# One code path for the Simulate panels and the agent (suggestion.txt S3):
# the *_ui panels collect widget values and call these; the tool_* wrappers
# below collect tool arguments and call the same ones.

PREPARED_SUFFIXES = ("_PREP", "_MEM", "_MEMBRANE")


def default_simulation_name() -> str:
    """The newest prepared copy in the scene, else the active structure."""
    names = [x["pdb_id"] for x in structures()]
    if not names:
        return ""
    prepared = [n for n in names if n.upper().endswith(PREPARED_SUFFIXES)]
    if prepared:
        return prepared[-1]
    active = active_structure()
    return active["pdb_id"] if active else names[0]


def simulation_target(target: str = ""):
    """(name, entry) to set a calculation up from; (None, None) if not loaded."""
    entry = find_structure(target or default_simulation_name())
    return (entry["pdb_id"], entry) if entry else (None, None)


def write_simulation_files(files: dict, dest: Path) -> Path:
    """
    Write a setup's files into `dest`, and the same set as `dest`.zip.

    Same value convention as sim.bundle: a Path is copied, str/bytes is content.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        if content is None:
            continue
        out = dest / fname
        if isinstance(content, Path):
            if content.exists() and content.resolve() != out.resolve():
                shutil.copyfile(content, out)
        elif isinstance(content, (bytes, bytearray)):
            out.write_bytes(content)
        else:
            out.write_text(str(content))
    archive = dest.with_suffix(".zip")
    archive.write_bytes(sim.bundle(files))
    return archive


def parameterize_ligand(name: str, entry: dict, code: str, charge: int,
                        method: str = "bcc") -> dict:
    """Run antechamber + parmchk2 on one component; stores and returns the record."""
    work = SIMULATIONS_DIR / f"{name}_params" / code
    ligand_pdb, _, _ = sim.extract_residue(entry["path"], code, work / f"{code}_raw.pdb")
    mol2, frcmod, log, err = sim.run_antechamber(
        ligand_pdb, work, code, net_charge=charge, charge_method=method)
    stored = {
        "mol2": mol2, "frcmod": frcmod, "charge": charge,
        "error": err, "log": log,
        "guessed": sim.missing_parameters(frcmod) if frcmod else [],
    }
    state.ligand_params[(name, code)] = stored
    return stored


def stored_ligand_params(name: str, entry: dict) -> tuple:
    """([(code, mol2, frcmod)] parameterised, [codes still without parameters])."""
    params, missing = [], []
    for lig in sim.ligand_candidates(entry["path"]):
        stored = state.ligand_params.get((name, lig["code"]))
        # A prepared copy (3PTB_PREP) keeps its source's ligand coordinates,
        # so the source's parameters apply: "parameterize BEN", then a
        # prepare_structure the model ran itself, made setup_amber refuse.
        base = name
        while not (stored and not stored.get("error")):
            suffix = next((s for s in PREPARED_SUFFIXES if base.upper().endswith(s)), None)
            if not suffix:
                break
            base = base[:-len(suffix)]
            stored = state.ligand_params.get((base, lig["code"]))
        if stored and not stored.get("error"):
            params.append((lig["code"], stored["mol2"], stored["frcmod"]))
        else:
            missing.append(lig["code"])
    return params, missing


def build_amber_system(name: str, entry: dict, params: list, ff: str, water: str,
                       shape: str, buffer_a: float, salt: float, pair: str) -> dict:
    """Write the leap script and run tleap; stores and returns the result."""
    cation, anion, _ = sim.ION_PAIRS[pair]
    source_pdb = entry["path"]
    work = SIMULATIONS_DIR / f"{name}_amber"
    work.mkdir(parents=True, exist_ok=True)
    structure_path = source_pdb
    combine = []
    ligand_codes = [code for code, _, _ in params]
    if ligand_codes:
        # The ligand comes in from its mol2, so it has to come out of the
        # PDB: antechamber renames atoms when it reads real bond orders,
        # and leap matches residues by atom name.
        stripped = work / (Path(source_pdb).stem + "_noligand.pdb")
        structure_path, _ = sim.strip_components(source_pdb, ligand_codes, stripped)
        combine = [(code, mol2) for code, mol2, _ in params]
    # tleap reads CONECT records as covalent bonds (unprepared 3PTB: "no bond
    # parameter for Ca2+ - OW"); the script's disulfide bond commands need
    # CYX, which only prepare_structure renamed (SH - SH otherwise), and
    # sequential numbering, without which tleap_script comments them out
    # (3PTB's chymotrypsin numbering: 12 CYX, zero S-S bonds). Fix those three
    # and change nothing else, so an unprepared file builds too.
    leap_in, _ = prp.prepare(structure_path, work / (Path(structure_path).stem + "_leapin.pdb"),
                             altloc="keep", keep_waters=True, keep_ions=True,
                             keep_ligands=True, keep_additives=True, hydrogens="keep",
                             cys_to_cyx=True, renumber=True)
    structure_path = leap_in or structure_path
    finding = prp.inspect(structure_path)
    script = prp.tleap_script(
        structure_path, finding, unit="prot", ff=ff, water=water,
        solvate=True, box=buffer_a, box_shape=shape,
        neutralise=True, cation=cation, anion=anion,
        ion_counts=sim.ion_counts(
            sim.estimate_waters(structure_path, buffer_a, shape), salt,
            cation, anion, sim.estimate_charge(structure_path)),
        ligand_params=params, combine_units=combine,
        lipid=bool(mem.membrane_planes(structure_path)),
        outputs=("system.prmtop", "system.inpcrd"))
    extra = [structure_path] + [p for _, m, f in params for p in (m, f)]
    result = sim.run_tleap(script, work, extra_files=extra)
    result["script"] = script
    result["name"] = name
    state.amber_build = result
    return result


def amber_run_files(entry: dict, build, params: list, temperature: float,
                    pressure: float, ns: float, engine: str) -> dict:
    """The five mdin stages, run.sh, and the topology when `build` succeeded."""
    is_membrane = bool(mem.membrane_planes(entry["path"]))
    files = {filename: sim.amber_mdin(stage, membrane_system=is_membrane,
                                      temperature=temperature, pressure=pressure,
                                      nanoseconds=ns)
             for filename, stage in sim.AMBER_STAGES}
    if build and build.get("ok"):
        files["system.prmtop"] = Path(build["prmtop"])
        files["system.inpcrd"] = Path(build["inpcrd"])
        files["build.leap"] = build.get("script", "")
        files["leap.log"] = build["log"]
        for code, mol2, frcmod in params:
            files[f"{code}.mol2"] = Path(mol2)
            files[f"{code}.frcmod"] = Path(frcmod)
    files["run.sh"] = sim.amber_run_script("system.prmtop", "system.inpcrd", engine)
    return files


def gromacs_run_files(entry: dict, temperature: float, pressure: float,
                      ns: float) -> dict:
    """em/nvt/npt/md .mdp files plus the topology-conversion README."""
    is_membrane = bool(mem.membrane_planes(entry["path"]))
    files = {filename: sim.gromacs_mdp(stage, temperature, pressure, ns,
                                       membrane_system=is_membrane)
             for filename, stage in sim.GROMACS_STAGES}
    files["README.txt"] = sim.GROMACS_CONVERSION_NOTE
    return files


def rosetta_job_files(name: str, entry: dict, code: str, chain: str,
                      nstruct: int) -> dict:
    """Ligand-docking XML, options, params command, README, the structure, mol2 if any."""
    files = {
        "dock.xml": sim.rosetta_ligand_docking_xml(code, chain),
        "dock.options": sim.rosetta_options(Path(entry["path"]).name, code, nstruct),
        "params_command.txt": sim.rosetta_params_command(code),
        "README.txt": sim.ROSETTA_README,
        Path(entry["path"]).name: Path(entry["path"]),
    }
    stored = state.ligand_params.get((name, code))
    if stored and not stored.get("error"):
        files[f"{code}.mol2"] = Path(stored["mol2"])
    return files


def build_qm_region(name: str, entry: dict, codes: list, residue_keys: list,
                    side_chains_only: bool, center_keys=None) -> dict:
    """Cut the QM cluster out; stores and returns the region."""
    region = qm.build_region(entry["path"], center_codes=codes, center_keys=center_keys,
                             residue_keys_wanted=residue_keys,
                             side_chains_only=side_chains_only)
    region["name"] = name
    state.qm_region = region
    return region


def qm_input_files(region: dict, charge: int, multiplicity: int, method: str,
                   basis: str, job: str, solvent: str, processors: int,
                   memory_gb: int, freeze: bool) -> dict:
    """Gaussian, ORCA, Psi4 and xyz inputs for one region, plus its notes."""
    return {
        "region.gjf": qm.gaussian_input(region, charge, multiplicity, method, basis,
                                         job, solvent, processors, memory_gb, freeze),
        "region.inp": qm.orca_input(region, charge, multiplicity, method, basis,
                                     job, solvent, processors, memory_gb * 1000 // 8,
                                     freeze),
        "region.psi4": qm.psi4_input(region, charge, multiplicity, method, basis,
                                      job, memory_gb),
        "region.xyz": qm.xyz_file(region),
        "region_notes.txt": qm.region_report(region),
    }


def oniom_pairing(build: dict):
    """(leap_pdb, paired, error) for a successful Amber build."""
    # The file this build's own `savepdb` wrote: a glob picked a stale
    # *_leap.pdb from an earlier build of another input name (38,414 vs
    # 38,454 atoms on 3PTB).
    saved = re.search(r"^savepdb\s+\S+\s+(\S+)", build.get("script", ""), re.M)
    leap_pdbs = ([Path(build["dir"]) / saved.group(1)] if saved else
                 sorted((p for p in Path(build["dir"]).glob("*_leap.pdb")
                         if not p.name.startswith(".")),     # AppleDouble, see run_tleap
                        key=lambda p: p.stat().st_mtime, reverse=True))
    leap_pdbs = [p for p in leap_pdbs if p.exists()]
    if not leap_pdbs:
        return None, None, ("The build directory has no leap-written PDB. Rebuild the "
                            "topology — `savepdb` is what makes the atom order match.")
    paired = oniom.pair_with_structure(leap_pdbs[0], oniom.read_topology(build["prmtop"]))
    if not paired["ok"]:
        return leap_pdbs[0], None, paired["error"]
    return leap_pdbs[0], paired, None


def build_oniom_model(build: dict, paired: dict, codes: list, residue_keys: list,
                      side_chains_only: bool, sphere: float) -> dict:
    """Assign QM/MM layers and the boundary; stores and returns the model."""
    layered = oniom.assign_layers(paired, residue_keys, high_codes=codes,
                                  side_chains_only=side_chains_only,
                                  sphere_radius=sphere)
    model = {
        "layered": layered,
        "boundary": oniom.find_boundary(layered),
        "bonds": oniom.topology_bonds(build["prmtop"]),
        "name": build.get("name"),
    }
    state.oniom_model = model
    return model


def oniom_input_files(model: dict, method: str, embedding: str, job: str,
                      charge: int, multiplicity: int, processors: int,
                      freeze_mm: bool) -> dict:
    """The Gaussian ONIOM input and its notes."""
    layered, boundary = model["layered"], model["boundary"]
    text = oniom.gaussian_oniom_input(
        layered, boundary, method, embedding, charge, multiplicity,
        job=job, freeze_mm=freeze_mm, processors=processors, bonds=model["bonds"])
    return {"oniom.gjf": text, "oniom_notes.txt": oniom.report(layered, boundary)}


# ── Simulation setup: agent tools ────────────────────────────────────────────

def _pick_option(value, options, default: str = ""):
    """Case/punctuation-insensitive match of `value` to a key of `options`."""
    if not _given(value):
        return default
    norm = lambda s: re.sub(r"[^a-z0-9+]", "", str(s).lower())
    want = norm(value)
    return next((k for k in options if norm(k) == want), None)


def _bad_option(what: str, value, options) -> ToolResult:
    return _fail(f"Error: unknown {what} '{value}'. Options: " + ", ".join(options) + ".",
                 {"bad_option": what, "options": list(options)})


# Common words for components whose dictionary name does not contain them
# (HEM is "PROTOPORPHYRIN IX CONTAINING FE").
_LIGAND_WORDS = {
    "heme": {"HEM", "HEC", "HEA", "HEB"}, "haem": {"HEM", "HEC", "HEA", "HEB"},
    "hemes": {"HEM", "HEC", "HEA", "HEB"},
}


def _pick_ligand(entry: dict, code: str, purpose: str):
    """
    (code, None) for the component to use, or (None, message).

    Empty `code` means "the ligand": the only component, or the only one that
    is not a crystallisation additive; several real candidates → ask_user.
    """
    candidates = sim.ligand_candidates(entry["path"])
    if code:
        hit = next((c for c in candidates if c["code"].upper() == str(code).strip().upper()), None)
        if hit:
            return hit["code"], None
        # A word for the ligand instead of its code: qwen2.5:14b sent
        # setup_qm(center='HEME') for "QM around the heme" on 4HHB (HEM).
        word = str(code).strip().upper()
        codes = _LIGAND_WORDS.get(word.lower(), set())
        named = [c for c in candidates
                 if c["code"] in codes
                 or (len(c["code"]) >= 3 and word.startswith(c["code"]))
                 or (len(word) >= 4 and word in str(c.get("name", "")).upper())]
        if len({c["code"] for c in named}) == 1:
            return named[0]["code"], None
        have = ", ".join(c["code"] for c in candidates) or "none"
        return None, (f"Error: {entry['pdb_id']} has no component '{code}'. "
                      f"Components that could be used: {have}.")
    if not candidates:
        return None, (f"{entry['pdb_id']} has no ligand or cofactor to {purpose} — "
                      f"nothing was set up.")
    real = [c for c in candidates if c["kind"] != "additive"] or candidates
    if len(real) == 1:
        return real[0]["code"], None
    return None, ask_clarification(
        f"{entry['pdb_id']} has several components. Which one should I {purpose}?",
        [{"label": f"{c['code']} — {srep.pretty_chemical(c['name']) or c['kind']}",
          "meaning": f"use {c['code']}"} for c in real])


def _unprepared_note(name: str) -> str:
    if name.upper().endswith(PREPARED_SUFFIXES):
        return ""
    return (f"Note: {name} is not a prepared copy — alternate conformations, extra "
            f"NMR states and additives become clashes here, not errors. Run "
            f"prepare_structure first for a production setup. ")


def _dictionary_charge(code: str):
    """Formal charge from the PDB chemical dictionary, or None if unknown."""
    try:
        info = sim.chem_component(code) or {}
    except Exception:
        return None
    q = info.get("charge")
    return int(q) if q is not None else None


def _dictionary_note(code: str) -> str:
    q = _dictionary_charge(code)
    if q is None:
        return f"The PDB chemical dictionary records no charge for {code}."
    return (f"The PDB chemical dictionary records {q:+d} for the deposited form, which "
            f"is not necessarily its state at pH 7.")


def _files_line(files: dict, dest: Path, archive: Path) -> str:
    return (f"Files written to {dest}/ ({', '.join(sorted(files))}); "
            f"the same set zipped as {archive}.")


def _written(files: dict, dest: Path, archive: Path) -> list:
    """Paths a simulation-setup tool wrote, for ToolResult.files."""
    return [str(dest / k) for k, v in sorted(files.items()) if v is not None] + [str(archive)]


def tool_parameterize_ligand(ligand: str = "", net_charge=None,
                             charge_method: str = "bcc", target: str = "") -> ToolResult:
    """
    GAFF2 parameters and AM1-BCC charges for one ligand (antechamber + parmchk2).

    The net charge is never guessed: the user's number, else ask. The PDB
    chemical dictionary's value is quoted in the question, not used — it is
    the deposited form (ATP is recorded as 0, not -4 at pH 7).
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    tools = sim.tools_available()
    if not (tools["antechamber"] and tools["parmchk2"]):
        return _fail("Cannot parameterise: AmberTools (antechamber, parmchk2) is not "
                     "installed here. Install it with setup_tools.sh, then ask again.",
                     {"unavailable": "ambertools"})
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    code, msg = _pick_ligand(entry, ligand, "parameterise")
    if not code:
        return _fail(msg)
    method = _pick_option(charge_method, {"bcc": 0, "gas": 0}, "bcc")
    if not method:
        return _bad_option("charge method", charge_method, ["bcc", "gas"])

    if not _given(net_charge):
        return ask_clarification(
            f"What net charge should {code} have? antechamber builds whatever charge "
            f"it is given. {_dictionary_note(code)}", [])
    charge = int(_num(net_charge, 0))

    stored = parameterize_ligand(name, entry, code, charge, method)
    if stored.get("error"):
        return _fail(f"antechamber failed on {code} in {name}: {stored['error']}",
                     {"ligand": code})
    out = [f"Parameterised {code} in {name} with GAFF2 and "
           f"{'AM1-BCC' if method == 'bcc' else 'Gasteiger'} charges, net charge "
           f"{charge:+d} (given): {Path(stored['mol2']).name} and "
           f"{Path(stored['frcmod']).name} in {Path(stored['mol2']).parent}/."]
    note = (stored.get("log") or "").splitlines()
    if note and "hydrogens were added" in note[0]:
        shift = [n for n in note[1:4] if n.startswith("To reach the stated net charge")]
        out.append(" ".join([note[0]] + shift)
                   + " Check that this is the protonation state intended.")
    if stored["guessed"]:
        out.append(f"parmchk2 guessed {len(stored['guessed'])} parameter(s) it had no "
                   f"data for — check the geometry after minimisation.")
    if method == "gas":
        out.append("Gasteiger charges are crude: fine to test a setup, not for production.")
    return _ok(" ".join(out),
               {"ligand": code, "structure": name, "net_charge": charge,
                "charge_method": method, "guessed_parameters": len(stored["guessed"])},
               files=[stored["mol2"], stored["frcmod"]],
               hints=["setup_amber to build the system with it"])


def tool_setup_amber(target: str = "", force_field: str = "ff19SB",
                     water_model: str = "", box_shape: str = "octahedron",
                     buffer: float = 12.0, salt_concentration: float = 0.15,
                     ions: str = "Na+/Cl-", temperature: float = 300.0,
                     pressure: float = 1.0, nanoseconds: float = 100.0,
                     engine: str = "pmemd.cuda") -> ToolResult:
    """
    Build an Amber system with tleap and write the run inputs.

    Topology + coordinates (solvated, neutralised, salted), the five mdin
    stages (two minimisations, heating, NPT equilibration, production) and a
    run.sh. Without tleap the run inputs are still written, and the result
    says the topology was not built.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    ff = _pick_option(force_field, sim.PROTEIN_FFS, "ff19SB")
    if not ff:
        return _bad_option("force field", force_field, sim.PROTEIN_FFS)
    water = _pick_option(water_model, sim.WATER_MODELS, sim.PROTEIN_FFS[ff]["water"])
    if not water:
        return _bad_option("water model", water_model, sim.WATER_MODELS)
    shape = _pick_option(box_shape, sim.BOX_SHAPES, "octahedron")
    if not shape:
        return _bad_option("box shape", box_shape, sim.BOX_SHAPES)
    pair = _pick_option(ions, sim.ION_PAIRS, "Na+/Cl-") or {
        "nacl": "Na+/Cl-", "na": "Na+/Cl-", "sodium": "Na+/Cl-",
        "kcl": "K+/Cl-", "k": "K+/Cl-", "potassium": "K+/Cl-",
    }.get(re.sub(r"[^a-z]", "", str(ions).lower()))
    if not pair:
        return _bad_option("ion pair", ions, sim.ION_PAIRS)
    engines = ["pmemd.cuda", "pmemd.MPI", "sander"]
    eng = _pick_option(engine, engines, "pmemd.cuda")
    if not eng:
        return _bad_option("engine", engine, engines)
    buffer_a = min(max(_num(buffer, 12.0), 8.0), 25.0)
    salt = min(max(_num(salt_concentration, 0.15), 0.0), 1.0)
    temp = _num(temperature, 300.0)
    press = _num(pressure, 1.0)
    ns = _num(nanoseconds, 100.0)

    params, missing = stored_ligand_params(name, entry)
    tleap = sim.tools_available()["tleap"]
    if tleap and missing:
        return _fail(f"Cannot build the Amber topology for {name} yet: {', '.join(missing)} "
                     f"has no parameters. Call parameterize_ligand for each (it needs the "
                     f"net charge), or prepare the structure without ligands.",
                     {"missing_parameters": list(missing)},
                     hints=[f"parameterize_ligand {c}" for c in missing])

    out = [_unprepared_note(name).strip()] if _unprepared_note(name) else []
    build = None
    if tleap:
        build = build_amber_system(name, entry, params, ff, water, shape,
                                   buffer_a, salt, pair)
        if build["ok"]:
            out.append(
                f"Built the Amber system for {name} ({ff}, {water}, {shape} box, "
                f"{buffer_a:g} Å buffer, {salt:g} M {pair}): {build['atoms']:,} atoms, "
                f"{build['residues']:,} residues, {build['waters']:,} waters, net charge "
                f"{build['charge']:+.3f}, {build['disulfides']} disulfide(s).")
            if abs(build["charge"]) > 0.01:
                out.append(f"WARNING: the system is not neutral ({build['charge']:+.3f}) — "
                           f"check the ion counts and the ligand charges.")
        else:
            errs = "; ".join(build["errors"][:3]) or "see leap.log"
            out.append(f"tleap failed to build a topology for {name}: {errs}")
    files = amber_run_files(entry, build, params, temp, press, ns, eng)
    dest = SIMULATIONS_DIR / f"{name}_amber"
    archive = write_simulation_files(files, dest)
    out.append(f"Run inputs: two minimisations, heating to {temp:g} K, NPT "
               f"equilibration at {press:g} bar, {ns:g} ns production, run.sh for "
               f"{eng}. " + _files_line(files, dest, archive))
    if not tleap:
        out.append("NO topology: AmberTools (tleap) is not installed here, so "
                   "system.prmtop/system.inpcrd were NOT built — install AmberTools "
                   "(setup_tools.sh) and ask again.")
        if missing:
            out.append(f"{', '.join(missing)} will also need parameters (parameterize_ligand).")
    data = {"structure": name, "force_field": ff, "water_model": water, "box": shape,
            "nanoseconds": ns, "temperature": temp, "topology": bool(build and build["ok"])}
    if build and build["ok"]:
        data.update({k: build[k] for k in ("atoms", "residues", "waters", "charge", "disulfides")})
        # run_agent attaches this line verbatim: qwen2.5:14b's paraphrase kept
        # the atom count and dropped the force field, net charge and the
        # disulfide count — the one number that shows S–S bonds were built.
        data["summary"] = next(o for o in out if o.startswith("Built the Amber system"))
    # Run inputs without tleap are a partial success; a tleap that ran and
    # failed is a failure, whatever else was written.
    return ToolResult(" ".join(out), not (build and not build["ok"]), data,
                      _written(files, dest, archive),
                      ["setup_oniom on this system"] if data["topology"] else None)


def tool_setup_gromacs(target: str = "", temperature: float = 300.0,
                       pressure: float = 1.0, nanoseconds: float = 100.0) -> ToolResult:
    """GROMACS .mdp files (em, nvt, npt, md). No topology — the README says how."""
    if not structures():
        return _fail(NO_STRUCTURE)
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    temp = _num(temperature, 300.0)
    press = _num(pressure, 1.0)
    ns = _num(nanoseconds, 100.0)
    files = gromacs_run_files(entry, temp, press, ns)
    dest = SIMULATIONS_DIR / f"{name}_gromacs"
    archive = write_simulation_files(files, dest)
    membrane = mem.membrane_planes(entry["path"])
    return _ok(_unprepared_note(name)
               + f"Wrote GROMACS run parameters for {name}: energy minimisation, NVT "
               f"and NPT equilibration, and {ns:g} ns production at {temp:g} K, "
               f"{press:g} bar ({'semi-isotropic, membrane' if membrane else 'isotropic'} "
               f"pressure coupling). " + _files_line(files, dest, archive)
               + " No GROMACS topology was made: PARORA does not build one. README.txt "
               "has the commands — pdb2gmx on the prepared PDB, or convert an Amber "
               "topology (setup_amber) with ParmEd/acpype.",
               {"structure": name, "nanoseconds": ns, "temperature": temp,
                "pressure": press, "membrane": bool(membrane), "topology": False},
               files=_written(files, dest, archive))


def tool_setup_rosetta_docking(target: str = "", ligand: str = "",
                               ligand_chain: str = "X", nstruct: int = 100) -> ToolResult:
    """RosettaLigand docking job files. Written, not run: Rosetta is not installed."""
    if not structures():
        return _fail(NO_STRUCTURE)
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    code, msg = _pick_ligand(entry, ligand, "dock")
    if not code:
        return _fail(msg)
    chain = (str(ligand_chain or "X").strip() or "X")[:1].upper()
    n = min(max(int(_num(nstruct, 100)), 1), 100000)
    files = rosetta_job_files(name, entry, code, chain, n)
    dest = SIMULATIONS_DIR / f"{name}_rosetta"
    archive = write_simulation_files(files, dest)
    out = [f"Wrote RosettaLigand docking files for {code} in {name} (ligand chain "
           f"{chain}, {n} output structures). " + _files_line(files, dest, archive),
           "Rosetta is not installed here, so the job is written, not run — "
           "README.txt has the commands."]
    if f"{code}.mol2" not in files:
        out.append(f"No {code}.mol2 yet: params_command.txt needs one "
                   f"(parameterize_ligand makes it).")
    prepared = state.prepared.get(re.sub(r"_PREP$", "", name, flags=re.I))
    if not prepared or prepared.get("profile") != "rosetta":
        out.append("Prepare it with the rosetta profile first: mixed deposited and "
                   "rebuilt hydrogens cause duplicate-atom errors.")
    return _ok(" ".join(out),
               {"structure": name, "ligand": code, "ligand_chain": chain, "nstruct": n,
                "has_mol2": f"{code}.mol2" in files, "run": False},
               files=_written(files, dest, archive))


def _region_keys(path, code: str, radius: float, center_keys=None) -> list:
    if radius <= 0:
        return []
    near = (qm.residues_near(path, center_keys=center_keys, radius=radius) if center_keys
            else qm.residues_near(path, center_codes=[code], radius=radius))
    return [key for key, _, _ in near]


def _copy_keys(path, code: str) -> list:
    """Residue keys of every copy of component `code`, in file order."""
    atoms = mz.read_atoms(path)
    keys = []
    for key, res in zip(qm.residue_keys(atoms), atoms["resname"]):
        if res.upper() == code and key not in keys:
            keys.append(key)
    return keys


def _residue_names(region: dict, limit: int = 25) -> str:
    names = [f"{res}{key[1]}{key[2]}({key[0]})" for key, res in region["residues"]]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def tool_setup_qm(target: str = "", center: str = "", chain: str = "",
                  radius: float = 4.0,
                  side_chains_only: bool = True, charge=None, multiplicity: int = 1,
                  method: str = "B3LYP-D3", basis: str = "6-31G(d)",
                  job: str = "opt freq", solvent: str = "none", cores: int = 8,
                  memory_gb: int = 16) -> ToolResult:
    """
    Cut a QM cluster model around a ligand and write Gaussian/ORCA/Psi4 inputs.

    Charge: the user's number, else ask — quoting the residues' formal charge
    sum and the dictionary's value for the ligand, never adding them up
    silently. Several copies
    of the ligand (4HHB's four hemes) and no chain given → ask which one.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    name, entry = simulation_target(target)
    if not entry:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + (", ".join(x["pdb_id"] for x in structures()) or "none") + ".")
    code, msg = _pick_ligand(entry, center, "centre the QM region on")
    if not code:
        return _fail(msg)
    meth = _pick_option(method, qm.METHODS, "B3LYP-D3")
    if not meth:
        return _bad_option("method", method, qm.METHODS)
    bas = _pick_option(basis, qm.BASIS_SETS, "6-31G(d)")
    if not bas:
        return _bad_option("basis set", basis, qm.BASIS_SETS)
    jb = _pick_option(job, qm.JOB_TYPES, "opt freq")
    if not jb:
        return _bad_option("job type", job, qm.JOB_TYPES)
    solv = _pick_option(solvent, qm.SOLVENT_MODELS, "none")
    if not solv:
        return _bad_option("solvent model", solvent, qm.SOLVENT_MODELS)
    r = min(max(_num(radius, 4.0), 0.0), 12.0)

    copies = _copy_keys(entry["path"], code)
    ch = str(chain or "").strip().upper()
    if ch == "ALL" or len(copies) <= 1:
        keys = None
    elif ch:
        keys = [k for k in copies if str(k[0]).upper() == ch]
        if not keys:
            return _fail(f"Error: {code} in {name} is in chain(s) "
                         f"{', '.join(sorted({str(k[0]) for k in copies}))}, not {ch}.")
    else:
        opts = [{"label": f"{code} {k[1]}{k[2]} in chain {k[0]}",
                 "meaning": f"use the {code} copy in chain {k[0]}"} for k in copies[:4]]
        opts.append({"label": f"All {len(copies)} copies together",
                     "meaning": f"use all copies of {code} (chain='all')"})
        return ask_clarification(
            f"{name} has {len(copies)} copies of {code}. Which one should the QM "
            f"region be built around?", opts)

    region = build_qm_region(name, entry, [code] if keys is None else [],
                             _region_keys(entry["path"], code, r, keys),
                             bool(side_chains_only), center_keys=keys)
    if not _given(charge):
        return ask_clarification(
            f"What total charge should the QM region around {code} have? Its "
            f"{len(region['residues'])} residues carry {region['charge']:+d} at neutral "
            f"pH; {code}'s own charge is not in that sum. {_dictionary_note(code)}", [])
    total = int(_num(charge, 0))
    charge_note = f"charge {total:+d} (given)"
    mult = max(int(_num(multiplicity, 1)), 1)

    files = qm_input_files(region, total, mult, meth, bas, jb, solv,
                           max(int(_num(cores, 8)), 1), max(int(_num(memory_gb, 16)), 1),
                           True)
    dest = SIMULATIONS_DIR / f"{name}_qm"
    dest.mkdir(parents=True, exist_ok=True)
    files["region.pdb"] = Path(qm.region_pdb(region, dest / "region.pdb"))
    archive = write_simulation_files(files, dest)
    where = f" in chain {ch}" if keys else (f" (all {len(copies)} copies)" if len(copies) > 1 else "")
    out = [f"Built a QM cluster model of {name} around {code}{where} "
           f"({'residues within ' + format(r, 'g') + ' Å' if r else 'the ligand alone'}, "
           f"{'side chains only' if side_chains_only else 'whole residues'}): "
           f"{len(region['atoms'])} atoms incl. {len(region['links'])} link hydrogens, "
           f"formula {region['formula']}, {charge_note}, multiplicity {mult}."]
    if region["residues"]:
        out.append(f"Residues: {_residue_names(region)}.")
    out.append(f"Level: {meth}/{bas}, job '{jb}', solvent {solv}, link atoms frozen. "
               + _files_line(files, dest, archive))
    out += [f"Caution: {w}" for w in region["warnings"]]
    return _ok(" ".join(out),
               {"structure": name, "center": code, "chain": ch or None, "radius": r,
                "atoms": len(region["atoms"]), "link_atoms": len(region["links"]),
                "formula": region["formula"], "charge": total, "multiplicity": mult,
                "method": meth, "basis": bas, "job": jb,
                "residues": [f"{res}{key[1]}{key[2]}({key[0]})"
                             for key, res in region["residues"]]},
               files=_written(files, dest, archive))


def tool_setup_oniom(center: str = "", radius: float = 4.0,
                     side_chains_only: bool = True, mm_radius: float = 15.0,
                     method: str = "B3LYP/6-31G(d):Amber",
                     embedding: str = "electronic", job: str = "opt",
                     charge=None, multiplicity: int = 1, cores: int = 8) -> ToolResult:
    """
    A Gaussian ONIOM (QM/MM) input on the Amber system built by setup_amber.

    MM atom types and charges come from that topology, so it must exist.
    """
    build = state.amber_build
    if not (build and build.get("ok")):
        return _fail("Cannot set up ONIOM yet: it needs an Amber topology for the MM "
                     "layer's atom types and charges. Build one first with setup_amber "
                     "(needs AmberTools and, for a ligand, parameterize_ligand).",
                     hints=["setup_amber"])
    meth = _pick_option(method, oniom.ONIOM_METHODS, "B3LYP/6-31G(d):Amber")
    if not meth:
        return _bad_option("ONIOM method", method, oniom.ONIOM_METHODS)
    emb = _pick_option(embedding, oniom.EMBEDDING, "electronic")
    if not emb:
        return _bad_option("embedding", embedding, oniom.EMBEDDING)
    jb = _pick_option(job, ["opt", "sp", "opt freq"], "opt")
    if not jb:
        return _bad_option("job type", job, ["opt", "sp", "opt freq"])
    leap_pdb, paired, err = oniom_pairing(build)
    if err:
        return _fail(f"Cannot set up ONIOM: {err}")
    code, msg = _pick_ligand({"path": str(leap_pdb), "pdb_id": build.get("name", "")},
                             center, "put in the QM layer")
    if not code:
        return _fail(msg)
    r = min(max(_num(radius, 4.0), 0.0), 12.0)
    sphere = min(max(_num(mm_radius, 15.0), 0.0), 30.0)
    model = build_oniom_model(build, paired, [code], _region_keys(leap_pdb, code, r),
                              bool(side_chains_only), sphere)
    layered = model["layered"]
    q = int(_num(charge, 0)) if _given(charge) else int(round(layered["charge_high"]))
    mult = max(int(_num(multiplicity, 1)), 1)
    files = oniom_input_files(model, meth, emb, jb, q, mult,
                              max(int(_num(cores, 8)), 1), True)
    dest = SIMULATIONS_DIR / f"{build.get('name', 'system')}_oniom"
    archive = write_simulation_files(files, dest)
    n_copies = len(_copy_keys(leap_pdb, code))
    return _ok(f"Built an ONIOM model on {build.get('name')}'s Amber system around {code}"
            f"{f' (all {n_copies} copies are in the QM layer)' if n_copies > 1 else ''}: "
            f"{layered['high']} QM atoms, {layered['low']} MM atoms "
            f"({'MM layer within ' + format(sphere, 'g') + ' Å' if sphere else 'whole system'}), "
            f"{layered['dropped']} left out, {len(model['boundary'])} link atoms. "
            f"{meth}, {emb} embedding, job '{jb}', QM charge {q:+d} "
            f"({'given' if _given(charge) else 'from the topology partial charges'}), "
            f"multiplicity {mult}, MM layer frozen. Residue numbers are leap's (from 1). "
            + _files_line(files, dest, archive),
               {"structure": build.get("name"), "center": code, "copies": n_copies,
                "qm_atoms": layered["high"], "mm_atoms": layered["low"],
                "left_out": layered["dropped"], "link_atoms": len(model["boundary"]),
                "method": meth, "embedding": emb, "job": jb, "charge": q,
                "charge_given": _given(charge), "multiplicity": mult},
               files=_written(files, dest, archive))


__all__ = [n for n in list(globals()) if not n.startswith("__")]
