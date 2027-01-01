# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S14 tools: conservation, docking, structure prediction, ddG, literature.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.mutation import *  # noqa: F401,F403


# ── S14.1 Conservation (MMseqs2) ─────────────────────────────────────────────

@rt.cache_data(show_spinner=False)
def _cached_conservation(sequence: str, database: str, schema: int):
    """Homology search + per-position conservation; database/schema bust the cache."""
    return cons.score_sequence(sequence)


def _conservation_layers(entry: dict, chain: str, grades: dict) -> int:
    """
    Colour the chain by conservation grade: one layer per grade, ConSurf palette.

    NGL has no per-residue colour scheme to hand a list of values to, so each
    grade becomes its own representation over the residues that scored it.
    """
    reps = [r for r in state.representations
            if not str(r.get("_sel_name", "")).startswith("conservation")]
    by_grade = {}
    for (ch, resseq, icode), grade in grades.items():
        if ch == chain and grade:
            by_grade.setdefault(grade, []).append((ch, resseq, icode))
    for grade in sorted(by_grade):
        reps.append({"id": uuid.uuid4().hex[:8], "type": "cartoon",
                     "selection": keys_to_ngl(by_grade[grade]),
                     "color": cons.GRADE_COLORS[grade], "transparency": 0.0,
                     "visible": True, "sid": entry["sid"],
                     "_sel_name": f"conservation{grade}"})
    state.representations = reps
    return len(by_grade)


def tool_score_conservation(chain: str = "", color: bool = True,
                            max_residues: int = 12) -> ToolResult:
    """
    Score every residue of a chain for evolutionary conservation, and colour by it.

    Method: MMseqs2 searches the chain's observed sequence against a local
    UniProtKB/Swiss-Prot database; the homologs are stacked on the query and
    each position is scored by Jensen-Shannon divergence from the BLOSUM62
    background (Capra & Singh 2007), sequence-weighted and gap-penalised.
    Grades 1-9 are ranks WITHIN this chain (9 = most conserved ninth), the
    ConSurf convention — not absolute thresholds, so "grade 9" means "among
    the most conserved here", never "invariant in all life".

    Conservation says a position is under selection; it does not say what
    for. A conserved residue may be catalytic, structural, or an interface
    — the structure, contacts and pockets say which.

    Args:
        chain       : Chain id, e.g. "A". Empty picks the only protein chain,
                      or asks when the chains differ.
        color       : Colour the chain by grade in the viewer (ConSurf palette).
        max_residues: How many most- and least-conserved residues to list (1-30).

    Returns:
        A plain-text report, a NEEDS USER CHOICE question, or why the search
        could not run.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    if not cons.available():
        return _fail(cons.unavailable_reason(), {"unavailable": "mmseqs2"})
    use, err = _pick_chain(entry, chain, "score conservation")
    if err:
        return err
    try:
        max_residues = max(1, min(int(max_residues), 30))
    except (TypeError, ValueError):
        max_residues = 12

    tokens, index_of, notes = esm.chain_sequence(entry["path"], use)
    sequence = "".join(t or "X" for t in tokens)
    with rt.spinner("Searching for homologs with MMseqs2…"):
        ok, msg, res = _cached_conservation(sequence, cons.database_name(),
                                            cons.SCHEMA_VERSION)
    if not ok:
        return _fail(msg)

    # Back from sequence positions to the numbering the user sees.
    where = {idx: key for key, idx in index_of.items()}
    scored = []
    grades = {}
    for idx, (score, grade) in enumerate(zip(res["scores"], res["grades"])):
        key = where.get(idx)
        if key is None or score is None:
            continue
        resseq, icode = key
        one = res["residues"][idx]
        grades[(use, resseq, icode)] = grade
        scored.append({"resseq": resseq, "icode": icode, "one": one, "score": score,
                       "grade": grade, "covered": res["covered"][idx],
                       "label": f"{one}{resseq}{icode}"})
    if not scored:
        return _fail(f"No position of chain {use} had enough homologous coverage to score "
                     f"({res['n_hits']} homolog(s) found).")

    by_score = sorted(scored, key=lambda r: -r["score"])
    top = by_score[:max_residues]
    bottom = by_score[-max_residues:]
    names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
    who = f" ({names[use]})" if names.get(use) else ""
    mean = sum(r["score"] for r in scored) / len(scored)
    # What a grade means, in this tool's own words — carried verbatim into a
    # research report through data["interpretation"] (T3), never paraphrased.
    # The summary text is unchanged: same sentence, same place.
    _grades_mean = (
        f"Grades 1-9 rank positions WITHIN this chain: 9 = the most conserved ninth of "
        f"chain {use}, 1 = the most variable ninth. They are relative, so a grade 9 in a "
        "fast-evolving protein need not be conserved in absolute terms.")
    lines = [
        f"Evolutionary conservation of {entry['pdb_id']} chain {use}{who} — MMseqs2 "
        f"homology search against {res['database']}, scored by Jensen-Shannon divergence "
        "(Capra & Singh 2007). A sequence-alignment measure, computed here, not a "
        "measurement and not a function assignment.",
        f"{res['n_hits']} homolog(s) aligned; {len(scored)} of {len(tokens)} positions "
        f"scored (the rest had too little coverage). Mean score {mean:.2f} "
        "(0 = no more conserved than background, 1 = invariant across the homologs).",
        _grades_mean,
        "",
        f"Most conserved ({len(top)}): " + ", ".join(
            f"{r['label']} (grade {r['grade']}, {r['score']:.2f})" for r in top),
        f"Least conserved ({len(bottom)}): " + ", ".join(
            f"{r['label']} (grade {r['grade']}, {r['score']:.2f})" for r in reversed(bottom)),
    ]
    if res["top_hits"]:
        lines.append("Closest homologs: " + "; ".join(
            f"{h['name']} ({h['target']}, {h['identity']:.0%} identity)"
            for h in res["top_hits"][:3]))
    caveats = []
    if res["low_depth"]:
        caveats.append(f"LOW CONFIDENCE: only {res['n_hits']} homolog(s) were found, which is "
                       "too few for a stable conservation estimate")
    caveats.append("the score depends on which homologs the database holds, so a family with "
                   "few sequenced members scores differently from a well-sampled one")
    caveats.extend(notes)
    _caveat_line = "Caveats: " + "; ".join(caveats) + "."
    lines.append(_caveat_line)

    state.conservation = {
        "path": entry["path"], "pdb_id": entry["pdb_id"], "chain": use,
        "grades": grades, "scores": {(use, r["resseq"], r["icode"]): r["score"] for r in scored},
        "database": res["database"], "n_hits": res["n_hits"]}
    if color:
        n = _conservation_layers(entry, use, grades)
        lines.append(f"Coloured chain {use} by conservation grade in the viewer "
                     f"({n} grade(s) present): turquoise = variable, white = average, "
                     "maroon = conserved, the ConSurf palette.")
    data = {"pdb_id": entry["pdb_id"], "chain": use, "database": res["database"],
            "n_homologs": res["n_hits"], "scored": len(scored),
            "mean_score": round(mean, 2), "low_confidence": bool(res["low_depth"]),
            "most_conserved": [{"residue": r["label"], "grade": r["grade"],
                                "score": r["score"]} for r in top],
            "least_conserved": [{"residue": r["label"], "grade": r["grade"],
                                 "score": r["score"]} for r in reversed(bottom)],
            "interpretation": [_grades_mean, _caveat_line],
            "summary": (f"{len(scored)} positions of chain {use} scored from "
                        f"{res['n_hits']} homologs; most conserved: "
                        + ", ".join(r["label"] for r in top[:5]))}
    return _ok("\n".join(lines), data,
               hints=["highlight conserved", "find_pockets", "find_contacts"])


def _conserved_target(spec: str):
    """
    Residue keys of 'conserved' / 'grade 9' from the last conservation run:
    (keys, label), (None, error), or (None, None) when spec is not about it.
    """
    spec = spec.strip()
    if not re.search(r"conserv|variab|grade", spec, re.I):
        return None, None
    # qwen2.5:14b names the chain every way (S18 eval): "chain B and grade >= 9",
    # "conserved residues on chain A", "grade 1-3 and chain A", and the chain
    # re-injection turns some into "A/grade 1-3 and". The chain must be the one
    # conservation was scored on; a comparison or range picks grades.
    chain = None
    m_c = re.match(r"(?:chain\s+([A-Za-z0-9])\s+(?:and\s+)?|([A-Za-z0-9])\s*/\s*)", spec, re.I)
    if m_c:
        chain, spec = (m_c.group(1) or m_c.group(2)), spec[m_c.end():]
    m_c = re.search(r"\s+(?:(?:and|on|in|of|for)\s+)?(?:the\s+)?chain\s+([A-Za-z0-9])\s*$",
                    spec, re.I)
    if m_c:
        chain, spec = chain or m_c.group(1), spec[:m_c.start()]
    spec = re.sub(r"\s+(?:and|or)\s*$", "", spec.strip(), flags=re.I)
    m = re.fullmatch(r"(?:the\s+)?(?:most\s+)?(?:highly\s+)?conserved(?:\s+residues?)?"
                     r"|grades?\s*(>=|=>|==|=|>|<=|=<|<)?\s*#?\s*([1-9])"
                     r"(?:\s*(?:-|–|to|through)\s*([1-9]))?"
                     r"|(?:the\s+)?(?:most\s+)?(?:highly\s+)?variable(?:\s+residues?)?",
                     spec, re.I)
    if not m:
        return None, None
    entry, found = active_structure(), state.get("conservation")
    if not found or not entry or found["path"] != entry["path"]:
        return None, ("Conservation has not been scored for this structure yet — run "
                      "score_conservation first.")
    if chain and chain.upper() != str(found["chain"]).upper():
        return None, (f"Conservation was scored for chain {found['chain']}, not chain "
                      f"{chain} — run score_conservation on that chain first.")
    if m.group(2):
        n, op = int(m.group(2)), m.group(1) or ""
        if m.group(3):
            lo, hi = sorted((n, int(m.group(3))))
            wanted = set(range(lo, hi + 1))
        elif op in (">=", "=>", ">"):
            wanted = set(range(n + 1 if op == ">" else n, 10))
        elif op in ("<=", "=<", "<"):
            wanted = set(range(1, n if op == "<" else n + 1))
        else:
            wanted = {n}
        label = (f"grade {min(wanted)}" if len(wanted) == 1
                 else f"grades {min(wanted)}-{max(wanted)}")
    elif re.match(r"(?:the\s+)?(?:most\s+)?(?:highly\s+)?variable", spec, re.I):
        wanted, label = {1, 2}, "the most variable residues (grades 1-2)"
    else:
        wanted, label = {8, 9}, "the most conserved residues (grades 8-9)"
    keys = [k for k, g in found["grades"].items() if g in wanted]
    if not keys:
        return None, f"No residue of {found['pdb_id']} chain {found['chain']} is {label}."
    return keys, f"{label} of chain {found['chain']} ({len(keys)} residues)"


# ── S14.2 Docking (AutoDock Vina) ────────────────────────────────────────────

def _in_box(point, center, size) -> bool:
    """Is a point inside the docking box?"""
    return all(abs(float(p) - float(c)) <= float(s) / 2 for p, c, s in zip(point, center, size))


def _deposited_code(query: str, entry: dict, box_for_resname) -> str:
    """
    The resname this file holds for the molecule about to be docked, if it
    holds it at all: a component code as typed, else the name resolved through
    the file's own HETNAM/HETSYN records ('erlotinib' → AQ4).
    """
    q = (query or "").strip()
    if not q:
        return ""
    if re.fullmatch(r"[A-Za-z0-9]{1,3}", q) and box_for_resname(q.upper())[0] is not None:
        return q.upper()
    return (_ligand_by_name(q, entry) or "").upper()


def _dock_site(entry: dict, site: str, ligand_code: str):
    """
    Where to dock: (center, size, crystal_resname, label) or (None, ..., result).

    "pocket N" uses that fpocket pocket's lining residues; a hetero code or
    "the ligand" uses that group's own box (and scores the top pose against
    its deposited coordinates); nothing named falls back to the file's one
    ligand, else the best druggable pocket, else asks.
    """
    atoms_text = Path(entry["path"]).read_text(errors="replace").splitlines(True)
    spec = (site or "").strip()

    def box_for_resname(code: str):
        lines = [l for l in atoms_text if l.startswith(("ATOM  ", "HETATM"))
                 and l[17:20].strip().upper() == code.upper()]
        if not lines:
            return None, None
        return dk.box_around(lines)

    if spec:
        keys, err = _pocket_target(spec)
        if keys is not None:
            atoms = _atoms_of(entry)
            wanted = {(c, r, i) for c, r, i in keys}
            pts = [atoms["xyz"][idx] for idx in range(len(atoms["resseq"]))
                   if (atoms["chain"][idx], atoms["resseq"][idx],
                       atoms["icode"][idx]) in wanted]
            center, size = dk.box_from_points(pts)
            if center is None:
                return None, None, "", _fail(f"Could not work out a box for '{spec}'.")
            label = f"{err.split(' (')[0]} (fpocket)"
            # That pocket may BE the site of the deposited copy of this very
            # molecule: fpocket searches a protein-only copy, so erlotinib's
            # own pocket in 1M17 comes back as "pocket 2" and docking it there
            # left the deposited AQ4 sitting in the receptor and reported no
            # redock RMSD — throwing away the one honest check this target
            # offers. The requested box is kept; the deposited copy becomes
            # the reference (and is taken out of the receptor downstream).
            code = _deposited_code(ligand_code, entry, box_for_resname)
            if code:
                here, _ = box_for_resname(code)
                if here is not None and _in_box(here, center, size):
                    return center, size, code, (f"{err.split(' (')[0]} (fpocket, holding the "
                                                f"deposited {code})")
            return center, size, "", label
        if err:
            # "dock benzamidine into its own binding site" became site='pocket 1'
            # before any find_pockets ran (S18 eval). When the ligand being
            # docked is bound in this file, its own site is what was meant —
            # a redock, reported as such — rather than a failed step.
            if ligand_code and "find_pockets first" in err:
                code = ligand_code.strip().upper()
                center, size = box_for_resname(code)
                if center is None:                  # a name: "benzamidine" → BEN
                    code = _ligand_by_name(ligand_code, entry) or ""
                    center, size = box_for_resname(code) if code else (None, None)
                if center is not None:
                    return center, size, code, (f"the site of {code} in this file ('{spec}' "
                                                "was asked, but no pockets have been found yet)")
            return None, None, "", _fail(err)
        code, msg = _generic_ligand(spec, "dock into the site of")
        if code is None and msg is not None:
            return None, None, "", _fail(msg)
        code = (code or spec).strip().upper()
        center, size = box_for_resname(code)
        if center is None:
            return None, None, "", _fail(
                f"'{site}' names nothing in {entry['pdb_id']} to centre the box on. Name a "
                "bound group of this file, or 'pocket N' after find_pockets.",
                hints=["find_pockets", "describe_structure"])
        return center, size, code, f"the site of {code} in this file"

    summary = structure_summary() or {}
    comps = [c for c in (summary.get("components") or [])
             if c.get("category") in ("ligand", "cofactor")]
    if len(comps) == 1:
        code = comps[0]["code"]
        center, size = box_for_resname(code)
        if center is not None:
            return center, size, code, f"the site of {code} in this file"
    found = state.get("pockets")
    pockets = (found or {}).get("by_rank") if (found or {}).get("path") == entry["path"] else None
    if not comps and pockets:
        best = max(pockets.values(), key=lambda p: p.get("drug_score", 0))
        return (list(best["center"]),
                [dk.MIN_BOX + 6] * 3, "", f"pocket {best['rank']} (fpocket, most druggable)")
    options = []
    for c in comps[:4]:
        options.append({"label": f"The site of {c['code']} "
                                 f"({srep.pretty_chemical(c.get('name') or '') or c['code']})",
                        "meaning": f"dock into the site of {c['code']}"})
    if pockets:
        for p in sorted(pockets.values(), key=lambda p: -p.get("drug_score", 0))[:2]:
            options.append({"label": f"Pocket {p['rank']} (druggability "
                                     f"{p.get('drug_score', 0):.2f})",
                            "meaning": f"dock into pocket {p['rank']}"})
    if not options:
        return None, None, "", _fail(
            f"{entry['pdb_id']} has no bound ligand to centre a docking box on, and no "
            "pockets have been detected yet. Run find_pockets first, then dock into one.",
            hints=["find_pockets"])
    return None, None, "", ask_clarification(
        "Where should the ligand be docked?", options)


DOCKING_DIR = Path("./docking")


def tool_dock_ligand(ligand: str, site: str = "", exhaustiveness: int = 0,
                     poses: int = 0, keep_cofactors: bool = True) -> ToolResult:
    """
    Dock a small molecule into a site of the loaded structure with AutoDock Vina.

    Runs the docking here — receptor preparation (Meeko), 3D ligand from
    SMILES (RDKit), search and scoring (Vina 1.2) — and writes the poses plus
    a complex PDB of the top pose, which is added to the viewer.

    The score is Vina's scoring function in kcal/mol: an empirical estimate,
    NOT a measured affinity, not a free energy, and its RANKING of poses is
    unreliable — redocking erlotinib into 1M17 finds the crystal pose but
    scores another one slightly better. When the site's own ligand is
    redocked, the report gives each pose's RMSD to the deposited coordinates,
    which is the honest check of whether docking worked on this target.

    Args:
        ligand        : What to dock — a SMILES string, a PDB chemical
                        component code ("AQ4"), or a name ("erlotinib",
                        looked up at PubChem).
        site          : Where — "pocket 3" (after find_pockets), a bound
                        group's code ("BEN"), or empty to use the file's own
                        ligand site / ask.
        exhaustiveness: Vina search effort (1-64; default 16). More is slower
                        and finds low-energy poses more reliably.
        poses         : How many poses to keep (1-20; default 9).
        keep_cofactors: Keep cofactors, metals and other hetero groups as part
                        of the receptor (water is always removed).

    Returns:
        A plain-text report of the poses and the files written, a NEEDS USER
        CHOICE question, or why docking could not run.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    if not dk.available():
        return _fail(dk.UNAVAILABLE, {"unavailable": "vina"})
    if not (ligand or "").strip():
        return _fail("Name the molecule to dock — a SMILES string, a PDB component code "
                     "(for example AQ4), or a chemical name.")
    with rt.spinner("Resolving the ligand…"):
        lig = dk.resolve_ligand(ligand)
    if not lig["smiles"]:
        return _fail(f"Could not work out what '{ligand}' is — it is not a SMILES string, a "
                     "PDB chemical component code, or a name PubChem knows. Give a SMILES "
                     "string to dock it anyway.")
    center, size, crystal_code, label = _dock_site(entry, site, lig["query"])
    if center is None:
        return label if isinstance(label, ToolResult) else _fail(str(label))

    try:
        ex = int(exhaustiveness) or dk.DEFAULT_EXHAUSTIVENESS
    except (TypeError, ValueError):
        ex = dk.DEFAULT_EXHAUSTIVENESS
    ex = max(1, min(ex, 64))
    try:
        n_poses = int(poses) or dk.DEFAULT_POSES
    except (TypeError, ValueError):
        n_poses = dk.DEFAULT_POSES
    n_poses = max(1, min(n_poses, 20))

    keep = []
    if keep_cofactors:
        summary = structure_summary() or {}
        keep = [c["code"] for c in (summary.get("components") or [])
                if c["code"].upper() != (crystal_code or "").upper()]
    receptor, crystal = dk.split_receptor(entry["path"], keep, crystal_code)
    if not receptor:
        return _fail(f"No receptor atoms left in {entry['pdb_id']} to dock into.")
    # The pose is named after the molecule being docked, not after whatever
    # occupies the site: docking aspirin into AQ4's pocket wrote a pose
    # labelled AQ4.
    code = (re.sub(r"[^A-Za-z0-9]", "", lig["query"])[:3].upper()
            or (lig["name"] or "LIG")[:3].upper())
    # The deposited coordinates always go to the worker, which decides
    # whether they are the same molecule by matching the graph (RDKit's
    # AssignBondOrdersFromTemplate) and returns no RMSD when they are not.
    # Comparing the names here instead made "dock benzamidine back into this
    # structure" miss its own crystal pose, because the ligand resolved
    # through PubChem as "benzamidine" while the file calls it BEN.
    out_dir = DOCKING_DIR / f"{entry['pdb_id']}_{code}"
    with rt.spinner(f"Docking with AutoDock Vina (exhaustiveness {ex})…"):
        ok, msg, res = dk.run_docking(receptor, lig["smiles"], center, size, out_dir,
                                      crystal_lines=crystal, resname=code,
                                      exhaustiveness=ex, n_poses=n_poses)
    if not ok:
        return _fail(msg)

    best = res["poses"][0]
    name = lig["name"] or lig["query"]
    source = {"pdb": "PDB chemical component", "pubchem": "PubChem",
              "given": "the SMILES you gave"}.get(lig["source"], lig["source"])
    volume = size[0] * size[1] * size[2]
    lines = [
        f"Docked {name} into {label} of {entry['pdb_id']} — AutoDock Vina "
        f"{dk.vina_version()}, exhaustiveness {ex}, {len(res['poses'])} poses kept.",
        f"Ligand: {name} ({source}), SMILES {lig['smiles']}, "
        f"{res['ligand_heavy_atoms']} heavy atoms, {res['rotatable_bonds']} rotatable bonds.",
        f"Box: centre ({', '.join(f'{c:.1f}' for c in center)}), size "
        f"{' × '.join(f'{s:.0f}' for s in size)} Å ({volume:.0f} Å³).",
        f"Best score: {best['score']:.2f} kcal/mol.",
        "",
        "Poses (Vina score, kcal/mol; more negative = better scored):",
    ]
    for p in res["poses"]:
        extra = ("" if p["crystal_rmsd"] is None
                 else f", RMSD to the deposited {crystal_code} pose {p['crystal_rmsd']:.2f} Å")
        lines.append(f"  pose {p['pose']}: {p['score']:.2f}{extra}")
    redock = [p for p in res["poses"] if p["crystal_rmsd"] is not None]
    verdict = ""
    if redock:
        near = [p for p in redock if p["crystal_rmsd"] <= dk.GOOD_RMSD]
        top_rmsd = redock[0]["crystal_rmsd"]
        if top_rmsd <= dk.GOOD_RMSD:
            verdict = (f"REDOCK CHECK: the best-scored pose reproduces the deposited "
                       f"{crystal_code} pose ({top_rmsd:.2f} Å, within the usual {dk.GOOD_RMSD} Å "
                       "criterion), so docking works on this site.")
        elif near:
            verdict = (f"REDOCK CHECK: the deposited {crystal_code} pose is reproduced at pose "
                       f"{near[0]['pose']} ({near[0]['crystal_rmsd']:.2f} Å), but the scoring "
                       f"function ranks pose 1 ({top_rmsd:.2f} Å away) above it — the search "
                       "found the right pose and the score did not pick it. Treat the pose "
                       "ranking here as unreliable.")
        else:
            verdict = (f"REDOCK CHECK: no pose comes within {dk.GOOD_RMSD} Å of the deposited "
                       f"{crystal_code} pose (closest {min(p['crystal_rmsd'] for p in redock):.2f} "
                       "Å), so docking did NOT reproduce the known answer on this site. Scores "
                       "for other ligands here deserve the same doubt.")
        lines += ["", verdict]
    if res["deleted_residues"]:
        lines.append(f"Receptor preparation deleted {len(res['deleted_residues'])} residue(s) "
                     f"it could not type: {', '.join(res['deleted_residues'][:8])}.")

    files = [res["files"]["complex"], res["files"]["poses_sdf"], res["files"]["poses_pdbqt"]]
    pose_path = Path(res["files"]["complex"])
    pose_only = pose_path.with_name("top_pose.pdb")
    pose_only.write_text("".join(l + "\n" for l in pose_path.read_text().splitlines()
                                 if l.startswith("HETATM") and l[17:20].strip().upper()
                                 == code.upper()) + "END\n")
    files.append(str(pose_only))
    label_id = f"{entry['pdb_id']}_{code}_POSE"
    register_structure(label_id, pose_only, source="local", make_active=False)
    state.representations.append({
        "id": uuid.uuid4().hex[:8], "type": "ball+stick", "selection": "all",
        "color": "magenta", "transparency": 0.0, "visible": True,
        "sid": find_structure(label_id)["sid"], "_sel_name": "docked_pose"})
    # What a Vina score is and is not, in this tool's own words — carried
    # verbatim into a research report (T3, with the redock verdict beside it).
    # The summary text is unchanged: same sentence, same place.
    _score_means = ("How to read this: a Vina score is an empirical scoring-function estimate, "
                    "not a measured affinity and not a binding free energy; differences under "
                    "about 1 kcal/mol mean little, and scores for different ligands are only "
                    "roughly comparable. Nothing here says the molecule actually binds.")
    lines += ["",
              f"The top pose is in the viewer as {label_id} (ball+stick, magenta), in the same "
              f"frame as {entry['pdb_id']}. Files written under {out_dir}/ "
              "(complex_top_pose.pdb, poses.sdf, poses.pdbqt).",
              _score_means]
    data = {"pdb_id": entry["pdb_id"], "ligand": name, "smiles": lig["smiles"],
            "ligand_source": lig["source"], "site": label, "center": center, "size": size,
            "exhaustiveness": ex, "best_score": best["score"], "poses": res["poses"],
            "redock": bool(redock), "redock_verdict": verdict,
            "crystal_ligand": crystal_code if redock else None,
            "engine": f"Vina {dk.vina_version()}",
            "model_prediction": True,
            "interpretation": ([verdict] if verdict else []) + [_score_means],
            "summary": (f"{name} docked into {label}: best Vina score "
                        f"{best['score']:.2f} kcal/mol"
                        + (f"; top-pose RMSD to {crystal_code} "
                           f"{redock[0]['crystal_rmsd']:.2f} Å" if redock else "")
                        # The pose's structure id belongs in the one line that
                        # is carried forward: a later step asked for contacts
                        # of 'ERL_POSE', a name it made up from the summary.
                        + f"; top pose loaded as {label_id}")}
    return _ok("\n".join(lines), data, files=files,
               hints=[f"find_contacts {code}", f"highlight {code}"])


# ── S14.3 Structure prediction (ESMFold) ─────────────────────────────────────

def tool_predict_structure(sequence: str = "", protein: str = "", name: str = "",
                           organism: str = "human") -> ToolResult:
    """
    Predict a structure from sequence with ESMFold, locally, when no
    experimental or AlphaFold DB model exists.

    ESMFold (Lin et al. 2023) folds one sequence with a language model — no
    MSA, no templates, nothing uploaded. pLDDT (the model's own per-residue
    confidence, 0-100) goes into the B-factor column, so "color by bfactor"
    shows confidence, exactly as for an AlphaFold model.

    Prefer a real structure: fetch_structure for a PDB entry, load_protein
    (which already falls back to the AlphaFold DB) for a named protein. This
    tool is for a sequence with neither — a construct, a designed protein, a
    mutant, or an organism nobody has deposited.

    Args:
        sequence: The sequence to fold (plain or FASTA). Up to 700 residues.
        protein : A protein name to take the UniProt sequence from, when no
                  sequence is given.
        name    : Label for the model in the viewer; defaults to the protein
                  name or "MODEL".
        organism: Organism for the protein lookup.

    Returns:
        A plain-text report of the model and its confidence, or why the
        prediction could not run.
    """
    if not ef.available():
        return _fail(ef.unavailable_reason(), {"unavailable": "esmfold"})
    seq, note = ef.clean_sequence(sequence)
    label = (name or "").strip().upper() or ""
    accession = ""
    if not seq and (protein or "").strip():
        prof, err = resolve_protein(protein, organism)
        if err:
            return _fail(err)
        seq, note = ef.clean_sequence(prof.get("sequence") or "")
        accession = prof.get("accession") or ""
        label = label or re.sub(r"[^A-Za-z0-9]", "", (prof.get("gene") or accession))[:10].upper()
        if not seq:
            return _fail(f"UniProt has no sequence for {protein}.")
    if not seq:
        return _fail("Give a sequence to fold, or a protein name to take one from UniProt.")
    label = label or "MODEL"
    out_path = ef.PREDICTED_DIR / f"{label}_esmfold.pdb"
    with rt.spinner(f"Folding {len(seq)} residues with ESMFold…"):
        ok, msg, res = ef.predict(seq, out_path)
    if not ok:
        return _fail(msg)

    plddt = res["plddt"]
    low = ef.low_confidence_ranges(plddt)
    mean = res["mean_plddt"]
    register_structure(f"{label}_PRED", res["path"], source="local")
    bands = {}
    for p in plddt:
        bands[ef.band(p)] = bands.get(ef.band(p), 0) + 1
    # What the numbers mean, in this tool's own words. Kept as its own list and
    # handed on in data["interpretation"] (T3): a research report must carry
    # these sentences verbatim, because the model's paraphrase of them invented
    # a definition ("pTM 0.412 — similarity to known structures", which pTM is
    # not). The summary text below is unchanged — same bytes, same order.
    confidence = [
        f"Mean pLDDT {mean:.1f} ({ef.band(mean)})"
        + (f", pTM {res['ptm']}" if res["ptm"] is not None else "")
        + ". pLDDT is the model's own confidence per residue, 0-100; pTM estimates whether "
        "the overall fold (domain packing) is right.",
        "Residues by confidence: " + ", ".join(f"{text}: {bands[text]}"
                                               for _, text in ef.BANDS if text in bands) + ".",
    ]
    if low:
        shown = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in low[:10])
        confidence.append(f"Below pLDDT {ef.CONFIDENT:.0f} (treat as unreliable, and in a "
                          f"single-sequence model often genuinely disordered): {shown}"
                          + (f" and {len(low) - 10} more range(s)" if len(low) > 10 else "") + ".")
    else:
        confidence.append(f"Every residue scores at or above pLDDT {ef.CONFIDENT:.0f}.")
    lines = [
        f"PREDICTED MODEL — ESMFold ({res['model']}), {res['length']} residues, folded here in "
        f"{res['seconds']} s on {res['device']}. A computational prediction from sequence "
        "alone: no experimental data, no MSA, no template, and not a deposited structure.",
    ] + confidence
    if accession:
        lines.append(f"Sequence taken from UniProt {accession}.")
    if note:
        lines.append(note + ".")
    lines += [
        f"Loaded into the viewer as {label}_PRED; pLDDT is in the B-factor column, so "
        "\"color by bfactor\" shows confidence (and bfactor_summary reads confidence, not "
        "crystallographic mobility, for this file).",
        "How to read this: ESMFold is accurate on well-represented folds and much weaker on "
        "small peptides, disordered regions, complexes and anything far from its training "
        "distribution. It predicts one chain in isolation — no partners, no ligands, no "
        "oligomeric state. Low-pLDDT stretches carry no reliable geometry, so do not measure "
        "distances in them.",
    ]
    data = {"model_prediction": True, "engine": "ESMFold", "model": res["model"],
            "label": f"{label}_PRED", "length": res["length"], "mean_plddt": mean,
            "ptm": res["ptm"], "low_confidence_ranges": [list(r) for r in low],
            "accession": accession or None, "seconds": res["seconds"],
            "low_confidence": mean < ef.CONFIDENT,
            "interpretation": confidence,
            "summary": (f"ESMFold model of {label} ({res['length']} aa), mean pLDDT {mean:.1f}"
                        + (f", pTM {res['ptm']}" if res["ptm"] is not None else ""))}
    return _ok("\n".join(lines), data, files=[res["path"]],
               hints=["color bfactor all", "describe_fold"])


# ── S14.4 Real ΔΔG (FoldX / Rosetta cartesian_ddg) ───────────────────────────

# T2/D2: "which mutations destabilize this protein" is a scan. The positions
# arrive as one string because that is how a tool call carries a list here, and
# a chain is written "B/92", so "/" never separates two of them.
DDG_SCAN_MAX = int(os.getenv("PARORA_DDG_SCAN_MAX", "8") or 8)
_DDG_SPLIT = re.compile(r"\s*(?:[,;]|\s+and\s+)\s*", re.I)


def _ddg_positions(residue: str) -> list:
    """The positions a compute_ddg call names: one, or several for a scan."""
    parts = [p.strip() for p in _DDG_SPLIT.split(str(residue or "").strip()) if p.strip()]
    return list(dict.fromkeys(parts))


def _ddg_scan(positions: list, mutant: str, wildtype: str, chain: str,
              engine: str) -> ToolResult:
    """
    One ΔΔG per position, ranked — the answer to a "which mutations" question.

    Capped: each call costs about 3 minutes, so beyond DDG_SCAN_MAX positions
    the scan says how many of how many it computed rather than running for an
    hour. A position that cannot be computed (no such residue, a chain the
    call does not disambiguate) is reported as skipped, never asked about:
    a scan that stops to ask is not a scan.
    """
    asked = len(positions)
    use = positions[:max(1, DDG_SCAN_MAX)]
    rows, skipped = [], []
    for pos in use:
        res = tool_compute_ddg(pos, mutant, wildtype, chain, engine)
        if res.ok and res.data.get("ddg") is not None:
            rows.append(res.data)
        else:
            why = ("it needs a chain and the call did not name one"
                   if res.data.get("needs_user_choice") else str(res).split("\n")[0])
            skipped.append(f"{pos} ({why[:120]})")
    if not rows:
        return _fail("No ΔΔG could be computed for any of the positions asked for: "
                     + "; ".join(skipped[:5]) + ".",
                     {"scanned": 0, "requested": asked, "skipped": skipped},
                     hints=["predict_mutation_effect"])
    rows.sort(key=lambda r: -r["ddg"])
    entry = active_structure()
    scope = (f"{len(rows)} of {asked} position(s) asked for"
             + (f", capped at {DDG_SCAN_MAX} by the scan limit" if asked > len(use) else ""))
    lines = [f"ΔΔG scan over {scope} in {entry['pdb_id']}, most destabilizing first "
             f"(kcal/mol; positive = destabilizing):"]
    lines += [f"  {r['mutation']} (chain {r['chain']}): {r['ddg']:+.2f} — {r['reading']}"
              + (f"; {r['rsa']:.0%} relative solvent accessibility" if r.get("rsa") is not None
                 else "")
              for r in rows]
    lines.append(f"Engine: {rows[0]['engine']}. Each position was computed on its own; "
                 "combined mutations were not computed, and their effects are not additive "
                 "in general.")
    if skipped:
        lines.append("Not computed: " + "; ".join(skipped[:5])
                     + ("; …" if len(skipped) > 5 else "") + ".")
    _how_to_read = (
        f"How to read this: both engines are empirical predictors with a mean absolute error "
        f"around {ddg.TYPICAL_ERROR:.0f} kcal/mol and correlation near 0.5-0.7 against "
        "measured ΔΔG, so the ranking and the direction are far more trustworthy than any one "
        f"number, and anything within ±{ddg.NOISE} kcal/mol of zero is noise. It is the "
        "folding stability of this one structure — not activity, not binding, not expression, "
        "and not a measurement.")
    lines.append(_how_to_read)
    worst = rows[0]
    summary = (f"ΔΔG scan of {len(rows)}/{asked} position(s) in {entry['pdb_id']}: "
               + ", ".join(f"{r['mutation']} {r['ddg']:+.2f}" for r in rows[:8])
               + f" kcal/mol ({rows[0]['engine']}); most destabilizing "
                 f"{worst['mutation']} {worst['ddg']:+.2f}")
    data = {"model_prediction": True, "pdb_id": entry["pdb_id"], "scan": rows,
            "scanned": len(rows), "requested": asked, "cap": DDG_SCAN_MAX,
            "skipped": skipped, "engine": rows[0]["engine"],
            "mutations": [r["mutation"] for r in rows],
            "interpretation": [lines[0], _how_to_read],
            "summary": summary}
    return _ok("\n".join(lines), data,
               hints=["score_conservation", "predict_mutation_effect"])


def tool_compute_ddg(residue: str, mutant: str = "", wildtype: str = "", chain: str = "",
                     engine: str = "auto") -> ToolResult:
    """
    Compute a mutation's ΔΔG with a real force field — FoldX or Rosetta
    cartesian_ddg — on the loaded structure's coordinates.

    This is the quantitative stability answer, in kcal/mol, with the sign
    convention ΔΔG > 0 = destabilizing. It needs one of those engines
    installed, and neither can be installed automatically: both need a
    licence the user accepts (FoldX: academic licence; Rosetta: free for
    non-commercial use). Without one, PARORA's stability answer is its
    ESM-2 + burial proxy (predict_mutation_effect), which is NOT a ΔΔG.

    Several positions may be given at once, separated by commas ("99, 133,
    153" or "L99A, L133A, F153A"): the answer to "which mutations destabilize
    it" is a scan over positions, not one measurement (T2/D2). Each position
    is computed on its own and the results come back ranked, with how many of
    the positions asked for were computed.

    Args:
        residue : Position, e.g. "92", "B/92", "HIS92", or a whole mutation
                  "H92A" (then mutant/wildtype come from it) — or several of
                  either, comma-separated, for a scan.
        mutant  : Substituted amino acid ("A", "Ala", "alanine").
        wildtype: The residue the user says is there; checked against the file.
        chain   : Chain id; needed when several chains carry the position.
        engine  : "auto" (FoldX first — seconds, not hours), "foldx", "rosetta".

    Returns:
        A plain-text report with the ΔΔG and its caveats, or why it could not
        be computed.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    if not ddg.available():
        return _fail(ddg.unavailable_message(), {"unavailable": "ddg"},
                     hints=["predict_mutation_effect"])

    many = _ddg_positions(residue)
    if len(many) > 1:
        return _ddg_scan(many, mutant, wildtype, chain, engine)
    if many:
        residue = many[0]

    m = _MUTATION_TOKEN.match(residue or "")
    if m:
        wildtype = wildtype or m.group(1)
        mutant = mutant or m.group(3)
        residue = m.group(2)
    spec = mz.parse_spec(residue or "")
    if spec["resseq"] is None:
        return _fail(f"Could not read a residue number from '{residue}'. Give the position, "
                     "e.g. '92' or 'B/92'.")
    resseq, icode = spec["resseq"], spec["icode"] or ""
    mut = esm.parse_amino_acid(mutant)
    if not mut:
        return _fail("Name the amino acid to mutate to — a ΔΔG is per substitution, so "
                     f"'{mutant or 'nothing'}' is not enough. For every substitution at a "
                     "position, use predict_mutation_effect.", hints=["predict_mutation_effect"])
    wt_claim = esm.parse_amino_acid(wildtype) if (wildtype or "").strip() else ""
    if not wt_claim and spec["resname"]:
        wt_claim = esm.parse_amino_acid(spec["resname"])

    residues = squ.parse_structure_residues(entry["path"])
    wanted = (chain or spec["chain"] or "").strip().upper().replace("CHAIN", "").strip()
    holders = {ch: r for ch, rs in residues.items() for r in rs
               if r["kind"] == "protein" and r["resseq"] == resseq and r["icode"] == icode}
    if wanted:
        if wanted not in holders:
            return _fail(f"Residue {resseq}{icode} is not an observed amino acid in "
                         f"{entry['pdb_id']} chain {wanted}. Chains present: "
                         f"{', '.join(residues)}", {"chains": list(residues)})
        use = wanted
    elif not holders:
        return _fail(f"No chain of {entry['pdb_id']} has an observed amino acid numbered "
                     f"{resseq}{icode}.")
    elif len(holders) == 1:
        use = next(iter(holders))
    else:
        if wt_claim and any(r["one"] == wt_claim for r in holders.values()):
            holders = {ch: r for ch, r in holders.items() if r["one"] == wt_claim}
        if len(holders) == 1:
            use = next(iter(holders))
        else:
            names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
            opts = [{"label": f"Chain {ch}" + (f" ({names[ch]})" if names.get(ch) else "")
                              + f" — {r['resname']} {resseq}",
                     "meaning": f"compute the ΔΔG of the mutation at residue {resseq} of "
                                f"chain {ch}"}
                    for ch, r in list(holders.items())[:5]]
            return ask_clarification(
                f"Residue {resseq} is in several chains of {entry['pdb_id']}. Which one?", opts)
    target = holders[use]
    wt = target["one"]
    if wt_claim and wt_claim != wt:
        return _fail(f"Residue {resseq} of {entry['pdb_id']} chain {use} is "
                     f"{target['resname']} ({wt}), not {wt_claim}. Nothing was computed.",
                     {"chain": use, "residue": resseq, "wildtype": wt})
    if mut == wt:
        return _fail(f"{wt}{resseq}{mut} is not a substitution — the residue is already {wt}.")

    which = (engine or "auto").strip().lower()
    with rt.spinner(f"Computing ΔΔG ({which if which != 'auto' else ddg.engines()[0]})…"):
        ok, msg, res = ddg.compute(entry["path"], [(use, wt, resseq, icode, mut)], which)
    if not ok:
        return _fail(msg, hints=["predict_mutation_effect"])

    value = res["ddg"]
    names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
    who = f" ({names[use]})" if names.get(use) else ""
    rsa = _residue_rsa(entry["path"], use, resseq, icode)
    lines = [
        f"ΔΔG of {wt}{resseq}{mut} in {entry['pdb_id']} chain {use}{who}: "
        f"{value:+.2f} kcal/mol — {ddg.reading(value)}.",
        f"Engine: {res['engine']}"
        + (f" {res['version']}" if res.get("version") else "")
        + (f", {len(res['runs'])} runs averaged ({', '.join(f'{v:+.2f}' for v in res['runs'])})"
           if res.get("runs") else "")
        + (f", {res['iterations']} iterations" if res.get("iterations") else "")
        + (f"; Rosetta score difference {res['ddg_reu']:+.2f} REU, divided by "
           f"{ddg.REU_PER_KCAL} to read as kcal/mol" if res.get("ddg_reu") else "")
        + ". Sign convention: positive = destabilizing.",
    ]
    if res.get("repaired"):
        lines.append("The structure was repaired with FoldX RepairPDB first, as FoldX "
                     "requires for comparable energies"
                     + (" (reused from this structure's cached repair)."
                        if res.get("repair_cached") else
                        " — cached, so further mutations of this structure are much faster."))
    if rsa is not None:
        lines.append(f"Position burial: {rsa:.0%} relative solvent accessibility "
                     f"({'buried' if rsa <= 0.10 else 'exposed' if rsa >= 0.30 else 'partly buried'}"
                     ", Shrake-Rupley over this file).")
    # What this number means, in this tool's own words (T3): the reading and
    # sign convention above, and the error it carries. Summary text unchanged.
    _how_to_read = (
        f"How to read this: both engines are empirical predictors with a mean absolute error "
        f"around {ddg.TYPICAL_ERROR:.0f} kcal/mol and correlation near 0.5-0.7 against "
        "measured ΔΔG, so the direction (destabilizing or not) is far more trustworthy than "
        f"the number, and anything within ±{ddg.NOISE} kcal/mol of zero is noise. It is the "
        "folding stability of this one structure — not activity, not binding, not expression, "
        "and not a measurement.")
    lines.append(_how_to_read)
    data = {"model_prediction": True, "pdb_id": entry["pdb_id"], "chain": use,
            "mutation": f"{wt}{resseq}{icode}{mut}", "wildtype": wt, "mutant": mut,
            "residue": f"{resseq}{icode}", "ddg": value, "engine": res["engine"],
            "reading": ddg.reading(value), "rsa": None if rsa is None else round(rsa, 2),
            "interpretation": [lines[0], _how_to_read],
            "summary": f"{wt}{resseq}{mut} ΔΔG {value:+.2f} kcal/mol ({res['engine']}) — "
                       f"{ddg.reading(value)}"}
    return _ok("\n".join(lines), data, hints=["predict_mutation_effect", "score_conservation"])


# ── S14.5 Literature (Europe PMC) ────────────────────────────────────────────

@rt.cache_data(show_spinner=False)
def _cached_literature(query: str, terms: tuple, max_results: int):
    return lit.search(query, list(terms), max_results)


def _protein_search_terms(protein: str) -> list:
    """What to call this protein in a literature query: the user's word, else the file's."""
    if (protein or "").strip():
        return [protein.strip()]
    entry = active_structure()
    if not entry:
        return []
    terms, seen = [], set()
    for c in chain_molecules(entry):
        mol = (c.get("molecule") or "").strip()
        if mol and mol.lower() not in seen and len(mol) > 3:
            seen.add(mol.lower())
            terms.append(mol)
    return terms[:3] or [entry["pdb_id"]]


def tool_search_literature(topic: str = "", protein: str = "", residue: str = "",
                           ligand: str = "", max_results: int = 5) -> ToolResult:
    """
    Search the literature (Europe PMC) for what is published about a residue,
    a ligand, or a question about this protein — cited, never paraphrased as
    fact without its source.

    Returns each paper's title, authors, journal, year, PMID/DOI and the
    abstract sentences that actually mention the topic, verbatim. The agent
    must quote or attribute, and cite the PMID, for every claim taken from
    here: these are other people's findings, not PARORA's computations, and
    an abstract is not the paper.

    Only the search terms leave the machine — never the structure, never a
    sequence.

    Args:
        topic      : What about it — "catalytic mechanism", "drug resistance",
                     "thermostability". Free text, matched in title/abstract.
        protein    : Protein name; empty uses the loaded structure's molecules.
        residue    : A residue to search for, e.g. "H92", "His92", "B/92" —
                     searched in every spelling papers use (His92, H92,
                     histidine 92).
        ligand     : A ligand name or PDB component code to search for.
        max_results: Papers to return (1-10).

    Returns:
        A cited list of papers, or why the search found nothing.
    """
    try:
        max_results = max(1, min(int(max_results), lit.MAX_RESULTS))
    except (TypeError, ValueError):
        max_results = 5

    protein_terms = _protein_search_terms(protein)
    topic_terms, described = [], []
    res_spec = (residue or "").strip()
    if res_spec:
        spec = mz.parse_spec(res_spec)
        one = ""
        if spec["resname"]:
            one = esm.parse_amino_acid(spec["resname"])
        mm = _MUTATION_TOKEN.match(res_spec)
        if not one and mm:
            one = esm.parse_amino_acid(mm.group(1))
        entry = active_structure()
        if not one and spec["resseq"] is not None and entry:
            for rs in squ.parse_structure_residues(entry["path"]).values():
                for r in rs:
                    if (r["kind"] == "protein" and r["resseq"] == spec["resseq"]
                            and (not spec["chain"] or True)):
                        one = r["one"]
                        break
                if one:
                    break
        if spec["resseq"] is None:
            return _fail(f"Could not read a residue from '{residue}'. Give it as '92', "
                         "'His92' or 'B/92'.")
        terms = lit.residue_terms(one, spec["resseq"])
        topic_terms.extend(terms)
        described.append(f"residue {one}{spec['resseq']}" if one else f"residue {spec['resseq']}")
    if (ligand or "").strip():
        code = ligand.strip()
        words = [code]
        if re.fullmatch(r"[A-Za-z0-9]{1,3}", code):
            _, name = dk.smiles_from_pdb_code(code)
            pretty = srep.pretty_chemical(name or "") or name
            if pretty:
                words.append(pretty)
        topic_terms.extend(words)
        described.append("ligand " + " / ".join(words))
    if (topic or "").strip():
        described.append(f"'{topic.strip()}'")
    # A protein the user named is a search by itself ("find papers about
    # crambin"); only the loaded structure's own name with nothing else is not.
    protein_only = not topic_terms and not (topic or "").strip()
    if protein_only and not ((protein or "").strip() and protein_terms):
        return _fail("Say what to search for — a topic, a residue or a ligand.")
    if protein_only:
        described.append("the protein itself")

    query = lit.build_query(protein_terms, topic_terms, topic or "")
    # What a quoted sentence has to mention: the residue's spellings, the
    # ligand's names, and the topic's own words — so a topic-only search
    # quotes the sentence about the topic rather than nothing.
    quote_terms = tuple(topic_terms + [w for w in re.split(r"[^A-Za-z0-9\-]+", topic or "")
                                       if len(w) > 3]) or tuple(protein_terms)
    with rt.spinner("Searching Europe PMC…"):
        ok, msg, res = _cached_literature(query, quote_terms, max_results)
    if not ok:
        return _fail(msg)
    broadened = False
    if res["hit_count"] == 0:
        # Nothing in title/abstract: the topic may only be in the full text.
        query = lit.build_query(protein_terms, topic_terms, topic or "", fields=False)
        ok, msg, res = _cached_literature(query, quote_terms, max_results)
        broadened = ok and res["hit_count"] > 0
        if not ok:
            return _fail(msg)

    scope = " and ".join(described) or "this topic"
    about = (" for " + ", ".join(protein_terms)) if protein_terms else ""
    if not res["records"]:
        return _ok(f"Europe PMC has no paper matching {scope}{about}. That is an absence of "
                   "indexed literature under these terms, not evidence that nothing is "
                   "known — try a different wording, or a broader topic.",
                   {"hit_count": 0, "query": query, "records": []})
    lines = [f"Literature on {scope}{about} — Europe PMC, {res['hit_count']} matching "
             f"record(s), {len(res['records'])} shown"
             + (" (nothing matched in titles and abstracts, so the search was broadened to "
                "full text — the quote may be missing)" if broadened else "") + ".",
             "These are other people's published findings, cited below. Quote or attribute "
             "them with the PMID; do not restate them as PARORA's own result.", ""]
    for r in res["records"]:
        tag = lit.cite(r)
        where = ", ".join(p for p in (r["journal"], str(r["year"])) if p)
        lines.append(f"{r['title']} — {r['authors']}" + (f", {where}" if where else "")
                     + f" [{tag}]" + ("  (PREPRINT, not peer reviewed)" if r["preprint"] else ""))
        if r["quote"]:
            lines.append(f'   quote: "{r["quote"]}"')
        else:
            lines.append("   (no abstract sentence names the search terms — check the paper "
                         "itself before citing it for this)")
        lines.append(f"   {r['url']}")
    lines += ["",
              "Caveats: these are abstracts, not full texts, and relevance ranking is Europe "
              "PMC's, not an expert's; a paper may discuss a different protein with the same "
              "residue number, or a different numbering scheme than this file's. Check the "
              "numbering before taking a residue claim as being about this structure."]
    data = {"query": query, "hit_count": res["hit_count"], "broadened": broadened,
            "scope": scope, "protein_terms": protein_terms,
            "citations": [lit.cite(r) for r in res["records"]],
            "records": [{k: r[k] for k in ("pmid", "doi", "title", "authors", "journal",
                                           "year", "quote", "url", "preprint")}
                        for r in res["records"]],
            "summary": f"{len(res['records'])} paper(s) on {scope}: "
                       + "; ".join(f"{r['title'][:60]} [{lit.cite(r)}]"
                                   for r in res["records"][:3])}
    return _ok("\n".join(lines), data)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
