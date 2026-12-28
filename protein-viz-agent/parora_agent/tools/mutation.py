# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — ESM-2 mutation effect and the stability proxy (P11).

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.pockets import *  # noqa: F401,F403


@rt.cache_data(show_spinner=False)
def _cached_esm_position(path: str, mtime: float, chain: str, index: int, model: str):
    """ESM-2 masked-marginal log-probs at one position; mtime/model bust the cache."""
    tokens, _, _ = esm.chain_sequence(path, chain)
    return esm.position_log_probs(tokens, index)


_MUTATION_TOKEN = re.compile(r"^\s*([A-Za-z])(\d+)([A-Za-z])\s*$")
_AA_WORDS = "|".join(sorted(set(esm.AA_NAMES) | {k.lower() for k in esm.ONE_TO_3.values()},
                            key=len, reverse=True))


def _mutation_from_prompt(prompt: str, residue: str) -> str:
    """
    The substituted amino acid the user named for this residue, or "".

    Reads "H92A" / "his92ala" style tokens for the same residue number, then
    "to alanine" / "to Ala" / "to A" (a bare letter only when capitalised, so
    the article "to a" never counts).
    """
    num = re.search(r"\d+", residue or "")
    for wt, n, mt in re.findall(r"\b([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})\b", prompt):
        if (not num or n == num.group()) and esm.parse_amino_acid(wt) and esm.parse_amino_acid(mt):
            return esm.parse_amino_acid(mt)
    m = (re.search(rf"\b(?:to|into|with|by|for)\s+(?:an?\s+)?({_AA_WORDS})\b", prompt, re.I)
         or re.search(r"\b(?:to|into|with|by|for)\s+([A-Z])\b", prompt))
    return esm.parse_amino_acid(m.group(1)) if m else ""


def tool_predict_mutation_effect(residue: str, mutant: str = "", wildtype: str = "",
                                 chain: str = "") -> ToolResult:
    """
    Predict how tolerated a single amino-acid substitution is — a MODEL
    PREDICTION from ESM-2 sequence statistics, never a measurement.

    Method: zero-shot masked-marginal log-likelihood ratio (Meier et al.
    2021). The loaded chain's observed sequence is fed to ESM-2 with the
    position masked; the score is log p(mutant) - log p(wild type) there.
    With no mutant, all 19 substitutions are ranked — the "which residues
    are tolerated here / how constrained is this position" question.

    Args:
        residue : The position, e.g. "45", "A/45", "HIS92", "B:92", or a whole
                  mutation "H92A" (then mutant/wildtype come from it).
        mutant  : Substituted amino acid ("A", "Ala", "alanine"); empty ranks all 19.
        wildtype: The residue the user says is there; checked against the
                  structure, never silently overridden.
        chain   : Chain id; needed only when several chains carry the position.

    Returns:
        A plain-text, caveated report, a NEEDS USER CHOICE question when the
        chain is ambiguous, or why the prediction could not run.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    if not esm.esm_available():
        return _fail(esm.unavailable_reason(), {"unavailable": "esm"})

    m = _MUTATION_TOKEN.match(residue or "")
    if m:
        wildtype = wildtype or m.group(1)
        mutant = mutant or m.group(3)
        residue = m.group(2)
    spec = mz.parse_spec(residue or "")
    if spec["resseq"] is None:
        return _fail(f"Could not read a residue number from '{residue}'. Give the position, "
                     "e.g. '45' or 'A/45'.")
    resseq, icode = spec["resseq"], spec["icode"] or ""

    mut = esm.parse_amino_acid(mutant) if (mutant or "").strip() else ""
    if (mutant or "").strip() and not mut:
        return _fail(f"'{mutant}' is not one of the 20 standard amino acids.")
    wt_claim = esm.parse_amino_acid(wildtype) if (wildtype or "").strip() else ""
    if not wt_claim and spec["resname"]:
        wt_claim = esm.parse_amino_acid(spec["resname"])

    path = entry["path"]
    mtime = Path(path).stat().st_mtime
    residues = squ.parse_structure_residues(path)
    wanted = (chain or spec["chain"] or "").strip().upper().replace("CHAIN", "").strip()
    holders = {ch: r for ch, rs in residues.items() for r in rs
               if r["kind"] == "protein" and r["resseq"] == resseq and r["icode"] == icode}
    if wanted:
        if wanted not in residues:
            return _fail(f"Chain {wanted} is not in {entry['pdb_id']}. "
                         f"Chains present: {', '.join(residues)}", {"chains": list(residues)})
        if wanted not in holders:
            return _fail(f"Residue {resseq}{icode} is not an observed amino acid in "
                         f"{entry['pdb_id']} chain {wanted}.")
        use = wanted
    elif not holders:
        return _fail(f"No chain of {entry['pdb_id']} has an observed amino acid numbered "
                     f"{resseq}{icode}.")
    else:
        # "H92A" in hemoglobin: only chain B has a His at 92, so no question.
        if wt_claim and any(r["one"] == wt_claim for r in holders.values()):
            holders = {ch: r for ch, r in holders.items() if r["one"] == wt_claim}
        # Identical chains (hemoglobin A/C) score the same; distinct ones may not.
        seqs = {}
        for ch in holders:
            key = "".join(r["one"] for r in residues[ch] if r["kind"] == "protein")
            seqs.setdefault(key, []).append(ch)
        if len(seqs) > 1:
            names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
            opts = [{"label": f"Chain {chs[0]}"
                              + (f" ({names[chs[0]]})" if names.get(chs[0]) else "")
                              + f" — residue {holders[chs[0]]['resname']} {resseq}",
                     "meaning": f"predict the mutation effect at residue {resseq} of chain {chs[0]}"}
                    for chs in seqs.values()]
            return ask_clarification(
                f"Residue {resseq} exists in several different chains of "
                f"{entry['pdb_id']}. Which chain do you mean?", opts)
        use = sorted(holders)[0]
    target = holders[use]
    wt = target["one"]
    if wt not in esm.AMINO_ACIDS:
        return _fail(f"Residue {target['resname']} {resseq} in chain {use} is non-standard; "
                     "ESM-2 scores only the 20 standard amino acids.")
    if wt_claim and wt_claim != wt:
        return _fail(f"Residue {resseq} of {entry['pdb_id']} chain {use} is "
                     f"{target['resname']} ({wt}), not {wt_claim}. Check the position or "
                     "numbering — nothing was predicted.",
                     {"chain": use, "residue": resseq, "wildtype": wt})
    if mut == wt:
        return _fail(f"{wt}{resseq}{mut} is not a substitution — the residue is already {wt}.")

    tokens, index_of, notes = esm.chain_sequence(path, use)
    idx = index_of[(resseq, icode)]
    with rt.spinner("Scoring with ESM-2…"):
        res = _cached_esm_position(path, mtime, use, idx, esm.model_name())
    if not res.get("ok"):
        return _fail(f"ESM-2 prediction failed: {res.get('error', 'unknown error')}")
    lp = res["log_probs"]
    ranked = sorted(lp, key=lp.get, reverse=True)
    p_wt, wt_rank = math.exp(lp[wt]), ranked.index(wt) + 1

    names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
    who = f" ({names[use]})" if names.get(use) else ""
    model = esm.model_name().split("/")[-1]
    lines = [
        "MODEL PREDICTION — ESM-2 zero-shot masked-marginal log-likelihood ratio "
        f"({model}), from sequence statistics only. Not a measurement, not a "
        "ΔΔG, and not computed from this structure's 3D coordinates.",
        f"Position: {entry['pdb_id']} chain {use}{who}, {target['resname']} {resseq}{icode}",
    ]
    _band_line = ""
    if mut:
        llr = lp[mut] - lp[wt]
        _band_line = f"{wt}{resseq}{mut}: log-likelihood ratio {llr:+.2f} → {esm.band(llr)}"
        lines.append(_band_line)
    # Stated in words: qwen2.5:7b called a native probability of 0.20 "high".
    expect = ("strongly expected — a tightly constrained position" if p_wt >= 0.5 else
              "moderately expected" if p_wt >= 0.2 else
              "only weakly expected — the position is permissive or the model is unsure")
    lines.append(f"Native {wt}: model probability {p_wt:.2f}, rank {wt_rank} of 20 at this "
                 f"masked position — {expect}.")
    top = ", ".join(f"{a} {math.exp(lp[a]):.2f}" for a in ranked[:5])
    lines.append(f"Most compatible residues here: {top}")
    if not mut:
        # Grouped by band, each group self-contained: a flat list of 19 scores
        # followed by a separate band legend was misread by qwen2.5:7b.
        groups = {}
        for a in ranked:
            if a != wt:
                groups.setdefault(esm.band(lp[a] - lp[wt]), []).append(
                    f"{wt}{resseq}{a} ({esm.ONE_TO_3[a].title()}, {lp[a] - lp[wt]:+.1f})")
        lines.append("All 19 substitutions, by predicted effect "
                     "(log-likelihood ratio vs native in brackets):")
        for _, text in esm.BANDS:
            lines.append(f"  {text}: " + (", ".join(groups.get(text, [])) or "none"))
        lines.append("This is the model's sequence constraint at the position, not an "
                     "alignment-based conservation score.")

    caveats = ["the score bands are heuristic cut-offs, not calibrated probabilities",
               "ESM-2 scores how well a residue fits the evolutionary sequence pattern; it "
               "cannot see binding partners, ligands, or gain-of-function effects, so a "
               "mild score does not mean clinically or functionally harmless"]
    if wt_rank > 3 or p_wt < 0.10:
        caveats.insert(0, "LOW CONFIDENCE: the model does not strongly expect the native "
                          "residue here, so this position's scores are weak evidence")
    observed = [i for i, t in enumerate(tokens) if t is not None]
    if idx - observed[0] < 3 or observed[-1] - idx < 3:
        caveats.append("residue is within 3 positions of the observed chain end, where "
                       "ESM predictions are less reliable")
    if len(observed) < 60:
        caveats.append(f"short chain ({len(observed)} observed residues) — little sequence "
                       "context for the model")
    start, end = res["window"]
    if end - start < len(tokens):
        caveats.append(f"chain longer than ESM-2's 1022-residue limit; scored on a "
                       f"{end - start}-residue window around the position")
    caveats.append("sequence taken from the residues observed in this file, not the full "
                   "UniProt sequence")
    caveats.extend(notes)
    _caveat_line = "Caveats: " + "; ".join(caveats) + "."
    lines.append(_caveat_line)
    # data["model_prediction"] is what run_agent's ESM caveat footer keys on.
    data = {"model_prediction": True, "model": model, "pdb_id": entry["pdb_id"],
            "chain": use, "residue": f"{resseq}{icode}", "wildtype": wt,
            "native_probability": round(p_wt, 2), "native_rank": wt_rank,
            "top": {a: round(math.exp(lp[a]), 2) for a in ranked[:5]},
            "low_confidence": wt_rank > 3 or p_wt < 0.10,
            # What this score means, in this tool's own words — carried
            # verbatim into a research report (T3). Summary text unchanged.
            "interpretation": [lines[0]] + ([_band_line] if _band_line else [])
                              + [_caveat_line]}
    if mut:
        data.update({"mutant": mut, "llr": round(lp[mut] - lp[wt], 2),
                     "band": esm.band(lp[mut] - lp[wt])})
    else:
        data["llr"] = {a: round(lp[a] - lp[wt], 1) for a in ranked if a != wt}
    return _ok("\n".join(lines), data)


# P11: a stability question that names a mutation is answerable (as a proxy);
# one that names nothing to compute against is not. These read the mutation
# out of the user's own words so the stability gate in run_agent can tell
# the two apart without asking the model.
_MUTATE_WORDS = re.compile(r"\b(mutat\w*|substitut\w*|replac\w*|swap\w*|variant|mutant)\b", re.I)


def _stability_mutations(prompt: str) -> list:
    """
    (residue, mutant, wildtype, chain) for each mutation a prompt names, or [].

    "H92A" / "Leu99Ala" tokens first (up to 4); otherwise "residue 45" /
    "Leu 99" / "A/45" plus a substitution ("to alanine") or a mutation word
    ("mutating residue 45" → all 19 ranked). A residue with neither — "is
    residue 45 important for stability" — names nothing to compute.
    """
    chain_m = (re.search(r"\bchain\s+([A-Za-z0-9])\b", prompt, re.I)
               or re.search(r"\b([A-Za-z])\s*[/:]\s*\d+\b", prompt))
    chain = chain_m.group(1).upper() if chain_m else ""
    found, seen = [], set()
    for wt, n, mt in re.findall(r"\b([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})\b", prompt):
        if n not in seen and esm.parse_amino_acid(wt) and esm.parse_amino_acid(mt):
            seen.add(n)
            found.append((n, esm.parse_amino_acid(mt), esm.parse_amino_acid(wt), chain))
    if found:
        return found[:4]
    m = (re.search(r"\b(?:residue|res|position|pos|site)\s*(?:#|no\.?\s*)?"
                   r"(?:[A-Za-z]\s*[/:]\s*)?(\d+)\b", prompt, re.I)
         or re.search(rf"\b({_AA_WORDS})\s*-?\s*(\d+)\b", prompt, re.I)
         or re.search(r"\b[A-Za-z]\s*[/:]\s*(\d+)\b", prompt))
    if not m:
        return []
    num = m.group(m.lastindex)
    wt = esm.parse_amino_acid(m.group(1)) if m.lastindex == 2 else ""
    mut = _mutation_from_prompt(prompt, num)
    if not mut and not _MUTATE_WORDS.search(prompt):
        return []
    return [(num, mut, wt, chain)]


# Theoretical max solvent-accessible surface per residue, Å² (Tien et al. 2013).
_MAX_ASA = {"A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
            "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
            "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174}
_VDW = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}


def _residue_rsa(path: str, chain: str, resseq: int, icode: str = "", cover: str = "all"):
    """
    Relative solvent accessibility (0-1) of one residue, or None.

    Shrake-Rupley with a 1.4 Å probe over the first model's heavy atoms.
    cover picks what may bury the residue: "all" (every chain and bound
    ligand), "protein" (every chain, no ligands) or "chain" (its own chain
    only) — comparing them tells core burial from an interface or a
    ligand site. Water never counts. Stdlib only, and only atoms near the
    residue are tested, so it is fast.
    """
    atoms, mine, one = [], [], ""
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")) or line[16] not in " A":
                continue
            if line[17:20].strip() in ("HOH", "WAT", "DOD"):
                continue
            if cover != "all" and line.startswith("HETATM"):
                continue
            if cover == "chain" and (line[21].strip() or "_") != chain:
                continue
            el = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if el in ("H", "D"):
                continue
            try:
                xyz = tuple(float(line[c:c + 8]) for c in (30, 38, 46))
                key = (line[21].strip() or "_", int(line[22:26]), line[26].strip())
            except ValueError:
                continue
            atom = (xyz, _VDW.get(el, 1.8) + 1.4)
            atoms.append(atom)
            if key == (chain, resseq, icode) and line.startswith("ATOM  "):
                mine.append(atom)
                one = squ.one_letter(line[17:20].strip())
    if not mine or one not in _MAX_ASA:
        return None
    n = 100
    dots = [(math.cos(2.39996 * i) * math.sqrt(1 - z * z),
             math.sin(2.39996 * i) * math.sqrt(1 - z * z), z)
            for i, z in ((i, 1 - (2 * i + 1) / n) for i in range(n))]
    centre = tuple(sum(a[0][k] for a in mine) / len(mine) for k in range(3))
    near = [a for a in atoms if math.dist(a[0], centre) < 16.0]
    area = 0.0
    for (c, r) in mine:
        others = [a for a in near if a[0] != c and math.dist(a[0], c) < r + a[1]]
        free = sum(1 for d in dots
                   if not any(math.dist((c[0] + r * d[0], c[1] + r * d[1], c[2] + r * d[2]),
                                        o[0]) < o[1] for o in others))
        area += 4 * math.pi * r * r * free / n
    return min(area / _MAX_ASA[one], 1.0)


# ── T1/D1: the core, defined by burial ───────────────────────────────────────
# "The core" was approximated by running find_contacts around residue 1, which
# is not the core: on 2LZM the step ran as find_contacts(target='core'), failed,
# and asked the user which residues to treat as the core. A core residue is a
# buried one, and burial is computable here with no backend at all — the same
# Shrake-Rupley pass _residue_rsa does for one position, run once over every
# residue of the file.

# RSA cut-offs, the ones _stability_estimate_proxy and compute_ddg already use.
BURIED_RSA = 0.10
EXPOSED_RSA = 0.30
_SASA_DOTS = 100


def _burial_profile(path: str, chain: str = "", cover: str = "all") -> list:
    """
    Relative solvent accessibility (0-1) of every observed amino acid, in one
    pass — the per-residue form of _residue_rsa, which this reuses the method
    and the radii of (Shrake-Rupley, 1.4 Å probe, first model, heavy atoms,
    water never counting). Stdlib only: a neighbour grid keeps it to the atoms
    that can actually bury a residue.

    Returns [{chain, resseq, icode, resname, one, rsa}, …], buried first.
    """
    want = (chain or "").strip().upper().replace("CHAIN", "").strip()
    atoms, residues = [], {}
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")) or line[16] not in " A":
                continue
            resname = line[17:20].strip()
            if resname in ("HOH", "WAT", "DOD"):
                continue
            if cover != "all" and line.startswith("HETATM"):
                continue
            ch = line[21].strip() or "_"
            if cover == "chain" and want and ch != want:
                continue
            el = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if el in ("H", "D"):
                continue
            try:
                xyz = tuple(float(line[c:c + 8]) for c in (30, 38, 46))
                key = (ch, int(line[22:26]), line[26].strip())
            except ValueError:
                continue
            atom = (xyz, _VDW.get(el, 1.8) + 1.4)
            index = len(atoms)
            atoms.append(atom)
            if line.startswith("ATOM  ") and (not want or ch == want):
                one = squ.one_letter(resname)
                if one in _MAX_ASA:
                    residues.setdefault(key, {"chain": ch, "resseq": key[1], "icode": key[2],
                                              "resname": resname, "one": one,
                                              "atoms": []})["atoms"].append(index)
    if not residues:
        return []
    # A neighbour grid, so each atom is tested against the atoms that can touch
    # it rather than against the whole file (164 residues of 2LZM: ~0.5 s).
    cell = 8.0
    grid: dict = {}
    for i, (xyz, _r) in enumerate(atoms):
        grid.setdefault(tuple(int(c // cell) for c in xyz), []).append(i)
    dots = [(math.cos(2.39996 * i) * math.sqrt(1 - z * z),
             math.sin(2.39996 * i) * math.sqrt(1 - z * z), z)
            for i, z in ((i, 1 - (2 * i + 1) / _SASA_DOTS) for i in range(_SASA_DOTS))]
    out = []
    for key, res in residues.items():
        area = 0.0
        for i in res["atoms"]:
            c, r = atoms[i]
            home = tuple(int(x // cell) for x in c)
            near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    for j in grid.get((home[0] + dx, home[1] + dy, home[2] + dz), ())
                    if j != i]
            others = [atoms[j] for j in near if math.dist(atoms[j][0], c) < r + atoms[j][1]]
            free = sum(1 for d in dots
                       if not any(math.dist((c[0] + r * d[0], c[1] + r * d[1], c[2] + r * d[2]),
                                            o[0]) < o[1] for o in others))
            area += 4 * math.pi * r * r * free / _SASA_DOTS
        out.append({k: res[k] for k in ("chain", "resseq", "icode", "resname", "one")}
                   | {"rsa": min(area / _MAX_ASA[res["one"]], 1.0)})
    return sorted(out, key=lambda r: (r["rsa"], r["chain"], r["resseq"]))


def tool_find_buried_residues(chain: str = "", max_residues: int = 15,
                              cutoff: float = BURIED_RSA) -> ToolResult:
    """
    Name the buried (core) residues of the loaded structure — the positions a
    question about "the core" is asking about.

    Method: relative solvent accessibility per residue (Shrake-Rupley with a
    1.4 Å probe over this file's heavy atoms, divided by the residue type's
    theoretical maximum, Tien et al. 2013). Buried means RSA at or below the
    cut-off; the measurement is of this structure, not of the fold in
    general, and it needs no external backend. A position buried only because
    another chain or a bound ligand covers it is an interface or a ligand
    site, not core packing, and is reported as such rather than as core.

    Args:
        chain       : Chain id; every protein chain when empty.
        max_residues: How many of the most buried positions to list.
        cutoff      : RSA at or below which a residue counts as buried (0-1).

    Returns:
        The buried positions, most buried first, with their RSA — the input
        for compute_ddg or predict_mutation_effect at core positions.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    want = (chain or "").strip().upper().replace("CHAIN", "").strip()
    cut = min(max(_num(cutoff, BURIED_RSA), 0.0), 1.0)
    limit = max(1, min(_safe_int(max_residues, 15), 60))
    with rt.spinner("Measuring per-residue burial…"):
        profile = _burial_profile(entry["path"], want)
    if not profile:
        return _fail(f"No observed amino acid to measure in {entry['pdb_id']}"
                     + (f" chain {want}" if want else "")
                     + ". Burial is computed over protein residues only.")
    buried = [r for r in profile if r["rsa"] <= cut]
    shown = buried[:limit]
    # Buried by its own fold, or only by a partner chain or a bound ligand:
    # the second is an interface or a cofactor site, and calling it "the core"
    # is the mistake this tool exists to stop (proximal His92 of hemoglobin is
    # 0% accessible because the heme covers it).
    covered = []
    for r in shown:
        own = _residue_rsa(entry["path"], r["chain"], r["resseq"], r["icode"], cover="chain")
        prot = _residue_rsa(entry["path"], r["chain"], r["resseq"], r["icode"], cover="protein")
        r["own_chain_rsa"] = None if own is None else round(own, 3)
        r["core"] = own is None or own <= cut
        if not r["core"]:
            by = ("a bound ligand/cofactor" if prot is not None and prot - r["rsa"] >= 0.10
                  else "another chain (an interface)")
            r["covered_by"] = by
            covered.append(f"{r['one']}{r['resseq']}{r['icode']} ({by}, {own:.0%} accessible "
                           "in its own chain alone)")
    core = [r for r in shown if r["core"]]
    label = lambda r: f"{r['one']}{r['resseq']}{r['icode']}" + (
        f" (chain {r['chain']})" if not want and len({x['chain'] for x in profile}) > 1 else "")
    lines = [f"Buried (core) residues of {entry['pdb_id']}"
             + (f" chain {want}" if want else "")
             + f": {len(buried)} of {len(profile)} observed amino acids are at or below "
               f"{cut:.0%} relative solvent accessibility.",
             f"Most buried {len(shown)} (RSA, lowest first): "
             + ", ".join(f"{label(r)} {r['rsa']:.0%}" for r in shown) + ".",
             "Method: Shrake-Rupley solvent accessibility over this file's heavy atoms "
             "(1.4 Å probe), per residue, divided by that residue type's theoretical maximum "
             f"(Tien et al. 2013). Cut-offs are heuristic: ≤{cut:.0%} buried, "
             f"≥{EXPOSED_RSA:.0%} exposed."]
    if covered:
        lines.append("Buried by something other than the fold itself — an interface or a "
                     "ligand site, not core packing: " + "; ".join(covered) + ".")
    lines.append("How to read this: burial is geometry, measured on this one structure. It "
                 "says a position is packed inside the fold, which is where substitutions "
                 "most often cost folding stability — it is not itself a stability "
                 "prediction, and says nothing about function, binding or conservation.")
    data = {"pdb_id": entry["pdb_id"], "chain": want or None, "cutoff": cut,
            "observed": len(profile), "buried": len(buried),
            "positions": [f"{r['resseq']}{r['icode']}" for r in core],
            "residues": [{k: r[k] for k in ("chain", "resseq", "icode", "resname", "one",
                                            "core")} | {"rsa": round(r["rsa"], 3)}
                         for r in shown],
            "interpretation": [lines[0], lines[-1]],
            "summary": (f"{len(buried)} buried residue(s) in {entry['pdb_id']}"
                        + (f" chain {want}" if want else "") + " (RSA ≤ "
                        + f"{cut:.0%}); most buried: "
                        + ", ".join(f"{label(r)} {r['rsa']:.0%}" for r in shown[:10]))}
    return _ok("\n".join(lines), data,
               hints=["compute_ddg", "predict_mutation_effect", "score_conservation"])


def _stability_estimate(mutations: list) -> str:
    """
    The answer to a well-posed "would this mutation destabilize it": a real
    ΔΔG when a force field is installed (S14.4), otherwise the P11 proxy —
    P10's ESM-2 score per mutation, the position's burial, and a reading of
    the two together, framed throughout as a proxy and never as a ΔΔG.
    """
    if not active_structure():
        return "No structure is loaded — load one first, then ask about the mutation again."
    # With a real force field installed, the ΔΔG replaces the proxy —
    # computed per mutation, and the proxy still answers any the engine could
    # not (a position it cannot type, or no single substitution named).
    if ddg.available():
        real, missed = [], []
        for resseq, mut, wt, chain in mutations:
            if not mut:
                missed.append((resseq, mut, wt, chain))
                continue
            report = tool_compute_ddg(resseq, mut, wt, chain)
            if report.ok and report.data.get("ddg") is not None:
                real.append(str(report))
            elif report.data.get("needs_user_choice"):
                return report
            else:
                missed.append((resseq, mut, wt, chain))
        if real:
            out = ["STABILITY: computed ΔΔG, kcal/mol, positive = destabilizing."] + real
            if missed:
                out.append(_stability_estimate_proxy(missed))
            return "\n\n".join(out)
    return _stability_estimate_proxy(mutations)


def _stability_estimate_proxy(mutations: list) -> str:
    """The ESM-2 + burial proxy: what a stability question gets with no ΔΔG engine."""
    entry = active_structure()
    if not entry:
        return "No structure is loaded — load one first, then ask about the mutation again."
    if not esm.esm_available():
        return ("A mutation-stability estimate needs the ESM-2 model, which is not "
                "available here: " + esm.unavailable_reason())
    parts = ["STABILITY ESTIMATE — a computational proxy, not a measured or computed ΔΔG. "
             "Method: ESM-2 zero-shot mutation score (sequence statistics) read "
             "together with how buried the position is in this structure."]
    for resseq, mut, wt, chain in mutations:
        report = tool_predict_mutation_effect(resseq, mut, wt, chain)
        if not (report.ok and report.data.get("model_prediction")):
            # A chain question or an error (wrong wild type, no such residue):
            # nothing was scored, so there is nothing to frame.
            return report
        use = report.data.get("chain") or chain
        # A float only when one substitution was scored; a dict for all 19.
        llr = report.data.get("llr")
        llr = llr if isinstance(llr, float) else None
        rsa = _residue_rsa(entry["path"], use, int(resseq))
        buried, exposed = rsa is not None and rsa <= 0.10, rsa is not None and rsa >= 0.30
        where = ("of unknown burial" if rsa is None else
                 f"buried ({rsa:.0%} relative solvent accessibility)" if buried else
                 f"exposed (surface; {rsa:.0%} relative solvent accessibility)" if exposed else
                 f"partly buried ({rsa:.0%} relative solvent accessibility)")
        # Buried by what: its own fold, a partner chain, or a bound ligand.
        # Proximal His92 of hemoglobin is 0% accessible only because the
        # heme covers it — a cofactor site, not core packing.
        site = ""
        if rsa is not None and rsa < 0.30:
            own = _residue_rsa(entry["path"], use, int(resseq), cover="chain")
            prot = _residue_rsa(entry["path"], use, int(resseq), cover="protein")
            if prot - rsa >= 0.10:
                site = "a bound ligand/cofactor"
            elif own - prot >= 0.10:
                site = "another chain (an interface)"
            if site:
                where += f"; mostly covered by {site} — {own:.0%} accessible in its own chain alone"
                buried = False
        if llr is None:
            reading = ("No single substitution named — the ranking above shows which "
                       "replacements the model expects this position to accept least. "
                       + ("At a buried position those are the likelier destabilizing ones."
                          if buried else
                          "At a surface position the constraint may be functional rather "
                          "than folding stability." if exposed else
                          "The score alone cannot separate a stability cost from a "
                          "functional one."))
        else:
            if llr >= -3:
                reading = ("No sequence-level signal of destabilization. That is weak "
                           "evidence the mutation is near-neutral for stability, not proof.")
            elif site:
                reading = (f"Disfavoured substitution at a position covered by {site} — the "
                           "constraint is likely about that contact (binding or assembly); "
                           "the mutation may weaken it, which can in turn destabilize the "
                           "complex, but the score cannot say how much of the effect is "
                           "folding stability.")
            elif buried:
                reading = ("Disfavoured substitution at a buried position — consistent with "
                           "a destabilizing mutation (core packing is where substitutions "
                           "most often cost folding stability).")
            elif exposed:
                reading = ("Disfavoured substitution, but at a surface position — the "
                           "constraint may be functional (binding, catalysis, interfaces) "
                           "rather than folding stability, so a destabilizing effect is "
                           "less certain.")
            else:
                reading = ("Disfavoured substitution at a partly buried position — possibly "
                           "destabilizing; the score alone cannot separate a stability cost "
                           "from a functional one.")
        parts.append(f"{report}\nStructural context: position is {where}, computed from this "
                     "structure (Shrake-Rupley; other chains and ligands count as cover; "
                     "cut-offs ≤10% buried, ≥30% exposed are heuristic).\n"
                     f"Reading for stability: {reading}")
    if len(mutations) > 1:
        parts.append("Each mutation was scored on its own; effects of combined mutations "
                     "are not additive in general and were not estimated.")
    parts.append("Why this is only a proxy: ESM-2 scores evolutionary fitness, which mixes "
                 "folding stability with function, and its agreement with measured ΔΔG is "
                 "moderate in published benchmarks. A quantitative answer needs free-energy "
                 "calculations (e.g. FEP) or a thermal/chemical denaturation experiment.")
    return "\n\n".join(parts)


# =============================================================================
# S14 — new science tools: conservation (MMseqs2), docking (AutoDock Vina),
# structure prediction (ESMFold), real ΔΔG (FoldX / Rosetta) and literature
# (Europe PMC). Each backend lives outside the Streamlit env and reports
# "unavailable" when it is not installed, like fpocket / Foldseek / ESM-2.
# =============================================================================

def _protein_chains(entry: dict) -> dict:
    """{chain: sequence} of the observed protein chains of a loaded file."""
    out = {}
    for ch, residues in squ.parse_structure_residues(entry["path"]).items():
        seq = "".join(r["one"] for r in residues if r["kind"] == "protein")
        if len(seq) >= 10:
            out[ch] = seq
    return out


def _pick_chain(entry: dict, chain: str, action: str):
    """
    One protein chain of the active structure: (chain, None) or (None, result).

    A chain the user named is checked; with none named, an only chain — or
    one of several identical copies — is used, and genuinely different
    chains become an ask_user question instead of a guess.
    """
    chains = _protein_chains(entry)
    if not chains:
        return None, _fail(f"{entry['pdb_id']} has no protein chain long enough to {action}.")
    wanted = (chain or "").strip().upper().replace("CHAIN", "").strip()
    if wanted:
        if wanted not in chains:
            return None, _fail(f"Chain {wanted} is not a protein chain of {entry['pdb_id']}. "
                               f"Protein chains: {', '.join(sorted(chains))}",
                               {"chains": sorted(chains)})
        return wanted, None
    by_seq = {}
    for ch, seq in chains.items():
        by_seq.setdefault(seq, []).append(ch)
    if len(by_seq) == 1:
        return sorted(chains)[0], None
    names = {c["chain"]: c["molecule"] for c in chain_molecules(entry)}
    opts = [{"label": f"Chain {chs[0]}" + (f" ({names[chs[0]]})" if names.get(chs[0]) else "")
                      + f" — {len(seq)} residues"
                      + (f", same sequence as {', '.join(chs[1:])}" if len(chs) > 1 else ""),
             "meaning": f"{action} for chain {chs[0]}"}
            for seq, chs in sorted(by_seq.items(), key=lambda kv: -len(kv[0]))[:5]]
    return None, ask_clarification(
        f"{entry['pdb_id']} has several different protein chains. Which one do you mean?", opts)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
