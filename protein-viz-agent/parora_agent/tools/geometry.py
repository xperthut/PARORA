# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Measurement, interactions, highlight, contacts.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.viz import *  # noqa: F401,F403


# ── Geometric measurement ────────────────────────────────────────────────────

@rt.cache_data(show_spinner=False)
def _cached_atoms(path: str, mtime: float, schema: int):
    """Read and cache a structure's coordinates; mtime and schema bust the cache."""
    return mz.read_atoms(path)


def _atoms_of(entry: dict, in_common_frame: bool = False):
    """
    Coordinates for one loaded structure.

    Args:
        entry          : Registry entry.
        in_common_frame: Apply the structure's superposition transform. Only
                         wanted when measuring against a *different* structure:
                         within one structure a rigid transform cancels out, so
                         applying it would just cost time.
    """
    atoms = _cached_atoms(entry["path"], Path(entry["path"]).stat().st_mtime,
                          mz.SCHEMA_VERSION)
    if in_common_frame and entry.get("matrix"):
        return mz.apply_matrix(atoms, entry["matrix"])
    return atoms


def _pick(spec_text: str, default_entry: dict, cross: bool):
    """
    Resolve a residue specification to (entry, atoms, label, indices, note).

    A specification may name its own structure ("1UBQ/A/12"), which is what
    makes measuring between two superposed structures work.

    Returns:
        (result dict, None) or (None, error message).
    """
    names = [s["pdb_id"] for s in structures()]
    probe = mz.parse_spec(spec_text, names, _atoms_of(default_entry)["resnames_present"])

    entry = find_structure(probe["structure"]) if probe["structure"] else default_entry
    if entry is None:
        return None, f"No structure called '{probe['structure']}' is loaded."

    atoms = _atoms_of(entry, in_common_frame=cross)
    spec = mz.parse_spec(spec_text, names, atoms["resnames_present"])
    groups, err = mz.resolve(spec, atoms)
    if err:
        return None, f"'{spec_text}' — {err} in {entry['pdb_id']}."

    label, indices = groups[0]
    note = ""
    if len(groups) > 1:
        others = ", ".join(l for l, _ in groups[1:4])
        # Worded so it cannot read as a second result: qwen2.5:7b reported
        # "a match for PO4 147 in chain D ... at 3.95 Å" from the old
        # "also matches X — measured against the first".
        note = (f"only {label} was used. Other copies of '{spec_text}', NOT searched and "
                f"with no results above: {others}"
                + ("…" if len(groups) > 4 else "")
                + " — add a chain to use one of them")
    return {"entry": entry, "atoms": atoms, "label": label,
            "indices": indices, "note": note, "groups": groups}, None


def _clean_mda_selection(selection) -> str:
    """Remove accidental list, bracket, or quote wrappers from a selection."""
    if isinstance(selection, (list, tuple)):
        if not selection:
            return ""
        selection = selection[0]

    selection = str(selection or "").strip()

    changed = True
    while changed and len(selection) >= 2:
        changed = False

        if selection[0] == "[" and selection[-1] == "]":
            selection = selection[1:-1].strip()
            changed = True
        elif selection[0] == "(" and selection[-1] == ")":
            selection = selection[1:-1].strip()
            changed = True
        elif selection[0] == selection[-1] and selection[0] in {"'", '"'}:
            selection = selection[1:-1].strip()
            changed = True

    return selection


def _selection_missing(selection) -> bool:
    cleaned = _clean_mda_selection(selection)
    return cleaned.lower() in {
        "",
        "none",
        "null",
        "unknown",
        "unspecified",
    }


def tool_measure_mda_distance(sel1: str, sel2: str) -> ToolResult:
    """Measure a deterministic distance using raw MDAnalysis selection syntax."""
    u = get_universe()
    if not u:
        return _no_universe("measuring a distance")

    sel1 = _clean_mda_selection(sel1)
    sel2 = _clean_mda_selection(sel2)

    if _selection_missing(sel1) or _selection_missing(sel2):
        return _fail(
            "To calculate a distance, specify two atoms or atom selections. "
            "For example: measure the distance between the CA atoms of "
            "residues 50 and 100 in chain A."
        )

    try:
        n1, n2 = len(u.select_atoms(sel1)), len(u.select_atoms(sel2))
        text = measure_distance_from_universe(u, sel1, sel2)
        if not (n1 and n2):
            return _fail(text, {"atoms": [n1, n2]})
        d = math.dist(u.select_atoms(sel1).center_of_geometry(),
                      u.select_atoms(sel2).center_of_geometry())
        return _ok(text, {"sel1": sel1, "sel2": sel2, "atoms": [n1, n2],
                          "distance": round(d, 2)})
    except Exception as e:
        return _fail(f"Error measuring MDAnalysis distance: {e}")


MAX_MEASUREMENTS = 12


def _ngl_atom_selection(atoms, index) -> str:
    """
    NGL selection naming exactly one atom: "57:A.NE2".

    NGL's distance representation resolves each end of a pair to the first atom
    matching the string, so the string has to pin down residue, chain and atom
    or the line is drawn between the wrong places.
    """
    icode = atoms["icode"][index]
    chain = atoms["chain"][index]
    return (f"{atoms['resseq'][index]}{icode}"
            + (f":{chain}" if chain and chain != "_" else "")
            + f".{atoms['name'][index]}")


def _remember_measurement(first, second, d) -> None:
    """
    Record a measured distance so the viewer can draw it.

    Only distances within one structure are drawn: NGL's distance
    representation belongs to a single component, so a line between two
    separate structures has nowhere to live.
    """
    if first["entry"]["sid"] != second["entry"]["sid"]:
        return
    # Draw between the atoms whose separation is being reported. Drawing CA to
    # CA while labelling the line with the closest approach puts a number on a
    # line that does not measure it.
    ia, ib = d["closest_index"]
    entry = {
        "id": uuid.uuid4().hex[:8],
        "sid": first["entry"]["sid"],
        "a": _ngl_atom_selection(first["atoms"], ia),
        "b": _ngl_atom_selection(second["atoms"], ib),
        "a_index": int(ia),
        "b_index": int(ib),
        "a_label": first["label"],
        "b_label": second["label"],
        "value": d["ca"] if d["ca"] is not None else d["closest"],
        "closest": d["closest"],
    }
    existing = state.measurements
    if any(m["sid"] == entry["sid"] and {m["a"], m["b"]} == {entry["a"], entry["b"]}
           for m in existing):
        return
    state.measurements = (existing + [entry])[-MAX_MEASUREMENTS:]


def tool_measure_distance(a: str = "", b: str = "", **legacy) -> ToolResult:
    """
    Measure the distance between two residues, atoms or ligands.

    Reports three numbers, because they answer different questions: the CA–CA
    separation (how far apart the residues sit in the fold), the closest
    approach between any two atoms (whether they are touching), and the
    centre-to-centre distance. Two residues 9 Å apart at the CA can still be
    hydrogen bonded through their side chains.

    Either argument may name its own structure ("1UBQ/A/12"), which measures
    across a superposed pair in the shared coordinate frame.

    Args:
        a: First residue — "12", "A/12", "ARG12", "chain B residue 45",
           "12.CA", a ligand code like "BEN", or "1UBQ/A/12".
        b: Second residue, same syntax.

    Returns:
        A plain-text measurement, or an error message.
    """
    a = a or legacy.get("atom1_sel", "")
    b = b or legacy.get("atom2_sel", "")
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)

    names = [s["pdb_id"] for s in structures()]
    resn = _atoms_of(entry)["resnames_present"]
    cross = (mz.parse_spec(a, names, resn)["structure"]
             != mz.parse_spec(b, names, resn)["structure"])

    first, err = _pick(a, entry, cross)
    if err:
        return _fail(err)
    second, err = _pick(b, entry, cross)
    if err:
        return _fail(err)

    d = mz.distance(first["atoms"], first["indices"],
                    second["atoms"], second["indices"])

    def where(side):
        return (f"{side['label']} in {side['entry']['pdb_id']}"
                if len(structures()) > 1 else side["label"])

    lines = [f"{where(first)}  ↔  {where(second)}"]
    if d["ca"] is not None:
        lines.append(f"  CA–CA            {d['ca']:.2f} Å")
    lines.append(f"  closest atoms    {d['closest']:.2f} Å   "
                 f"({d['closest_atoms'][0]} → {d['closest_atoms'][1]})")
    lines.append(f"  centre–centre    {d['centre']:.2f} Å")
    if d["closest"] < 4.0:
        lines.append("  → they are in contact")
    for side in (first, second):
        if side["note"]:
            lines.append(f"  note: {side['note']}")
    if first["entry"]["sid"] != second["entry"]["sid"]:
        fitted = [s for s in (first["entry"], second["entry"]) if s.get("matrix")]
        lines.append("  measured across structures "
                     + ("with the superposition applied" if fitted
                        else "at their deposited coordinates — superpose them first "
                             "if you meant the fitted positions"))

    _remember_measurement(first, second, d)
    return _ok("\n".join(lines),
               {"a": first["label"], "b": second["label"],
                "ca": None if d["ca"] is None else round(d["ca"], 2),
                "closest": round(d["closest"], 2), "centre": round(d["centre"], 2),
                "closest_atoms": list(d["closest_atoms"]), "contact": d["closest"] < 4.0})


def _key_to_ngl(key) -> str:
    """NGL selection for one residue key: ('A', 57, '') → '57:A'."""
    chain, resseq, icode = key
    return f"{resseq}{icode}" + (f":{chain}" if chain and chain != "_" else "")


def keys_to_ngl(keys) -> str:
    """NGL selection matching any of a list of residues."""
    return " or ".join(_key_to_ngl(k) for k in keys) or "none"


MAX_INTERACTION_LINES = 300


def _store_interactions(entry, found) -> None:
    """Keep detected interactions so the viewer can draw them, colour-coded."""
    atoms = _atoms_of(entry)
    drawn = []
    for f in found[:MAX_INTERACTION_LINES]:
        drawn.append({
            "type": f["type"],
            "sid": entry["sid"],
            "a": _ngl_atom_selection(atoms, f["a_index"]),
            "b": _ngl_atom_selection(atoms, f["b_index"]),
            "a_index": f["a_index"],
            "b_index": f["b_index"],
            "distance": f["distance"],
        })
    state.interactions = drawn


# Words a user or the model writes for one interaction *type*, mapped to the
# key interactions.py stores on each record. "highlight them" after "find the
# disulfide bonds" sends target="disulfide bonds", which parsed as neither a
# residue nor a selection, so the opening demo's last beat highlighted nothing
# (A2, 2026-12-26). The nouns are optional: "disulfides" and "salt bridges"
# both land here.
_INTERACTION_TYPE_WORDS = [
    ("disulfide",    r"(?:di[\s-]?sulphide|di[\s-]?sulfide|ss[\s-]?bond)"),
    ("hbond",        r"(?:hydrogen|h)[\s-]?bond"),
    ("salt_bridge",  r"(?:salt[\s-]?bridge|ion[\s-]?pair)"),
    ("pi_stacking",  r"(?:pi|π)[\s\-–—]*(?:pi|π)?[\s\-]?stack(?:ing)?"),
    ("cation_pi",    r"cation[\s\-–—]*(?:pi|π)"),
    # "metal" and "hydrophobic" alone are NGL selection keywords (_NGL_WORDS),
    # so 'highlight the hydrophobic residues' must stay a residue class and
    # only the interaction wording comes here.
    ("metal",        r"metal[\s\-]?(?:coordination|bond)"),
    ("hydrophobic",  r"hydrophobic[\s\-]?(?:contact|interaction)"),
]

# How each type is named when counted, so a reply reads "the 3 disulfide
# bonds" and not "3 disulfide bonds" or "no metal coordinations".
_INTERACTION_TYPE_PLURAL = {
    "salt_bridge": "salt bridges", "hbond": "hydrogen bonds",
    "disulfide": "disulfide bonds", "pi_stacking": "π–π stacking contacts",
    "cation_pi": "cation–π contacts", "metal": "metal coordination contacts",
    "hydrophobic": "hydrophobic contacts",
}


def _interaction_type_target(spec: str):
    """
    (type key, matched text) when `spec` names one interaction type, else
    (None, None).

    Only the type and its own nouns may be in the string: "the disulfide
    bonds" and "disulfides" match, "CYS40 disulfide partner" does not, so a
    residue specification still goes to the normal parser.
    """
    text = (spec or "").strip().lower()
    if not text:
        return None, None
    text = re.sub(r"^(?:the|all|any|every)\s+", "", text)
    for kind, word in _INTERACTION_TYPE_WORDS:
        if re.fullmatch(rf"{word}s?(?:\s+(?:bonds?|bridges?|interactions?|"
                        rf"contacts?|pairs?|residues?|sites?))?", text):
            return kind, text
    return None, None


def tool_find_interactions(target: str = "", types: str = "",
                           radius: float = 0.0, include_water: bool = False,
                           limit: int = 25) -> ToolResult:
    """
    Find non-covalent interactions: salt bridges, hydrogen bonds and the rest.

    Args:
        target       : Restrict to interactions involving this residue, ligand
                       or chain — "BEN", "A/57", "chain B". Empty scans the
                       whole structure.
        types        : Comma-separated subset of salt_bridge, hbond, disulfide,
                       pi_stacking, cation_pi, metal, hydrophobic. Empty means
                       everything except hydrophobic contacts, of which any
                       protein has thousands.
        radius       : Override the distance cutoff for the distance-based
                       types, in Ångstroms. 0 keeps the standard criteria.
        include_water: Keep interactions where one partner is a water.
        limit        : How many interactions to list per type.

    Returns:
        A plain-text report with the counts, the criteria used and the closest
        interactions of each type.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    atoms = _atoms_of(entry)

    wanted = [t.strip().lower().replace(" ", "_").replace("-", "_")
              for t in (types or "").split(",") if t.strip()]
    aliases = {"salt": "salt_bridge", "saltbridge": "salt_bridge",
               "hydrogen_bond": "hbond", "hydrogen": "hbond", "hbonds": "hbond",
               "ss": "disulfide", "disulphide": "disulfide",
               "stacking": "pi_stacking", "pi_pi": "pi_stacking",
               "pi": "pi_stacking", "cation": "cation_pi",
               "metals": "metal", "all": None}
    resolved = []
    for t in wanted:
        t = aliases.get(t, t)
        if t is None:
            resolved = list(ixn.TYPE_LABELS)
            break
        if t in ixn.TYPE_LABELS:
            resolved.append(t)
    kinds = resolved or None

    cutoffs = {}
    if radius and float(radius) > 0:
        r = max(1.5, min(float(radius), 12.0))
        cutoffs = {"salt_bridge": r, "hbond": r, "metal": r, "hydrophobic": r}

    restrict, scope_label = None, "the whole structure"
    target = (target or "").strip()
    # Whole-structure words are no scope at all: 'protein' failed in _pick
    # and the model reported the failure as "no salt bridges in 4HHB".
    if re.fullmatch(r"(the\s+)?(whole\s+|entire\s+)?(protein|structure|complex|all|"
                    r"everything|molecule|\*)", target, re.I):
        target = ""
    # A chain is a scope, not a residue — and it must be checked before
    # _pick, which read "chain A" as VAL 1 of chain A.
    chain_m = re.fullmatch(r"(?:chain\s*)?([A-Za-z0-9])", target, re.I)
    if chain_m and chain_m.group(1).upper() in atoms["chains_present"] and (
            target.lower().startswith("chain") or len(target) == 1):
        chain = chain_m.group(1).upper()
        restrict = {(c, r, i) for c, r, i in zip(
            atoms["chain"], atoms["resseq"], atoms["icode"]) if c == chain}
        scope_label = f"chain {chain}"
        target = ""
    keys, plabel = _pocket_target(target) if target else (None, None)
    if plabel and not keys:
        return _fail(plabel)
    if keys:
        restrict, scope_label, target = set(keys), plabel, ""
    if target:
        target, msg = _generic_ligand(target, "find the interactions of")
        if msg:
            return _fail(msg)
        side, err = _pick(target, entry, cross=False)
        if err:
            hint = _pocket_hint(target)
            return _fail(err + hint, hints=["find_pockets"] if hint else None)
        else:
            restrict = {(atoms["chain"][i], atoms["resseq"][i], atoms["icode"][i])
                        for i in side["indices"]}
            scope_label = side["label"]

    result = ixn.find(atoms, types=kinds, cutoffs=cutoffs,
                      restrict_to=restrict, include_water=bool(include_water))
    found = result["interactions"]
    _store_interactions(entry, found)

    try:
        limit = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        limit = 25

    # Each row is one atom pair; one salt bridge is often 2-4 of them. Said
    # plainly, or "63 salt bridge" here and detect_salt_bridges' "34 pairs"
    # read as two different answers.
    def _pairs(kind):
        return len({frozenset((f["a_label"], f["b_label"])) for f in found
                    if f["type"] == kind})

    def _count(kind, n):
        p = _pairs(kind)
        return f"{n} atom contacts, {p} residue pairs" if p != n else f"{n}"

    lines = [f"Interactions in {entry['pdb_id']} — {scope_label}"]
    if not found:
        lines.append("  none found with these criteria")
    else:
        summary = ", ".join(f"{ixn.TYPE_LABELS[k].lower()}: "
                            f"{_count(k, result['counts'][k])}"
                            for k, _, _ in ixn.INTERACTION_TYPES
                            if result["counts"].get(k))
        lines.append(f"  {summary}")

    for kind, label, _ in ixn.INTERACTION_TYPES:
        hits = [f for f in found if f["type"] == kind]
        if not hits:
            continue
        lines.append("")
        lines.append(f"{label.upper()} ({_count(kind, len(hits))})")
        for f in hits[:limit]:
            row = (f"  {f['a_label']:<14} {f['a_atom']:<4} — "
                   f"{f['b_label']:<14} {f['b_atom']:<4} {f['distance']:.2f} Å")
            if f["note"]:
                row += f"   [{f['note']}]"
            lines.append(row)
        if len(hits) > limit:
            lines.append(f"  …and {len(hits) - limit} more")

    lines.append("")
    lines.append("Criteria used:")
    for c in result["criteria"]:
        lines.append(f"  {c}")
    if found:
        lines.append("")
        lines.append(f"Drawn in the viewer as coloured dashed lines "
                     f"({min(len(found), MAX_INTERACTION_LINES)} of {len(found)}).")

    # Pairs by type: what the disulfide nudge and the fact check read.
    pairs = {}
    for f in found:
        pairs.setdefault(f["type"], set()).add(
            " — ".join(sorted((f["a_label"], f["b_label"]))))
    state.interaction_msg = _ok(
        "\n".join(lines),
        {"pdb_id": entry["pdb_id"], "scope": scope_label,
         "types": kinds or "default", "counts": dict(result["counts"]),
         "residue_pairs": {k: len(v) for k, v in pairs.items()},
         "pairs": {k: sorted(v)[:100] for k, v in pairs.items()},
         "disulfides": len(pairs.get("disulfide", ()))},
        hints=["highlight interactions"] if found else None)
    return state.interaction_msg


def tool_highlight(target: str, style: str = "ball+stick",
                   color: str = "yellow", zoom: bool = True) -> ToolResult:
    """
    Highlight one or more residues, ligands or regions in the viewer.

    Args:
        target: What to highlight — a residue ("A/57"), a ligand ("BEN"), a
                comma-separated list ("57, 102, 195"), a range ("57-102"), or
                "interactions" to highlight everything from the last scan.
        style : NGL representation type; ball+stick reads best for a few
                residues, surface or cartoon for a region.
        color : Colour name or scheme.
        zoom  : Move the camera to the highlighted region.

    Returns:
        Confirmation naming what was highlighted, or an error message.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    atoms = _atoms_of(entry)

    keys, labels = [], []
    spec = (target or "").strip()

    if spec.lower() in ("interactions", "interaction", "contacts", "last"):
        if not state.interactions:
            return _fail("No interactions have been found yet — run find_interactions first.",
                         hints=["find_interactions"])
        sels = []
        for m in state.interactions:
            for end in (m["a"], m["b"]):
                residue = end.split(".")[0]
                if residue not in sels:
                    sels.append(residue)
        ngl = " or ".join(sels)
        labels = [f"{len(sels)} residues from the last interaction scan"]
    elif spec in state.selections and spec != "highlight":
        # A selection a tool just made: select_within('heme_neighbors') then
        # highlight('heme_neighbors') failed twice with "could not make sense
        # of 'heme', 'neighbors'" (S7 self-check eval).
        ngl, labels = state.selections[spec], [f"the selection '{spec}'"]
    elif _interaction_type_target(spec)[0] is not None:
        kind, _ = _interaction_type_target(spec)
        hits = [m for m in state.interactions if m["type"] == kind]
        label_of = _INTERACTION_TYPE_PLURAL[kind]
        if not state.interactions:
            return _fail("No interactions have been found yet — run find_interactions first.",
                         hints=["find_interactions"])
        if not hits:
            return _fail(f"The last interaction scan found no {label_of} — "
                         "run find_interactions again for that type.",
                         hints=["find_interactions"])
        sels = []
        for m in hits:
            for end in (m["a"], m["b"]):
                residue = end.split(".")[0]
                if residue not in sels:
                    sels.append(residue)
        ngl = " or ".join(sels)
        labels = [f"{len(sels)} residues in the {len(hits)} {label_of} "
                  "from the last scan"]
    elif _pocket_target(spec) != (None, None):
        pocket_keys, label = _pocket_target(spec)
        if pocket_keys is None:
            return _fail(label)
        ngl, labels = keys_to_ngl(pocket_keys), [label]
    elif _conserved_target(spec) != (None, None):
        cons_keys, label = _conserved_target(spec)
        if cons_keys is None:
            return _fail(label, hints=["score_conservation"])
        ngl, labels = keys_to_ngl(cons_keys), [label]
    else:
        for piece in [p for p in spec.split(",") if p.strip()]:
            piece = piece.strip()
            # Spelled-out ranges the model writes: "A/20 to A/30",
            # "20 to 30 in chain A", "residues 20-30 of chain A".
            piece = re.sub(r"^(?:residues?\s+)", "", piece, flags=re.I)
            cm = re.search(r"\s+(?:in|of|on)?\s*chain\s+([A-Za-z0-9])$", piece, re.I)
            if cm:
                piece = f"{cm.group(1)}/{piece[:cm.start()].strip()}"
            piece = re.sub(r"(\d+)\s*(?:to|through|–|-)\s*(?:[A-Za-z0-9][/:])?(\d+)$",
                           r"\1-\2", piece)
            # A range like "57-102" is a region, not two residues.
            m = re.fullmatch(r"(?:([A-Za-z0-9])[/:])?(\d+)\s*[-–]\s*(\d+)", piece)
            if m:
                chain, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
                for i in range(len(atoms["resseq"])):
                    if lo <= atoms["resseq"][i] <= hi and (
                            not chain or atoms["chain"][i].upper() == chain.upper()):
                        key = (atoms["chain"][i], atoms["resseq"][i], atoms["icode"][i])
                        if key not in keys:
                            keys.append(key)
                labels.append(f"{piece} ({len([k for k in keys])} residues)")
                continue
            side, err = _pick(piece, entry, cross=False)
            if err:
                return _fail(err)
            for i in side["indices"]:
                key = (atoms["chain"][i], atoms["resseq"][i], atoms["icode"][i])
                if key not in keys:
                    keys.append(key)
            labels.append(side["label"])
        if not keys:
            return _fail("Nothing to highlight — name a residue, ligand or range.")
        ngl = keys_to_ngl(keys)

    if style not in NGL_REP_TYPES:
        style = "ball+stick"
    color = _normalise_color(color)

    name = "highlight"
    state.selections[name] = ngl
    state.representations = [
        r for r in state.representations if r.get("_sel_name") != name
    ]
    state.representations.append({
        "id": uuid.uuid4().hex[:8], "type": style, "selection": ngl,
        "color": color, "transparency": 0.0, "visible": True,
        "sid": entry["sid"], "_sel_name": name,
    })
    if zoom:
        state.camera_target = ngl
    return _ok(f"Highlighted {'; '.join(labels)} in {entry['pdb_id']} as {style} "
               f"({color}). Saved as the selection 'highlight'.",
               {"pdb_id": entry["pdb_id"], "targets": labels, "ngl": ngl,
                "style": style, "color": color, "zoomed": bool(zoom)})


def tool_measure_angle(a: str, b: str, c: str) -> ToolResult:
    """
    Measure the angle at residue `b` between residues `a` and `c`.

    Uses each residue's representative atom (CA for protein, C4' or P for
    nucleic acids), or the named atom when the specification gives one.

    Args:
        a, b, c: Residue specifications; the angle is measured at `b`.

    Returns:
        The angle in degrees, or an error message.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)

    points, labels = [], []
    for spec_text in (a, b, c):
        side, err = _pick(spec_text, entry, cross=True)
        if err:
            return _fail(err)
        idx = mz._representative(side["atoms"], side["indices"]) or side["indices"][0]
        points.append(side["atoms"]["xyz"][idx])
        labels.append(side["label"])

    value = mz.angle(*points)
    if value is None:
        return _fail("Two of those points coincide, so there is no angle to measure.")
    return _ok(f"Angle at {labels[1]} between {labels[0]} and {labels[2]}: "
               f"{value:.1f}°", {"points": labels, "angle": round(value, 1)})


def tool_measure_dihedral(a: str, b: str, c: str, d: str) -> ToolResult:
    """
    Measure the torsion angle about the b–c axis, in degrees.

    Uses each residue's representative atom unless the specification names one,
    so a backbone torsion is written out atom by atom — phi for residue 57 is
    `56.C`, `57.N`, `57.CA`, `57.C`.

    Args:
        a, b, c, d: Four residue or atom specifications, in order along the
                    torsion.

    Returns:
        The signed torsion in degrees, or an error message.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)

    points, labels = [], []
    for spec_text in (a, b, c, d):
        side, err = _pick(spec_text, entry, cross=True)
        if err:
            return _fail(err)
        idx = mz._representative(side["atoms"], side["indices"]) or side["indices"][0]
        points.append(side["atoms"]["xyz"][idx])
        labels.append(f"{side['label']}·{side['atoms']['name'][idx]}")

    value = mz.dihedral(*points)
    if value is None:
        return _fail("Those four points are collinear, so there is no torsion to measure.")
    return _ok(f"Dihedral {labels[0]} → {labels[1]} → {labels[2]} → {labels[3]}: "
               f"{value:.1f}°", {"points": labels, "dihedral": round(value, 1)})


def tool_find_contacts(target: str, radius: float = 4.0,
                       include_water: bool = False) -> ToolResult:
    """
    List every residue within a cutoff of a residue or ligand.

    This is the tool for "what does the ligand bind to" and "what surrounds
    residue 57". Distances are the closest approach between any two atoms, not
    centre-to-centre, since that is what decides whether two residues interact.

    Args:
        target       : Residue or ligand — "BEN", "A/57", "HIS57", "03Q".
        radius       : Cutoff in Ångstroms; 4.0 catches direct contacts,
                       5–6 the wider shell.
        include_water: Include water molecules in the shell.

    Returns:
        A ranked plain-text list, or an error message.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    # An empty target here is "the ligand" with the noun dropped: qwen2.5:7b
    # sent target='' for "what does the ligand bind to" after a find_pockets
    # turn, got "no residue was named", and told the user 4HHB has no ligand.
    target = (target or "").strip()
    # "pocket N" (after find_pockets): contacts of whatever the file has bound
    # there, or the lining itself for an empty pocket. Failing on it sent the
    # model back to find_pockets, whose report it then garbled.
    keys, plabel = _pocket_target(target) if target else (None, None)
    if plabel and not keys:
        return _fail(plabel)
    if keys:
        m = re.search(r"(\d+)", target)
        p = state.pockets["by_rank"][int(m.group(1))]
        if not p.get("occupants"):
            # An answer, not a failure: the lining is what surrounds an empty pocket.
            return _ok(f"Nothing is bound in {plabel.split(' (')[0]} of {entry['pdb_id']} — "
                       f"it is empty in this file. Its lining residues: {_pocket_residues(p)}.",
                       {"pocket": p["rank"], "occupants": [],
                        "lining": [f"{r[3]}{r[1]}{r[2]}:{r[0]}" for r in p["residues"]]})
        occ = p["occupants"][0]
        target = occ["label"].split(" ", 1)[1]           # "HEM B/148" -> "B/148"
    target, msg = _generic_ligand(target or "ligand", "list the residues in contact with")
    if msg:
        return _fail(msg)
    side, err = _pick(target, entry, cross=False)
    if err:
        hint = _pocket_hint(target)
        return _fail(err + hint, hints=["find_pockets"] if hint else None)

    try:
        radius = float(radius)
    except (TypeError, ValueError):
        radius = 4.0
    radius = max(1.0, min(radius, 15.0))

    # A ligand code with several copies (4HHB: HEM in all four chains) gets
    # every copy searched: reporting only the first led the model to invent
    # results for the others.
    groups = side["groups"]
    code = groups[0][0].split()[0].upper()
    data = {"pdb_id": entry["pdb_id"], "target": side["label"], "radius": radius}
    if (len(groups) > 1 and target.strip().upper() == code
            and code not in srep.STANDARD_AA):
        per = 15
        data["copies"] = {}
        lines = [f"'{target}' has {len(groups)} copies in {entry['pdb_id']}; "
                 f"residues within {radius:g} Å of each:"]
        for label, indices in groups[:6]:
            found = mz.contacts(side["atoms"], indices, radius,
                                include_water=bool(include_water))
            data["copies"][label] = {c["label"]: round(c["distance"], 2) for c in found}
            lines.append(f"{label} ({len(found)} found)" + (":" if found else
                         f" — nothing within {radius:g} Å."))
            for c in found[:per]:
                lines.append(f"  {c['label']:<24} {c['distance']:.2f} Å   "
                             f"({c['atoms'][0]} → {c['atoms'][1]})")
            if len(found) > per:
                lines.append(f"  …and {len(found) - per} more")
        if len(groups) > 6:
            lines.append(f"({len(groups) - 6} more copies not listed — add a chain to pick one.)")
        return _ok("\n".join(lines), data)

    found = mz.contacts(side["atoms"], side["indices"], radius,
                        include_water=bool(include_water))
    data["contacts"] = {c["label"]: round(c["distance"], 2) for c in found}
    if not found:
        # A real empty shell, not a failed search.
        return _ok(f"Nothing is within {radius:g} Å of {side['label']} in "
                   f"{entry['pdb_id']}.", data)

    lines = [f"Residues within {radius:g} Å of {side['label']} in {entry['pdb_id']} "
             f"({len(found)} found):"]
    for c in found[:40]:
        lines.append(f"  {c['label']:<24} {c['distance']:.2f} Å   "
                     f"({c['atoms'][0]} → {c['atoms'][1]})")
    if len(found) > 40:
        lines.append(f"  …and {len(found) - 40} more")
    if side["note"]:
        lines.append(f"  note: {side['note']}")
    return _ok("\n".join(lines), data)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
