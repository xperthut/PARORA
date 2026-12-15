# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — ask_user, list_structures, selections, show/hide/color/transparency.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.science import *  # noqa: F401,F403


def tool_ask_user(question: str, options) -> ToolResult:
    """
    Put a clarifying question to the user instead of guessing.

    Args:
        question: One short question.
        options : 2-4 concrete readings of the request. A single string of
                  comma/semicolon/newline-separated choices is split, since a
                  small model sometimes sends the list that way.

    Returns:
        NEEDS USER CHOICE text, or why the question could not be asked.
    """
    if isinstance(options, str):
        options = [o.strip(" -*0123456789.)") for o in re.split(r"[;\n]|,\s(?=[A-Z])", options)]
    options = [o for o in options if str(o).strip()]
    if not question.strip():
        return _fail("ask_user needs a question.")
    return ask_clarification(question, options)


def tool_list_structures() -> ToolResult:
    """Describe every structure currently in the scene and how it is placed."""
    if not structures():
        return _ok("No structures are loaded.", {"loaded": []})
    lines = []
    for s in structures():
        bits = [s["pdb_id"]]
        if s["sid"] == state.active_sid:
            bits.append("(active)")
        if not s["visible"]:
            bits.append("(hidden)")
        if s["fit"]:
            bits.append(f"— superposed: {s['fit']}")
        chains = chain_map_line(s, (state.focus or {}).get("accession", ""),
                                show_drawn=True)
        if chains:
            bits.append(f"— {chains}")
        lines.append(" ".join(bits))
    return _ok("Loaded structures: " + "\n".join(lines),
               {"loaded": [s["pdb_id"] for s in structures()],
                "active": (active_structure() or {}).get("pdb_id"),
                "chains": {s["pdb_id"]: {c["chain"]: c["molecule"] for c in chain_molecules(s)}
                           for s in structures()}})


def _ngl_resname(resname: str) -> str:
    """
    Render a residue name as an unambiguous NGL selection token.

    NGL classifies a bare token as a residue name only when
    isNaN(parseInt(token)) holds. Modern PDB chemical component ids often start
    with a digit ("03Q", "1N1"), for which parseInt succeeds, so NGL would read
    them as a residue *number* and silently select the wrong atoms. The
    bracketed form is tested earlier in NGL's parser and always means resname.
    """
    rn = resname.strip().upper()
    return f"[{rn}]" if rn and rn[0].isdigit() else rn


def _chain_ids_present(u) -> list:
    """Chain ids in the active structure, in file order ([] when unknown)."""
    if u is None:
        return []
    try:
        ids = getattr(u.atoms, "chainIDs", None)
        if ids is None or not len(ids):
            ids = u.atoms.segids
        return list(dict.fromkeys(str(c) for c in ids if str(c).strip()))
    except Exception:
        return []


# "chain A", "chains C-K", "chains C:K", "chains C to K", "chains A, B and D".
# Each id must be a lone character, so "chain A and not chain B" stops at "and".
_CHAIN_LIST_RE = re.compile(
    r"\bchains?\s+([A-Za-z0-9](?:\s*(?:,|&|/|-|:|\band\b|\bor\b|\bto\b|\bthrough\b|\bthru\b)"
    r"\s*[A-Za-z0-9](?![A-Za-z0-9]))*)(?![A-Za-z0-9])",
    re.IGNORECASE)


def _chain_list_to_ngl(expression: str, u=None) -> str:
    """
    Rewrite every "chain(s) <ids>" phrase in an expression as NGL chain syntax.

    NGL has no "chain" keyword; passed through, "chains C:K" parsed as junk
    and colouring "the other chains" grey painted every chain grey. Ranges
    ("C-K", "C:K", "C to K") expand over the chains actually in the structure
    when it is known, else over the alphabet.
    """
    present = _chain_ids_present(u)

    def expand(spec: str) -> list:
        ids = []
        for part in re.split(r"\s*(?:,|&|/|\band\b|\bor\b)\s*", spec, flags=re.I):
            m = re.fullmatch(r"([A-Za-z0-9])\s*(?:-|:|\bto\b|\bthrough\b|\bthru\b)\s*([A-Za-z0-9])",
                             part.strip(), re.I)
            if m:
                lo, hi = m.group(1), m.group(2)
                if lo in present and hi in present:
                    i, j = present.index(lo), present.index(hi)
                    ids += present[min(i, j):max(i, j) + 1]
                else:
                    ids += [chr(c) for c in range(ord(lo), ord(hi) + 1)]
            elif part.strip():
                ids.append(part.strip())
        return list(dict.fromkeys(ids))

    def sub(m):
        ids = expand(m.group(1))
        if len(ids) == 1:
            return f":{ids[0]}"
        return "(" + " or ".join(f":{c}" for c in ids) + ")"

    return _CHAIN_LIST_RE.sub(sub, expression)


# Words NGL's selection language understands. Anything else lowercase and
# alphabetic in a selection is English the translation missed — NGL would
# read it as a residue name and quietly select the wrong atoms.
_NGL_WORDS = {
    "and", "or", "not", "all", "none", "protein", "nucleic", "rna", "dna",
    "polymer", "hetero", "ligand", "ion", "saccharide", "sugar", "water",
    "organic", "backbone", "sidechain", "sidechainattached", "helix", "sheet",
    "turn", "hydrophobic", "hydrophilic", "aromatic", "polar", "charged",
    "acidic", "basic", "small", "nucleophilic", "amid", "aliphatic", "cyclic",
    "bonded", "ring", "metal", "cg", "hydrogen", "helix", "within",
}


def _ngl_unknown_words(ngl_sel: str) -> list:
    """Lowercase words in an NGL selection that NGL does not know."""
    stripped = re.sub(r"\[[^\]]*\]|[:_@.#%/^][A-Za-z0-9,*-]*", " ", ngl_sel or "")
    return [w for w in re.findall(r"\b[a-z][a-z]+\b", stripped)
            if w not in _NGL_WORDS]


def _expression_to_ngl(expression: str, u) -> tuple[str, str]:
    """
    Translate a PyMOL-style / plain-English expression to an NGL selection string.

    Handles keyword aliases, chain identifiers, residue names, element symbols,
    secondary structure codes, and non-standard residue detection (via MDAnalysis
    when available). Returns (ngl_string, human_label).
    """
    # Hallucinated residue names the LLM sometimes invents instead of "protein"
    _FAKE_RESNAMES = {"STANDARD", "CANONICAL", "NORMAL", "RESIDUE", "AMINO", "AMINOACID"}

    # Direct keyword map: plain-English / PyMOL → NGL selection strings
    ngl_map = {
        # protein / standard residues
        "protein": "protein",
        "polymer.protein": "protein",
        "standard": "protein",
        "standard residues": "protein",
        "std_res": "protein",
        "canonical residues": "protein",
        "amino acids": "protein",
        "amino acid": "protein",
        "std": "protein",
        "ATOM": "protein",
        # ligand / small molecules
        "ligand": "ligand",
        "small molecule": "ligand",
        "small molecules": "ligand",
        "organic": "organic",
        "HETATM": "ligand",
        # solvent / hetero
        "solvent": "water",
        "water": "water",
        "hetero": "hetero",
        # structural
        "backbone": "backbone",
        "sidechain": "sidechain",
        "nucleic": "nucleic",
        "dna": "nucleic",
        "rna": "nucleic",
        # chains (bare word = all polymer chains)
        "chain": "polymer",
        "chains": "polymer",
        "all chains": "polymer",
    }

    expr_lower = expression.strip().lower()

    if expr_lower in ngl_map:
        return ngl_map[expr_lower], expr_lower

    # "chain A" → NGL ":A"
    # Residue numbers, optionally with a chain: "resi 58", "resid 20-30 and
    # chain A", "residue 58 of chain A". NGL has no 'resi' keyword — passed
    # through, "resi 58" silently matched residue 58 of every chain.
    m = re.fullmatch(r"(?:resi|resid|resnum|residues?)\s+(\d+)(?:\s*(?:-|to|through)\s*(\d+))?"
                     r"(?:\s+(?:and\s+|in\s+|of\s+|on\s+)?(?:chain|segid)\s+([a-z0-9]))?",
                     expr_lower)
    if m:
        lo, hi, chain = m.group(1), m.group(2), m.group(3)
        ngl = (f"{lo}-{hi}" if hi else lo) + (f":{chain.upper()}" if chain else "")
        label = (f"residues {lo}-{hi}" if hi else f"residue {lo}") + (
            f" of chain {chain.upper()}" if chain else " (every chain)")
        return ngl, label

    if _CHAIN_LIST_RE.fullmatch(expression.strip()):
        return _chain_list_to_ngl(expression.strip(), u), expression.strip()

    # "resn HEM and chain A" → NGL "HEM and :A". The single-name branch below
    # took the last word as the residue name, so this selected residue "A".
    if (re.match(r"(?:resn|resname)\s", expr_lower)
            and not re.fullmatch(r"(?:resn|resname)\s+\S+", expr_lower)):
        ngl = re.sub(r"\b(?:resn|resname)\s+([A-Za-z0-9]+)",
                     lambda mm: _ngl_resname(mm.group(1)), expression.strip(), flags=re.I)
        return _chain_list_to_ngl(ngl, u), expression.strip()

    # "resn ATP" / "resname ATP" → NGL "[ATP]"
    if expr_lower.startswith("resn ") or expr_lower.startswith("resname "):
        resname = expression.split()[-1].upper()
        # Guard against hallucinated residue names that mean "protein"
        if resname in _FAKE_RESNAMES:
            return "protein", "standard residues (protein)"
        return _ngl_resname(resname), f"resname {resname}"

    # "symbol C" → NGL "_C" (element selection)
    if expr_lower.startswith("symbol "):
        elem = expression.split()[-1].upper()
        return f"_{elem}", f"element {elem}"

    # "ss H/S/L" → NGL secondary structure keyword
    if expr_lower.startswith("ss "):
        ss_char = expression.split()[-1].upper()
        ss_map = {"H": "helix", "S": "sheet", "L": "turn"}
        ngl = ss_map.get(ss_char, "helix")
        return ngl, ngl

    # Non-standard residues — use MDAnalysis to enumerate them when available
    if "non-standard" in expr_lower or "nonstandard" in expr_lower:
        if u:
            std = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                   "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
                   "DA","DC","DG","DT","A","C","G","U","HOH","WAT","TIP","TIP3"}
            try:
                all_res = set(u.select_atoms("not water").resnames)
                nonstd = sorted(all_res - std)
                if nonstd:
                    # Use NGL residue-name selection — robust across PDB sources
                    ngl = " or ".join(_ngl_resname(r) for r in nonstd)
                    label = f"non-standard ({', '.join(nonstd)})"
                else:
                    ngl = "hetero"
                    label = "non-standard residues (hetero fallback)"
            except Exception:
                ngl = "hetero"
                label = "non-standard residues (hetero fallback)"
        else:
            ngl = "hetero"
            label = "non-standard residues (hetero fallback)"
        return ngl, label

    # "b > 50" — B-factor filter; cap serial list at 800 to avoid JS overflow
    if expr_lower.startswith("b "):
        if u:
            try:
                ag = u.select_atoms(f"tempfactor {expression[2:]}")
                serials = list(ag.atoms.ids[:800])
                if serials:
                    return "@" + ",".join(map(str, serials)), f"B-factor {expression[2:]}"
            except Exception:
                pass
        return "all", "B-factor filter (MDAnalysis unavailable)"

    # "chain A" inside a compound expression ("protein and not chain A") →
    # ":A". The whole-string case is handled above; this catches the rest.
    ngl = _chain_list_to_ngl(expression, u)
    ngl = re.sub(r"\bsegid\s+([A-Za-z0-9])\b", r":\1", ngl, flags=re.IGNORECASE)
    return ngl, expression


def _add_highlight(ngl: str, name: str) -> None:
    """Add a ball+stick highlight layer for a new selection (like PyMOL's pink highlight)."""
    highlight_colors = [
        "yellow", "orange", "hotpink", "cyan", "lime",
        "magenta", "gold", "tomato", "deepskyblue", "greenyellow",
    ]
    # Remove any previous highlight for the same selection name before adding a fresh one
    state.representations = [
        r for r in state.representations
        if not r.get("_sel_name") == name
    ]
    color_idx = len(state.selections) % len(highlight_colors)
    state.representations.append({
        "type": "ball+stick",
        "selection": ngl,
        "color": highlight_colors[color_idx],
        "transparency": 0.0,
        "sid": _scope_for(ngl),
        "_sel_name": name,   # internal tag used for later removal by tool_hide
    })


def tool_select(name: str, expression: str) -> ToolResult:
    """
    Create a named selection and immediately highlight it in the viewer.

    Translates the expression to an NGL selection string, optionally validates
    it against MDAnalysis, stores it under the given name, and adds a
    colour-coded ball+stick highlight layer.

    Expression examples:
      protein, ligand, organic, chain A, resn ATP, ss H, ss S,
      symbol C, b > 50, non-standard residues

    Args:
        name      : Short label for the selection (e.g. "atp_res", "chain_b").
        expression: Plain-English or PyMOL-style selection expression.

    Returns:
        Status string describing the resulting NGL selection, or a warning
        if the selection matches zero atoms in the current structure.
    """
    u = get_universe()
    ngl, label = _expression_to_ngl(expression, u)

    # Warn early if MDAnalysis confirms the selection is empty
    if u and not ngl.startswith("@"):
        try:
            mda_expr = _ngl_to_mda_approx(ngl)
            count = len(u.select_atoms(mda_expr))
            if count == 0:
                return _fail(
                    f"Warning: '{expression}' matched 0 atoms in {state.pdb_id}. "
                    f"This structure may not contain that residue/selection. "
                    f"Nothing was highlighted.", {"atoms": 0}
                )
        except Exception:
            pass

    state.selections[name] = ngl
    _add_highlight(ngl, name)
    short = ngl[:60] + "..." if len(ngl) > 60 else ngl
    return _ok(f"Selection '{name}' ({label}) highlighted as ball+stick. NGL: {short}",
               {"name": name, "ngl": ngl})


_AA_FULL_NAMES = re.compile(
    r"\b(alanine|arginine|asparagine|aspartate|aspartic acid|cysteine|glutamine|glutamate|"
    r"glutamic acid|glycine|histidine|isoleucine|leucine|lysine|methionine|phenylalanine|"
    r"proline|serine|threonine|tryptophan|tyrosine|valine|residues?|resid|res)\b", re.I)


def _residue_target_mda(text: str) -> str | None:
    """
    An MDAnalysis selection for one residue written the way people write it
    (measure.parse_spec), or None when the text is not one residue. Only the
    number and chain are used: a one-letter code glued to the number ("K63")
    reads as a residue name to parse_spec, and the number is what was meant.
    """
    sp = mz.parse_spec(_AA_FULL_NAMES.sub(" ", text or ""))
    if sp["resseq"] is None or sp["extra"] or sp["atom"]:
        return None
    sel = f"resid {sp['resseq']}"
    if sp["chain"]:
        sel += f" and segid {sp['chain']}"
    return sel


def tool_select_within(name: str, radius: float, target_selection: str) -> ToolResult:
    """Select all atoms within `radius` Å of `target_selection`, expanded to whole residues."""
    u = get_universe()
    if not u:
        # Approximate fallback when MDAnalysis is unavailable
        ngl = f"({resolve_selection(target_selection)}) or polymer"
        state.selections[name] = ngl
        return _ok("MDAnalysis unavailable; approximate selection stored",
                   {"name": name, "approximate": True})

    try:
        try:
            target_ag = u.select_atoms(_ngl_to_mda_approx(resolve_selection(target_selection)))
        except Exception:
            target_ag = None
        if target_ag is None or len(target_ag) == 0:
            # "residue K63", "lysine 63", "A/63", "Lys63 of chain A": the
            # selection language has none of these (S18 eval: 'Unknown
            # selection token: residue' skipped a GROMACS setup behind it).
            fallback = _residue_target_mda(target_selection)
            if fallback is None:
                raise ValueError(f"nothing matches '{target_selection}'")
            target_ag = u.select_atoms(fallback)
            if len(target_ag) == 0:
                raise ValueError(f"nothing matches '{target_selection}'")
        nearby = u.select_atoms(f"byres (around {radius} group target)", target=target_ag)
        ngl = mda_to_ngl_serial(nearby)
        state.selections[name] = ngl
        return _ok(f"Selection '{name}': {len(nearby.residues)} residues within {radius}Å "
                   f"of '{target_selection}'",
                   {"name": name, "residues": len(nearby.residues), "radius": radius,
                    "residue_ids": [f"{r.resname}{r.resid}:{r.segid}"
                                    for r in nearby.residues[:200]]})
    except Exception as e:
        return _fail(f"Error: {e}")


def tool_select_by_bfactor(name: str, operator: str, threshold: float) -> ToolResult:
    """
    Select atoms where B-factor satisfies the given comparison.

    Args:
        name      : Label for the resulting named selection.
        operator  : Comparison operator, either ">" or "<".
        threshold : B-factor cutoff value.

    Returns:
        Status string with the atom count, or an error message.
    """
    u = get_universe()
    if not u:
        return _fail("MDAnalysis unavailable", {"unavailable": "mdanalysis"})
    try:
        # MDAnalysis compares attributes only through `prop`; a bare
        # "tempfactor > 50" failed to parse on every call.
        ag = u.select_atoms(f"prop tempfactor {operator} {float(threshold)}")
        ngl = mda_to_ngl_serial(ag)
        state.selections[name] = ngl
        return _ok(f"Selection '{name}': {len(ag)} atoms with B-factor {operator} {threshold}",
                   {"name": name, "atoms": len(ag), "residues": len(ag.residues)})
    except Exception as e:
        return _fail(f"Error: {e}")


def _normalise_color(color: str) -> str:
    """
    Map a user/LLM colour word onto a scheme NGL actually understands.

    NGL has no "spectrum" scheme -- the rainbow-by-residue equivalent is
    "residueindex" -- and an unrecognised name is silently ignored by NGL
    rather than raising, so aliases are resolved here instead.
    """
    c = (color or "element").lower().strip()
    aliases = {
        "spectrum": "residueindex", "rainbow": "residueindex",
        "chain": "chainname", "chains": "chainname",
        "ss": "sstruc", "secondary structure": "sstruc",
        "b": "bfactor", "b-factor": "bfactor", "temperature": "bfactor",
        "atom": "element", "cpk": "element",
        "gray": "grey", "hydrophobic": "hydrophobicity",
    }
    c = aliases.get(c, c)
    if c in NGL_COLOR_SCHEMES.values():
        return c
    return c   # a plain CSS/NGL colour name such as "red" is passed through


def tool_show(rep_type: str, selection: str, color: str = "element",
              exclusive: bool = False) -> ToolResult:
    """
    Add or replace a visual representation layer for a given selection.

    Normalises PyMOL/VMD representation names to their NGL equivalents, resolves
    named selections to NGL strings, and deduplicates by removing any existing
    layer of the same type+selection before appending the new one.

    Args:
        rep_type : Representation style (e.g. "cartoon", "surface", "licorice").
        selection: Named selection key or raw NGL expression.
        color    : NGL color scheme or named color (default: "element").
        exclusive: When True ("show only X"), every other representation is
            dropped first — otherwise the structure's default full-coverage
            layer (e.g. "protein", added on load) keeps drawing everything
            else right alongside the new one.

    Returns:
        Confirmation string.
    """
    # Map PyMOL/VMD names → NGL.js equivalents. licorice is NOT collapsed into
    # ball+stick: NGL has a distinct licorice representation of its own.
    rep_aliases = {
        "sticks":    "licorice",
        "stick":     "licorice",
        "spheres":   "spacefill",
        "sphere":    "spacefill",
        "vdw":       "spacefill",
        "lines":     "line",
        "dots":      "point",
        "mesh":      "surface",
        "putty":     "tube",
        "wire":      "line",
        "ball and stick": "ball+stick",
        "ball-and-stick": "ball+stick",
    }
    rep_type = rep_aliases.get(rep_type.lower().strip(), rep_type.lower().strip())

    # NGL silently ignores an unknown representation type, which looks to the
    # user like the command was simply dropped. Fail loudly instead.
    if rep_type not in NGL_REP_TYPES:
        return _fail(f"Unknown representation '{rep_type}'. Valid styles: "
                     + ", ".join(NGL_REP_TYPES), {"options": list(NGL_REP_TYPES)})

    color = _normalise_color(color)

    # Named selections take priority; otherwise translate the expression to NGL
    sels = state.selections
    if selection in sels:
        ngl_sel = sels[selection]
    else:
        u = get_universe()
        ngl_sel, _ = _expression_to_ngl(selection, u)

    if exclusive:
        state.representations = []
    else:
        # Replace any existing representation of the same type+selection instead of stacking
        state.representations = [
            r for r in state.representations
            if not (r["type"] == rep_type and r["selection"] == ngl_sel)
        ]
    state.representations.append({
        "type": rep_type, "selection": ngl_sel,
        "color": color, "transparency": 0.0,
        "sid": _scope_for(ngl_sel),
    })
    suffix = " — everything else hidden" if exclusive else ""
    return _ok(f"Showing {rep_type} for '{selection}' ({color}){suffix}",
               {"rep_type": rep_type, "ngl": ngl_sel, "color": color,
                "exclusive": bool(exclusive)})


def tool_hide(selection: str) -> ToolResult:
    """
    Hide a selection: drop any layer that is exactly it, and narrow every
    broader surviving layer so it no longer draws those atoms either.

    A structure loads with one "protein"/"all"-scoped cartoon layer covering
    every chain. Asking to hide one chain out of several used to only ever
    remove a layer whose stored selection matched the hidden one exactly —
    which that catch-all layer never does, so it kept right on drawing the
    "hidden" chain and the request silently did nothing. Narrowing every
    other surviving layer with "and not (<hidden>)" is what actually removes
    those atoms from the picture regardless of which layer was drawing them.

    Args:
        selection: Named selection key or raw NGL expression to hide.

    Returns:
        Status string describing what changed.
    """
    ngl_sel = resolve_selection(selection)
    before = len(state.representations)
    exclude_clause = f"and not ({ngl_sel})"
    survivors = []
    narrowed = 0
    for r in state.representations:
        # Match by internal selection-name tag OR by NGL string — not both simultaneously
        if r.get("_sel_name") == selection or r["selection"] == ngl_sel:
            continue
        if exclude_clause not in r["selection"]:
            r["selection"] = f"{r['selection']} {exclude_clause}"
            narrowed += 1
        survivors.append(r)
    state.representations = survivors
    removed = before - len(survivors)
    detail = ", ".join(
        p for p in (
            f"removed {removed} layer(s)" if removed else "",
            f"narrowed {narrowed} layer(s) to exclude it" if narrowed else "",
        ) if p
    ) or "no matching layers found"
    return _ok(f"Hid '{selection}' ({detail})",
               {"ngl": ngl_sel, "removed": removed, "narrowed": narrowed})


def tool_hide_all() -> ToolResult:
    """Remove every representation layer from the viewer, leaving a blank canvas."""
    n = len(state.representations)
    state.representations = []
    return _ok("All representations hidden", {"removed": n})


def tool_show_all(rep_type: str = "cartoon") -> ToolResult:
    """
    Replace all current representations with a single full-structure view.

    Args:
        rep_type: NGL representation type to apply to all atoms (default: "cartoon").

    Returns:
        Confirmation string.
    """
    state.representations = [
        {"type": rep_type, "selection": "all", "color": "residueindex", "transparency": 0.0}
    ]
    return _ok(f"Showing {rep_type} for all atoms", {"rep_type": rep_type})


def tool_color(color: str, selection: str) -> ToolResult:  # noqa: D401
    """
    Apply a color to all existing representation layers for a given selection.

    If no layer currently exists for the selection, a new cartoon layer is
    created with the requested color so the change is still visible.

    Args:
        color    : Named color (e.g. "red") or NGL color scheme (e.g. "bfactor").
        selection: Named selection key or raw NGL expression.

    Returns:
        Confirmation string.
    """
    color = _normalise_color(color)
    bulk = ("cartoon", "ribbon", "tube", "rope", "backbone", "trace", "surface")
    reps = state.representations

    # "the rest" / "other chains": every layer colour() carved a piece out of
    # still draws exactly what nobody has coloured yet, so recolour those.
    if _REST_RE.fullmatch((selection or "").strip()):
        rest = [r for r in reps if r["type"] in bulk and not r.get("_colored")
                and not r.get("_sel_name")]
        if not rest:
            selection = "polymer"
        else:
            for r in rest:
                r["color"] = color
            return _ok(f"Colored the rest (everything not coloured explicitly) as {color}",
                       {"color": color, "layers": len(rest)})

    ngl_sel = resolve_selection(selection)
    unknown = _ngl_unknown_words(ngl_sel)
    if unknown:
        return _fail(f"Error: could not read the selection '{selection}' (unknown word(s): "
                     f"{', '.join(unknown)}). Nothing was coloured. Use 'chain A', "
                     f"'chains C-K', 'chains C, D and E', or 'rest' for everything "
                     f"not yet coloured.", {"unknown_words": list(unknown)})

    updated = 0
    for r in reps:
        if r["selection"] == ngl_sel:
            r["color"] = color
            updated += 1
    if updated:
        return _ok(f"Colored '{selection}' as {color}",
                   {"color": color, "ngl": ngl_sel, "layers": updated})

    # No layer is exactly this selection, so the atoms are drawn by a broader
    # one (the load-time "protein" cartoon). Just stacking a coloured layer on
    # top left two cartoons over the same atoms and the old colour still
    # showed. Carve the selection out of every broader bulk layer and redraw
    # it, in the same style, with the new colour.
    exclude = f" and not ({ngl_sel})"
    added = {}
    for r in list(reps):
        if r["type"] not in bulk or r.get("_sel_name") or not r.get("visible", True):
            continue
        key = (r["type"], r.get("sid"))
        if key not in added:
            added[key] = {"type": r["type"], "selection": ngl_sel, "color": color,
                          "transparency": r.get("transparency", 0.0),
                          "sid": r.get("sid") or _scope_for(ngl_sel), "_colored": True}
        if exclude not in r["selection"]:
            r["selection"] = f"({r['selection']}){exclude}"
    if not added:
        added[("cartoon", None)] = {"type": "cartoon", "selection": ngl_sel,
                                    "color": color, "transparency": 0.0,
                                    "sid": _scope_for(ngl_sel), "_colored": True}
    reps.extend(added.values())
    return _ok(f"Colored '{selection}' as {color}",
               {"color": color, "ngl": ngl_sel, "layers": len(added)})


_REST_RE = re.compile(
    r"(?:the\s+)?(?:rest|others?|remaining|remainder|everything\s+else|"
    r"(?:all\s+)?(?:the\s+)?(?:other|remaining)\s+(?:chains?|parts?|residues?)|"
    r"rest\s+of\s+(?:the\s+)?(?:protein|chains?|structure|molecule))",
    re.IGNORECASE)


def tool_set_transparency(value: float, selection: str) -> ToolResult:
    """
    Set the transparency of all representation layers for a given selection.

    Args:
        value    : Transparency level — 0.0 is fully opaque, 1.0 fully transparent.
        selection: Named selection key or raw NGL expression.

    Returns:
        Status string with the count of updated layers.
    """
    ngl_sel = resolve_selection(selection)
    updated = 0
    for r in state.representations:
        if r["selection"] == ngl_sel:
            r["transparency"] = max(0.0, min(1.0, value))  # Clamp to [0, 1]
            updated += 1
    return _ok(f"Set transparency {value} on {updated} representation(s) for '{selection}'",
               {"value": value, "ngl": ngl_sel, "layers": updated})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
