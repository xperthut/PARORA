# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S8 automatic error recovery ladder.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.critic import *  # noqa: F401,F403


# ── Automatic error recovery (suggestion.txt S8) ─────────────────────────────
# A failed call goes down a ladder, run by code before the model reads it:
#   1. normalize   the argument that failed names something real under another
#                  spelling — retry once with that name
#   2. equivalent  the backend failed, not the input — the same question
#                  through another tool (MDAnalysis → the plain PDB parser)
#   3. ask         a name from the user's own words that this file does not
#                  use — ask_user with the file's real hetero groups
#   4. report      fail as before, plus the facts that make guessing needless
#                  (the chains present, the residue range)
# todo.txt P13: nearby_residues("A/HIS87") failed twice and the model invented
# GLN86/ASP88. In the eval traces of 2026-10-01/02, 30 distinct failures: 9 a
# structure named in a way it is not loaded ('_PREP1CRN' for 1CRN_PREP), the
# rest a residue typo ('A/LY48'), a drug's name ('erlotinib' for AQ4), a
# made-up selection name ('heme_contacts'), or a residue/chain absent.

_NOT_LOADED = re.compile(r"No structure called '([^']*)' is loaded")
_BAD_SPEC = re.compile(r"^'(.+?)' — (?:could not make sense of|nothing matches)|"
                       r"Could not work out what '(.+?)' refers to|"
                       r"Unknown selection token: '([^']+)'")
_BACKEND_FAILED = re.compile(r"^Tool error:|MDAnalysis unavailable|Unknown selection token|"
                             r"SelectionError|^Error (?:measuring|detecting)", re.I)

# Common names a file may not carry in HETNAM/HETSYN.
_LIGAND_WORDS = {
    "heme": {"HEM", "HEC", "HEA", "HEB"}, "haem": {"HEM", "HEC", "HEA", "HEB"},
    "phosphate": {"PO4"}, "sulfate": {"SO4"}, "sulphate": {"SO4"},
    "glycerol": {"GOL"}, "zinc": {"ZN"}, "magnesium": {"MG"}, "calcium": {"CA"},
    "iron": {"FE", "FE2"}, "chloride": {"CL"}, "sodium": {"NA"}, "potassium": {"K"},
}

# Synonyms for matching a made-up selection name to one that exists.
_SEL_WORDS = {"heme": "hem", "haem": "hem", "neighbors": "near", "neighbours": "near",
              "nearby": "near", "contacts": "near", "contact": "near", "within": "near",
              "around": "near", "shell": "near", "lining": "near", "sel": "", "selection": "",
              "residues": "", "res": "", "the": ""}

# Words that never name a chemical, singular (a trailing s/es is stripped):
# 'pocket 1' sent to select_within once asked "'pockets' is not a name 4HHB
# uses — which hetero group?" for "list the residues lining pocket 1".
_GENERIC_WORDS = {"chain", "residu", "residue", "ligand", "protein", "the", "and", "pocket",
                  "site", "lining", "contact", "neighbor", "neighbour", "near", "nearby",
                  "structure", "domain", "helix", "helic", "sheet", "strand", "loop", "atom",
                  "selection", "interaction", "bond", "water", "solvent", "ion", "region",
                  "surface", "interface", "cavity", "binding", "active", "all", "highlight",
                  "show", "find", "list", "select", "within", "around", "heteroatom",
                  "hetero", "group", "molecule", "compound", "drug", "inhibitor", "cofactor"}

# Same question, other tool: (tool, args from the failed call's args), or None
# when the failed call's arguments do not translate.
_EQUIVALENT = {
    "measure_mda_distance": lambda a: ("measure_distance",
                                       {"a": a.get("sel1", ""), "b": a.get("sel2", "")}),
    "measure_mda_angle": lambda a: ("measure_angle", {"a": a.get("sel1", ""),
                                                      "b": a.get("sel2", ""),
                                                      "c": a.get("sel3", "")}),
    "measure_mda_dihedral": lambda a: ("measure_dihedral", {
        "a": a.get("sel1", ""), "b": a.get("sel2", ""),
        "c": a.get("sel3", ""), "d": a.get("sel4", "")}),
    "nearby_residues": lambda a: ("find_contacts", {"target": a.get("selection", ""),
                                                    "radius": a.get("cutoff", 5.0)}),
    "detect_contacts": lambda a: (
        ("find_contacts", {"target": a.get("sel1", ""), "radius": a.get("cutoff", 4.0)})
        if str(a.get("sel2", "protein")).strip().lower() in ("protein", "all", "")
        and str(a.get("sel1", "")).strip().lower() not in ("protein", "all", "") else None),
}

# What picking a hetero group means, per tool — the option's `meaning`.
_ASK_ACTION = {"find_contacts": "list the residues in contact with",
               "find_interactions": "find the interactions of",
               "nearby_residues": "list the residues near",
               "detect_contacts": "list the residues in contact with",
               "select_within": "select the residues near",
               "highlight": "highlight", "zoom": "zoom to", "add_label": "label",
               "measure_distance": "measure the distance to"}


def _call_tool(name: str, args: dict) -> ToolResult:
    """One dispatch, exceptions turned into a failed result."""
    dispatch = TOOL_DISPATCH.get(name)
    if not dispatch:
        return _fail(f"Unknown tool: {name}")
    try:
        return as_tool_result(dispatch(args))
    except Exception as e:
        log.exception("Tool '%s' raised with args=%s", name, args)
        return _fail(f"Tool error: {e}")


def _name_tokens(text: str) -> set:
    """'_PREP1CRN' and '1CRN_PREP' → {'1CRN', 'PREP'}: PDB ids, then words."""
    up = str(text).upper()
    ids = set(re.findall(r"\d[A-Z0-9]{3}", up))
    for i in ids:
        up = up.replace(i, " ")
    return ids | set(re.findall(r"[A-Z]{2,}", up))


def _closest_structure(value: str):
    """The one loaded structure a misspelt name means, or None."""
    want = _name_tokens(value)
    if not want:
        return None
    # The loaded label has to say at least everything the guess does: '_PREP'
    # finds 1CRN_PREP, but '1M17_PREP' never falls back to the unprepared 1M17.
    hits = {s["sid"]: s for s in structures()
            if any(want <= _name_tokens(label) for label in (s["pdb_id"], s["sid"]))}
    return next(iter(hits.values()))["pdb_id"] if len(hits) == 1 else None


def _closest_selection(value: str):
    """The one named selection a made-up name means ('heme_contacts' → 'contacts_HEM_A')."""
    def canon(s):
        words = {_SEL_WORDS.get(w, w) for w in re.split(r"[\W_]+", s.lower()) if w}
        return {w for w in words if w and not re.fullmatch(r"[a-z0-9]", w)}
    want = canon(value)
    if not want or value in state.selections:
        return None
    hits = [k for k in state.selections if k != value
            and canon(k) and (want <= canon(k) or canon(k) <= want)]
    return hits[0] if len(hits) == 1 else None


def _het_names(entry) -> dict:
    """{code: 'hetnam and hetsyn words, lower case'} straight from the file."""
    names = {}
    try:
        for line in Path(entry["path"]).read_text(errors="replace").splitlines():
            if line.startswith(("HETNAM", "HETSYN")):
                code = line[11:14].strip().upper()
                if code:
                    names[code] = names.get(code, "") + " " + line[15:].strip().lower()
            elif line.startswith(("ATOM", "HETATM")):
                break
    except OSError:
        pass
    return names


def _ligand_by_name(word: str, entry):
    """The one hetero group code a chemical name means in this file, or None."""
    w = word.strip().lower()
    if len(w) < 3 or not re.fullmatch(r"[a-z][a-z0-9-]*", w):
        return None
    present = set(_atoms_of(entry)["resnames_present"])
    # A prefix counts, when only one group's name starts that way: the model
    # abbreviates ('gef' for gefitinib), and after a docking run it asked for
    # interactions of 'ERL' — the code it had just made for erlotinib — in a
    # file whose own erlotinib is AQ4.
    hits = {code for code, text in _het_names(entry).items()
            if code in present and any(t == w or t.startswith(w)
                                       for t in re.findall(r"[a-z0-9]+", text))}
    hits |= _LIGAND_WORDS.get(w, set()) & present
    return next(iter(hits)) if len(hits) == 1 else None


def _fix_residue_typo(value: str, entry):
    """'A/LY48' → 'A/LYS48' when residue 48 of chain A is the one LYS; else None."""
    atoms = _atoms_of(entry)
    out, changed = value, False
    for m in re.finditer(r"(?:\b([A-Za-z0-9])[/:])?\b([A-Za-z]{1,3})\s*(\d+)\b", value):
        chain, given, num = m.group(1), m.group(2).upper(), int(m.group(3))
        names = {atoms["resname"][i].upper() for i in range(len(atoms["resseq"]))
                 if atoms["resseq"][i] == num and atoms["kind"][i] != "water"
                 and (not chain or atoms["chain"][i].upper() == chain.upper())}
        if len(names) != 1:
            continue
        real = next(iter(names))
        if given != real and ((len(given) >= 2 and real.startswith(given))
                              or squ.AA3_TO_1.get(real) == given):
            out = out[:m.start(2)] + real + out[m.end(2):]
            changed = True
            break
    return out if changed else None


def _spec_facts(value: str, entry) -> str:
    """The chains present, or the residue range of the chain named — for step 4."""
    atoms = _atoms_of(entry)
    spec = mz.parse_spec(value, [s["pdb_id"] for s in structures()],
                         atoms["resnames_present"])
    chains = sorted({c for c, k in zip(atoms["chain"], atoms["kind"]) if k != "water"})
    if spec["chain"] and spec["chain"] not in {c.upper() for c in chains}:
        return f"{entry['pdb_id']} has no chain {spec['chain']}; its chains are {', '.join(chains)}."
    if spec["resseq"] is not None:
        nums = [atoms["resseq"][i] for i in range(len(atoms["resseq"]))
                if atoms["kind"][i] != "water"
                and (not spec["chain"] or atoms["chain"][i].upper() == spec["chain"])]
        if nums:
            where = f"Chain {spec['chain']} of {entry['pdb_id']}" if spec["chain"] else entry["pdb_id"]
            return f"{where} numbers its residues {min(nums)}–{max(nums)}."
    return ""


def _recover(name: str, args: dict, result: ToolResult, user_prompt: str):
    """
    Run the recovery ladder on one failed call (see above).

    Returns:
        None when there is nothing to do, else (tool, args, result, record):
        the call that now stands — the original tool with fixed arguments, an
        equivalent tool, a question for the user, or the original failure with
        facts added — and a record of what was tried, for the trace.
    """
    if result.ok or result.data.get("status") in ("blocked", "skipped"):
        return None
    text, entry = result.summary, active_structure()

    def retry(tool, new_args, step, detail):
        again = _call_tool(tool, new_args)
        rec = {"step": step, "detail": detail, "tool": tool, "from_tool": name,
               "from_args": dict(args), "args": dict(new_args), "ok": again.ok}
        _log(f"🩹 Recovery ({step}): {detail} → {'ok' if again.ok else 'failed'}",
             logging.INFO if again.ok else logging.WARNING)
        tried.append(rec)
        # The fixed name got past the first error and hit a real one (setup_amber
        # on 1M17_PREP: the ligand needs parameters). That error is what the
        # model must read — the stale "'_PREP' is not loaded" sent it guessing.
        if (not again.ok and step == "normalize"
                and not (_NOT_LOADED.search(again.summary) or _BAD_SPEC.search(again.summary))):
            note = (f"{name} failed ({text[:120]}); the name was corrected automatically — "
                    f"{detail} — and the call then failed for another reason, below.")
            return (tool, new_args, ToolResult(again.summary, False,
                                               {**again.data, "recovered": note},
                                               again.files, again.next_hints),
                    {**rec, "tried": tried[:-1]})
        if not again.ok:
            return None
        note = (f"{name} failed ({text[:120]}); recovered automatically — {detail}. "
                "Use the corrected name from now on.")
        return (tool, new_args, ToolResult(again.summary, True,
                                           {**again.data, "recovered": note},
                                           again.files, again.next_hints),
                {**rec, "tried": tried[:-1]})

    tried = []
    # ── 1. Normalize the argument that failed ───────────────────────────────
    fixes = []                                       # (arg key, new value, why)
    m = _NOT_LOADED.search(text)
    if m:
        bad = m.group(1)
        real = _closest_structure(bad)
        for k, v in args.items():
            if real and isinstance(v, str) and v.strip() == bad:
                fixes.append((k, real, f"'{bad}' is loaded as {real}"))
    m = _BAD_SPEC.search(text)
    bad_value = next((g for g in m.groups() if g), "") if m else ""
    if bad_value and entry:
        keys = [k for k, v in args.items() if isinstance(v, str)
                and (v.strip() == bad_value or bad_value in v)]
        for k in keys[:1]:
            v = str(args[k])
            sel = _closest_selection(v.strip())
            if sel:
                fixes.append((k, sel, f"no selection '{v}'; the one made is '{sel}'"))
                continue
            typo = _fix_residue_typo(v, entry)
            if typo:
                fixes.append((k, typo, f"'{v}' read as {typo}"))
                continue
            for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", v):
                code = _ligand_by_name(w, entry)
                if code:
                    new = re.sub(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])", code, v)
                    fixes.append((k, new, f"'{w}' is {code} in {entry['pdb_id']}"))
                    break
    fixes = [f for f in fixes if f[1] != args.get(f[0])]
    for k, new, why in fixes[:1]:
        out = retry(name, {**args, k: new}, "normalize", why)
        if out:
            return out
    # ── 2. Equivalent tool, when the backend failed rather than the input ───
    if (_BACKEND_FAILED.search(text) or result.data.get("unavailable") == "mdanalysis") \
            and name in _EQUIVALENT:
        alt = _EQUIVALENT[name](args)
        if alt:
            out = retry(alt[0], alt[1], "equivalent",
                        f"{name} failed in its backend; ran {alt[0]} instead")
            if out:
                return out
    # ── 3. Ask, when the user's own word names nothing in the file ──────────
    if bad_value and entry and name in _ASK_ACTION:
        comps = (structure_summary() or {}).get("components") or []
        # The user's whole word: for "highlight gefitinib" the model sent 'gef'.
        said = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", user_prompt)
        word = next((u for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", bad_value)
                     for u in said if u.lower().startswith(w.lower())
                     and w.upper() not in squ.AA3_TO_1 and not re.search(r"\d", w)
                     and not _ligand_by_name(u, entry)
                     and u.upper() not in _atoms_of(entry)["resnames_present"]
                     and re.sub(r"e?s$", "", u.lower()) not in _GENERIC_WORDS
                     and re.sub(r"e?s$", "", w.lower()) not in _GENERIC_WORDS), "")
        if word and comps:
            options = _ligand_options(comps, _ASK_ACTION[name])
            if len(options) == 1:
                options.append({"label": f"Something else — '{word}' is not in this file",
                                "meaning": f"'{word}' is not in {entry['pdb_id']} — say so "
                                           "and do nothing else"})
            asked = ask_clarification(
                f"'{word}' is not a name {entry['pdb_id']} uses. Which of its hetero "
                "groups do you mean?", options)
            rec = {"step": "ask", "detail": f"'{word}' names nothing in {entry['pdb_id']}",
                   "tool": name, "from_tool": name, "from_args": dict(args),
                   "ok": asked.ok}
            _log(f"🩹 Recovery (ask): '{word}' is not in {entry['pdb_id']} — asking")
            if asked.ok:
                return name, args, asked, {**rec, "tried": tried}
    # ── 4. Report, with the facts that make a guess needless ────────────────
    facts = _spec_facts(bad_value, entry) if bad_value and entry else ""
    if facts and facts not in text and "It has:" not in text:
        rec = {"step": "report", "detail": facts, "tool": name, "from_tool": name,
               "from_args": dict(args), "ok": False, "tried": tried}
        return name, args, ToolResult(f"{text} {facts}", False,
                                      {**result.data, "facts": facts},
                                      result.files, result.next_hints), rec
    if tried:
        return name, args, result, {"step": "report", "detail": "nothing recovered",
                                    "tool": name, "from_tool": name,
                                    "from_args": dict(args), "ok": False, "tried": tried}
    return None


__all__ = [n for n in list(globals()) if not n.startswith("__")]
