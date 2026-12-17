# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Structure preparation tools (inspect/prepare).

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.lookup import *  # noqa: F401,F403


# ── Structure preparation ────────────────────────────────────────────────────
# The step between downloading a structure and doing anything quantitative
# with it. A deposited file is a record of an experiment, not a model of a
# molecule: twenty NMR states, side chains modelled in two places at once, and
# the cryoprotectant still in the box.

@rt.cache_data(show_spinner=False)
def _cached_inspection(path: str, mtime: float, schema: int):
    """Findings for a file, cached on its contents and the module's schema."""
    return prp.inspect(path)


def inspection_for(target: str = ""):
    """The inspect() findings for a loaded structure, or None."""
    entry = find_structure(target) if target else active_structure()
    if not entry or not Path(entry["path"]).exists():
        return None, None
    return entry, _cached_inspection(entry["path"],
                                     Path(entry["path"]).stat().st_mtime,
                                     prp.SCHEMA_VERSION)


def tool_inspect_preparation(target: str = "") -> ToolResult:
    """
    Say what is wrong with a structure before anyone simulates it.

    Reports the things that make a deposited file unusable as a model —
    multiple NMR states, alternate conformations, crystallisation additives,
    missing residues, ligands with no parameters — without changing anything.

    Args:
        target: PDB id to check. Empty for the active structure.

    Returns:
        A plain-text checklist.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    entry, finding = inspection_for(target)
    if target and not find_structure(target):
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + ", ".join(s["pdb_id"] for s in structures()) + ".")
    if not finding:
        return _fail(f"Could not read '{target or 'the active structure'}'.")
    lines = [f"{entry['pdb_id']}: {finding['atoms']} atoms, {finding['residues']} "
             f"residues, {finding['models']} model(s), {finding['waters']} waters, "
             f"{finding['hydrogens']} hydrogens."]
    if not finding["issues"]:
        lines.append("Nothing needs fixing before simulation.")
    for issue in finding["issues"]:
        lines.append(f"[{issue['level']}] {issue['title']} — {issue['detail']}")
    return _ok("\n".join(lines),
               {"pdb_id": entry["pdb_id"],
                **{k: finding[k] for k in ("atoms", "residues", "models", "waters", "hydrogens")},
                "issues": [i["title"] for i in finding["issues"]]},
               hints=["prepare_structure to fix them"] if finding["issues"] else None)


def prepare_structure(target: str = "", profile: str = "amber", model=None,
                      chains=None, add_h: bool = False, **overrides):
    """
    Clean a loaded structure and register the result.

    Returns:
        (record, error). The record holds the prepared file's path, the report
        of what changed, and the findings for the cleaned structure.
    """
    entry, finding = inspection_for(target)
    if not entry:
        return None, "No structure is loaded to prepare."
    if not finding:
        return None, f"Could not read {entry['pdb_id']}."

    settings = dict(prp.PROFILES.get(profile, prp.PROFILES["amber"]))
    settings.pop("label", None)
    settings.pop("note", None)
    settings.update({k: v for k, v in overrides.items() if v is not None})
    if model is None:
        model = finding.get("representative_model") or finding["model_ids"][0]

    dest = PREPARED_DIR / f"{entry['pdb_id']}_{profile}.pdb"
    path, report = prp.prepare(entry["path"], dest, model=model, chains=chains,
                               finding=finding,
                               provenance=f"{profile} profile, from {entry['pdb_id']}",
                               **settings)
    if path is None:
        return None, report.get("error", "Preparation failed.")

    if add_h:
        with_h = dest.with_name(dest.stem + "_H.pdb")
        hpath, added, err = prp.add_hydrogens(path, with_h)
        if err:
            report["notes"].append(f"Hydrogens were not added: {err}")
        else:
            path, report["hydrogens_added"] = hpath, added
            # The report's atom count was taken before protonation; left alone
            # it would describe a file that no longer exists.
            report["atoms_after"] = sum(
                1 for line in prp.read_lines(path) if prp._is_coord(line))

    record = {
        "path": path, "report": report, "profile": profile,
        "finding": prp.inspect(path), "source": entry["pdb_id"],
    }
    state.prepared[entry["pdb_id"]] = record
    return record, None


def tool_prepare_structure(target: str = "", profile: str = "amber",
                           model: int = 0, add_hydrogens: bool = False,
                           keep_waters=None, keep_ligands=None,
                           keep_ions=None, keep_additives=None, chains: str = "",
                           altloc: str = "", mse_to_met=None, cys_to_cyx=None,
                           renumber=None) -> ToolResult:
    """
    Clean a structure up and load the cleaned copy.

    Keeps one model of an NMR ensemble, resolves alternate conformations,
    drops crystallisation additives, and renames disulfide cysteines for
    Amber. What exactly it does depends on the profile.

    Args:
        target       : PDB id to prepare. Empty for the active structure.
        profile      : "amber", "rosetta", "md_explicit" or "clean".
        model        : Which NMR state to keep. 0 means the representative one.
        add_hydrogens: Also run `reduce` to protonate it.
        keep_waters  : Override the profile's choice about waters.
        keep_ligands : Override the profile's choice about ligands.
        keep_ions    : Override the profile's choice about ions.
        keep_additives: Keep crystallisation additives (glycerol, PEG, sulfate).
        chains       : Comma-separated chain ids to keep; empty keeps them all.
        altloc       : "occupancy" (default), "first", "keep", or a letter.
        mse_to_met   : Convert selenomethionine to methionine.
        cys_to_cyx   : Rename disulfide cysteines to CYX (Amber naming).
        renumber     : Renumber residues sequentially per chain from 1.

    Returns:
        A description of what changed, or an error message.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    overrides = {}
    for name, value in (("keep_waters", keep_waters), ("keep_ligands", keep_ligands),
                        ("keep_ions", keep_ions), ("keep_additives", keep_additives),
                        ("mse_to_met", mse_to_met), ("cys_to_cyx", cys_to_cyx),
                        ("renumber", renumber)):
        if value is not None:
            overrides[name] = bool(value)
    # "occupancy" / "first" / "keep" / a chain-wide letter: anything else is
    # the model inventing a policy prepare() would not recognise.
    if altloc:
        want = str(altloc).strip()
        if want.lower() in ("occupancy", "first", "keep"):
            overrides["altloc"] = want.lower()
        elif len(want) == 1 and want.isalpha():
            overrides["altloc"] = want.upper()
        else:
            return _fail(f"'{altloc}' is not an alternate-conformation policy. Use "
                         f"'occupancy' (best-occupied, the default), 'first', 'keep', "
                         f"or a single altloc letter such as 'A'.")
    want_chains = [c.strip().upper() for c in re.split(r"[,\s/]+", chains or "") if c.strip()]
    if want_chains:
        entry, finding = inspection_for(target)
        have = sorted({c["chain"] for c in ((finding or {}).get("chains") or [])})
        missing = [c for c in want_chains if c not in have]
        if have and missing:
            return _fail(f"{(entry or {}).get('pdb_id', 'This structure')} has no chain "
                         f"{', '.join(missing)}. Chains present: {', '.join(have)}.")
    record, err = prepare_structure(target, profile, model=int(model) or None,
                                    chains=want_chains or None,
                                    add_h=bool(add_hydrogens), **overrides)
    if err:
        return _fail(err)

    label = f"{record['source']}_prep"
    reg = register_structure(label, record["path"], source="local")
    source_entry = find_structure(record["source"])
    if source_entry and source_entry["sid"] != reg["sid"]:
        source_entry["visible"] = False
    state.prepare_msg = None

    outstanding = [c["text"] for c in prp.readiness(record["finding"],
                                                    "rosetta" if profile == "rosetta"
                                                    else "amber") if not c["ok"]]
    kept = (f" Kept only chain {', '.join(want_chains)}." if want_chains else "")
    out = [f"Prepared {record['source']} with the {profile} profile and loaded it "
           f"as {label}: {prp.report_text(record['report'], oneline=True)}{kept}"]
    if outstanding:
        out.append("Still outstanding: " + "; ".join(outstanding))
    rep_ = record["report"]
    return _ok(" ".join(out),
               {"source": record["source"], "loaded": label, "profile": profile,
                "chains_kept": want_chains or None,
                "altloc": overrides.get("altloc"),
                "atoms_after": rep_.get("atoms_after"),
                "hydrogens_added": rep_.get("hydrogens_added"),
                "disulfide_cysteines": rep_.get("cys_renamed"),
                "outstanding": outstanding},
               files=[record["path"]])


__all__ = [n for n in list(globals()) if not n.startswith("__")]
