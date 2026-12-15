# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — fpocket binding-site detection and pocket/ligand targets.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.describe import *  # noqa: F401,F403


@rt.cache_data(show_spinner=False)
def _cached_pockets(path: str, mtime: float, schema: int):
    """Run and cache fpocket on a structure; mtime and schema bust the cache."""
    return pkt.find_pockets(path)


def _pocket_residues(p: dict) -> str:
    """'A: F98 H103 · B: Y35' — a pocket's lining residues, grouped by chain."""
    by_chain = {}
    for chain, resseq, icode, resname in p["residues"]:
        one = squ.AA3_TO_1.get(resname, resname)
        by_chain.setdefault(chain, []).append(f"{one}{resseq}{icode}")
    return " · ".join(f"{c}: {' '.join(r)}" for c, r in by_chain.items())


def _pocket_chains(p: dict) -> str:
    """'chain B' / 'chains A, D' — who lines a pocket, most residues first."""
    counts = {}
    for r in p["residues"]:
        counts[r[0]] = counts.get(r[0], 0) + 1
    chains = sorted(counts, key=lambda c: -counts[c])
    return ("chain " if len(chains) == 1 else "chains ") + ", ".join(chains)


def _pocket_line(p: dict) -> str:
    """One pocket's headline: rank, scores, size."""
    drug = p.get("drug_score", 0.0)
    verdict = "predicted druggable" if drug >= pkt.DRUGGABLE else "not predicted druggable"
    return (f"Pocket {p['rank']} — fpocket score {p.get('score', 0):.2f}, druggability "
            f"{drug:.2f} ({verdict}), volume ~{p.get('volume', 0):.0f} Å³, "
            f"{len(p['residues'])} lining residues on {_pocket_chains(p)}")


def _pocket_occupancy(p: dict) -> str:
    """What the deposited file has in this pocket, or that it is empty."""
    if not p["occupants"]:
        return "empty in this file (nothing is bound here in the deposited structure)"
    return "occupied in this file by " + "; ".join(
        f"{o['label']} ({srep.CATEGORY_LABELS.get(o['kind'], o['kind']).lower()}, "
        f"{o['n_in']} of {o['n_atoms']} atoms inside)" for o in p["occupants"])


def tool_find_pockets(chain: str = "", max_pockets: int = 5) -> ToolResult:
    """
    Find candidate ligand-binding pockets from the structure's own geometry.

    Runs fpocket on a protein-only copy of the loaded structure (ligands,
    ions and water removed), so occupied and empty sites are found on the
    same footing, then says for each pocket what, if anything, the
    deposited file has bound there. Works with no ligand in the file at
    all — which is the point: "where could something bind" is a question
    about the fold, not about what happened to be co-crystallised.

    Shows the top pockets by fpocket's own score plus any further pocket
    fpocket predicts druggable (druggability >= 0.5), since the two
    rankings disagree: in 4HHB the heme pockets rank 5th and below by
    pocket score but are the most druggable sites in the file.

    Args:
        chain      : Only pockets lined by this chain, e.g. "A". Empty for all.
        max_pockets: How many top-ranked pockets to show (1-15).

    Returns:
        A plain-text report, or why pocket detection could not run.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    if not pkt.fpocket_available():
        return _fail(pkt.UNAVAILABLE, {"unavailable": "fpocket"})
    wanted = ""
    if (chain or "").strip():
        wanted = chain.strip().upper().replace("CHAIN", "").strip()
        present = _atoms_of(entry)["chains_present"]
        if wanted not in present:
            return _fail(f"Chain {wanted} is not in {entry['pdb_id']}. "
                         f"Chains present: {', '.join(present)}", {"chains": list(present)})
    try:
        max_pockets = max(1, min(int(max_pockets), 15))
    except (TypeError, ValueError):
        max_pockets = 5

    ok, msg, result = _cached_pockets(entry["path"], Path(entry["path"]).stat().st_mtime,
                                      pkt.SCHEMA_VERSION)
    if not ok:
        return _fail(msg)
    pockets = [p for p in result["pockets"]
               if not wanted or any(r[0] == wanted for r in p["residues"])]
    scope = f", chain {wanted}" if wanted else ""
    state.pockets = {"path": entry["path"], "pdb_id": entry["pdb_id"],
                                "by_rank": {p["rank"]: p for p in pockets}}

    stripped = (f"{len(result['hetero'])} hetero group(s) removed before the search "
                "(ligands, ions; water too)" if result["hetero"]
                else "no ligand is bound in this file; water removed")
    lines = [f"Candidate binding pockets in {entry['pdb_id']}{scope} — fpocket, from this "
             f"structure's own geometry ({stripped}, so occupied and empty sites are found "
             "alike)."]
    # run_agent hands a pocket-only request this report verbatim, and attaches
    # data["summary"] to a mixed one (P12).
    data = {"pdb_id": entry["pdb_id"], "chain": wanted or None, "count": len(pockets),
            "relaxed": bool(result["relaxed"]), "summary": "", "pockets": []}
    if not pockets:
        lines.append("fpocket found no pocket"
                     + (f" lined by chain {wanted}" if wanted else "")
                     + ", even with a relaxed minimum size — there is no cavity here that "
                     "could hold a ligand.")
        data["summary"] = lines[-1]
        return _ok("\n".join(lines), data)

    if result["relaxed"]:
        best = max(p.get("drug_score", 0) for p in pockets)
        lines.append(
            f"No pocket met fpocket's default minimum size ({pkt.DEFAULT_MIN_SPHERES} alpha "
            "spheres). A relaxed "
            f"pass (≥{pkt.RELAXED_MIN_SPHERES} spheres) found {len(pockets)} small, shallow "
            f"surface grooves; the best druggability is {best:.2f}, so none is a "
            "conventional ligand-binding pocket. The protein may simply be too small to "
            "enclose one.")

    shown = pockets[:max_pockets]
    extra = [p for p in pockets[max_pockets:] if p.get("drug_score", 0) >= pkt.DRUGGABLE]
    # Most druggable first: qwen2.5:7b read "pocket 12 (0.87)" as the best
    # when 0.88 came later in rank order.
    druggable = sorted((p for p in pockets if p.get("drug_score", 0) >= pkt.DRUGGABLE),
                       key=lambda p: -p["drug_score"])
    empty_drug = [p for p in druggable if not p["occupants"]]
    lines.append(f"{len(pockets)} pocket(s) detected; top {len(shown)} by fpocket score shown"
                 + (f", plus {len(extra)} lower-ranked pocket(s) predicted druggable" if extra
                    else "") + ".")
    if druggable:
        lines.append(
            f"SUMMARY: {len(druggable)} of {len(pockets)} pocket(s) predicted druggable, most "
            "druggable first: " + "; ".join(
                f"pocket {p['rank']} ({p['drug_score']:.2f}, {_pocket_chains(p)}, "
                + (f"holds {p['occupants'][0]['label']}" if p["occupants"] else "empty") + ")"
                for p in druggable) + ". "
            + (f"Empty and predicted druggable: "
               + ", ".join(f"pocket {p['rank']}" for p in empty_drug) + "."
               if empty_drug else
               "None of them is empty — every predicted-druggable pocket already holds a "
               "bound group in this file.")
            + f" The other {len(pockets) - len(druggable)} pocket(s) are below the "
            f"druggability threshold ({pkt.DRUGGABLE}).")
    else:
        lines.append(f"SUMMARY: none of the {len(pockets)} pocket(s) reaches fpocket's "
                     f"druggability threshold ({pkt.DRUGGABLE}).")
    data["summary"] = lines[-1][len("SUMMARY: "):]
    data["druggable"] = [p["rank"] for p in druggable]
    data["empty_druggable"] = [p["rank"] for p in empty_drug]
    data["pockets"] = [{"rank": p["rank"], "score": round(p.get("score", 0), 2),
                        "druggability": round(p.get("drug_score", 0), 2),
                        "volume": round(p.get("volume", 0)),
                        "chains": sorted({r[0] for r in p["residues"]}),
                        "occupants": [o["label"] for o in p["occupants"]]}
                       for p in shown + extra]
    for p in shown + extra:
        lines.append("")
        lines.append(_pocket_line(p))
        lines.append(f"   lining: {_pocket_residues(p)}")
        lines.append(f"   {_pocket_occupancy(p)}")
    lines.append("")
    lines.append(
        "How to read this: pocket score is fpocket's ranking of how pocket-like a cavity "
        "is; druggability (Schmidtke & Barril 2010, 0-1, ≥0.5 predicted druggable) "
        "estimates whether a drug-like molecule could bind there tightly. Both are "
        "computational predictions from one static conformation, not binding "
        "measurements — a cryptic pocket that only opens when the protein moves or a "
        "ligand binds is not visible here.")
    lines.append("To show one in the viewer, say \"highlight pocket N\".")
    top = (druggable or shown)[0]["rank"]
    return _ok("\n".join(lines), data,
               hints=[f"highlight pocket {top}", f"find_contacts pocket {top}"])


_GENERIC_SITE = re.compile(r"\b(ligands?|pockets?|binding[ _-]?sites?|active[ _-]?sites?|"
                           r"cavit\w*|drugs?|inhibitors?)\b", re.I)


def _pocket_hint(target: str) -> str:
    """
    Appended when find_contacts/find_interactions could not resolve a
    generic 'ligand' / 'pocket' target: the model reached for a contact
    search to answer a pocket question (the pre-P12 answer to "find the
    hidden binding pocket", which then asked the user for residue ranges).
    """
    if not _GENERIC_SITE.search(target or ""):
        return ""
    entry = active_structure()
    het = sorted(r for r in (_atoms_of(entry)["resnames_present"] if entry else [])
                 if r not in srep.STANDARD_AA and r not in squ.AA3_TO_1
                 and r not in ("HOH", "WAT", "DOD"))
    named = (f" For contacts, name one of this file's hetero groups: {', '.join(het)}."
             if het else "")
    return (named + " To find candidate binding pockets from the structure's geometry "
            "— with or without a bound ligand — call find_pockets.")


_GENERIC_LIGAND = re.compile(r"(?:the\s+|a\s+|any\s+|bound\s+|all\s+)*(?:bound\s+)?"
                             r"(?:ligands?|small[ _-]?molecules?|inhibitors?|drugs?|"
                             r"compounds?|het(?:ero)?(?:[ _-]?groups?|atoms?)?)", re.I)


def _generic_ligand(target: str, action: str):
    """
    Resolve a target that says only "the ligand" to this file's real hetero
    groups, before _pick() fails on it.

    4HHB "what does the ligand bind to" used to fail find_contacts('ligand')
    and the model then asked "which ligand?" without naming HEM or PO4.
    One non-water component -> its code. Several -> ask_user with each one
    as an option (ions and additives last). None -> (None, message).

    Args:
        target: The tool's target argument.
        action: What the chosen option should do, e.g. "list the residues
                within 4 Å of" — becomes each option's meaning.

    Returns:
        (target, None) with the code to use (unchanged when target is not a
        generic ligand word), or (None, tool-result text).
    """
    if not _GENERIC_LIGAND.fullmatch((target or "").strip()):
        return target, None
    summary = structure_summary()
    comps = (summary or {}).get("components") or []
    if not comps:
        return None, ("This structure has no bound ligand, cofactor or ion (waters "
                      "aside). To find candidate binding pockets from the geometry, "
                      "call find_pockets.")
    if len(comps) == 1:
        return comps[0]["code"], None
    return None, ask_clarification(
        "This structure has more than one hetero group — which one do you mean?",
        _ligand_options(comps, action))


def _ligand_options(comps: list, action: str) -> list:
    """ask_user options for a file's hetero groups, ligands first, at most 5."""
    rank = {"ligand": 0, "cofactor": 1, "ion": 2, "additive": 3}
    options = []
    for c in sorted(comps, key=lambda c: rank.get(c.get("category"), 4))[:5]:
        name = srep.pretty_chemical(c.get("name") or "") or c["code"]
        where = ", ".join(c.get("chains") or [])
        label = (f"{c['code']} ({name}, {c.get('count', 1)}× "
                 f"{'chain' if len(c.get('chains') or []) == 1 else 'chains'} {where})")
        options.append({"label": label, "meaning": f"{action} {c['code']}"})
    return options


def _pocket_target(spec: str):
    """
    Residue keys of 'pocket N' from the last find_pockets run on the active
    structure: (keys, label) or (None, error). (None, None) when spec does
    not name a pocket at all.
    """
    m = re.fullmatch(r"(?:fpocket\s+)?pocket\s*#?\s*(\d+)", spec.strip(), re.I)
    if not m:
        return None, None
    entry, found = active_structure(), state.get("pockets")
    if not found or not entry or found["path"] != entry["path"]:
        return None, "No pockets have been found for this structure yet — run find_pockets first."
    p = found["by_rank"].get(int(m.group(1)))
    if not p:
        return None, (f"There is no pocket {m.group(1)} in {found['pdb_id']}. Pockets: "
                      + ", ".join(str(r) for r in list(found["by_rank"])[:20]))
    keys = [(c.strip(), r, i) for c, r, i, _ in p["residues"]]
    return keys, (f"pocket {p['rank']} (druggability {p.get('drug_score', 0):.2f}; "
                  f"{len(keys)} lining residues — {_pocket_residues(p)})")


__all__ = [n for n in list(globals()) if not n.startswith("__")]
