# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Protein lookup (UniProt -> PDB), clarification questions, load_protein.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.results import *  # noqa: F401,F403


# ── Protein lookup: name → UniProt → every PDB structure of that protein ─────
# The PDB's own text search answers "which titles contain these words", which
# is a different question from "which structures are of this protein" and
# quietly mixes in other species and homologues. UniProt knows the protein,
# and cross-references every deposition of it with the residues it covers.

@rt.cache_data(show_spinner=False, ttl=3600)
def _cached_protein_search(name: str, organism: str, reviewed_only: bool, schema: int):
    """Cached UniProt name search. `schema` busts the cache when pacc changes."""
    return pacc.search_proteins(name, organism, reviewed_only)


@rt.cache_data(show_spinner=False, ttl=3600)
def _cached_protein_profile(accession: str, schema: int):
    """Cached full profile for one accession — a dozen HTTP requests at worst."""
    return pacc.profile(accession)


# ── Clarification ────────────────────────────────────────────────────────────
# When a request has more than one reasonable reading, the agent asks instead
# of guessing. A question is stored here with its choices and the request that
# raised it; run_agent returns it to the user at once, the chat shows each
# choice as a button, and the reply ("2", "the second one", the choice's own
# text) re-runs the original request with that meaning spelled out.
#
#   question  one sentence
#   options   [{"label": shown to the user, "meaning": what the choice means,
#              written as an instruction the agent can act on}]
#   request   the user message that raised the question

def ask_clarification(question: str, options: list, request: str = "") -> ToolResult:
    """
    Record a question for the user; returns the tool result for it. Asking is
    not a failure (ok=True); data["needs_user_choice"] marks it.
    """
    opts = []
    for o in options:
        if isinstance(o, dict):
            label = str(o.get("label") or o.get("meaning") or "").strip()
            meaning = str(o.get("meaning") or label).strip()
        else:
            label = meaning = str(o).strip()
        if label:
            opts.append({"label": label, "meaning": meaning})
    if len(opts) == 1:
        return _fail("ask_user needs at least two distinct options, or none for an open question.")
    state.clarify = {
        "question": question.strip(),
        "options": opts[:5],
        "request": request or state.get("current_request", ""),
    }
    return _ok("NEEDS USER CHOICE — asked the user: " + clarification_text(),
               {"needs_user_choice": True,
                "options": [o["label"] for o in opts[:5]]})


def clarification_text() -> str:
    """The pending question, as the chat reply shows it."""
    c = state.get("clarify")
    if not c:
        return ""
    lines = [c["question"]]
    lines += [f"{i}. {o['label']}" for i, o in enumerate(c["options"], 1)]
    return "\n".join(lines)


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
             "former": 1, "latter": 2, "last": -1}


def resolve_clarification(pending: dict, reply: str):
    """
    Which option a reply to a pending question picks, or None.

    Accepts "2", "option 2", "#2", "the second one", "the latter", the
    option's own text, or a reply containing exactly one option's text.
    """
    opts = pending["options"]
    if not opts:                      # an open question: the reply is the answer
        return None
    r = reply.strip().lower().rstrip(".!")
    m = re.fullmatch(r"(?:option\s*|choice\s*|#|no\.?\s*)?(\d)\)?", r)
    if m and 1 <= int(m.group(1)) <= len(opts):
        return opts[int(m.group(1)) - 1]
    m = re.fullmatch(r"(?:the\s+)?(?:option\s+)?(\w+)(?:\s+(?:one|option|choice))?", r)
    if m and m.group(1) in _ORDINALS:
        i = _ORDINALS[m.group(1)]
        if i == -1 or 1 <= i <= len(opts):
            return opts[i - 1] if i != -1 else opts[-1]
    for o in opts:
        if r == o["label"].lower():
            return o
    hits = [o for o in opts if o["label"].lower() in r]
    return hits[0] if len(hits) == 1 else None


def _hit_exactness(h: dict, q: str) -> int:
    """0 gene/accession, 1 name/alt name, 2 gene synonym, 3 no exact match."""
    q = q.strip().lower()
    if h["gene"].lower() == q or h["accession"].lower() == q:
        return 0
    if h["protein_name"].lower() == q or q in {a.lower() for a in h["alt_names"]}:
        return 1
    if q in {g.lower() for g in h["gene_synonyms"]}:
        return 2
    return 3


def open_structure_accession() -> str:
    """
    The UniProt accession of the open structure, from its DBREF records.

    Only when the scene agrees on one: with several structures loaded, or
    several accessions in the file, a lookup by name is the honest step
    (resolve_protein asks). Used when a lookup tool is called with no name
    and nothing has been looked up yet — "what is this protein?" right after
    a load, where the file itself says which entry is meant.
    """
    entries = list(structures())
    if len(entries) != 1:
        return ""
    accs = {a.split("-")[0] for r in chain_molecules(entries[0]) for a in r["uniprot"] if a}
    return accs.pop() if len(accs) == 1 else ""


def resolve_protein(name: str, organism: str = "human"):
    """
    Look a protein name up and remember the result for the Proteins panel.

    Returns:
        (profile, error). The profile and the full hit list are also written to
        session state so the panel shows whatever the agent just found. When
        the name matches no entry exactly, the error is a NEEDS USER CHOICE
        question instead of a silent pick of the first hit.
    """
    hits, err = _cached_protein_search(name, organism, True, pacc.SCHEMA_VERSION)
    if err:
        return None, err
    if not hits:
        return None, f"No UniProt entry matches '{name}'" + (f" in {organism}." if organism else ".")
    # UniProt's first hit is only trustworthy when the name matches it exactly
    # (gene, accession, name or synonym). Otherwise it is a text-relevance
    # guess: "spike" → moesin, "actin" → gelsolin, "ras" → RIN2, "ubiquitin" →
    # USP46. Ask rather than load the wrong protein.
    focus = state.get("focus") or {}
    already = name.strip().lower() in {str(focus.get(k, "")).lower()
                                       for k in ("accession", "gene", "query")} - {""}
    if not already and _hit_exactness(hits[0], name) == 3:
        opts = [{"label": f"{h['gene'] or h['accession']} — {h['protein_name']} "
                          f"({h['organism'] or 'unknown organism'}, {h['accession']})",
                 "meaning": f"by '{name}' I mean UniProt {h['accession']} "
                            f"({h['protein_name']}); use the accession {h['accession']} "
                            f"as the protein name"}
                for h in hits[:4]]
        opts.append({"label": f"None of these — search '{name}' in every organism",
                     "meaning": f"search '{name}' with organism='' (any species), then "
                                f"ask me which entry if it is still not an exact match"})
        return None, ask_clarification(
            f"'{name}' does not exactly match a UniProt protein"
            + (f" in {organism}" if organism else "") + ". Which one do you mean?", opts)
    prof, err = _cached_protein_profile(hits[0]["accession"], pacc.SCHEMA_VERSION)
    # A retired accession split into several entries (1UBQ's DBREF P62988 →
    # UBB, UBC, RPS27A, UBA52 fusions) is a choice for the user, not a failure.
    split = re.search(r"accession (\S+) is no longer active \(\w+ into ([A-Z0-9, ]+)\)", err or "")
    if split:
        old, new = split.group(1), [a.strip() for a in split.group(2).split(",")]
        opts = [{"label": a, "meaning": f"use UniProt {a} in place of the retired {old}; "
                                        f"use the accession {a} as the protein name"}
                for a in new[:5]]
        return None, ask_clarification(
            f"UniProt retired {old} and split it into {', '.join(new)}. Which entry should I use?",
            opts)
    if err:
        return None, err
    state.protein_query = name
    state.protein_hits = hits
    state.protein_profile = prof
    set_focus(prof)
    return prof, None


def tool_find_protein(name: str, organism: str = "human") -> ToolResult:
    """
    Identify a protein by name and summarise the structures available for it.

    Answers "what structures exist for X" without loading anything: what the
    protein is, how many depositions there are and by which technique, which
    parts of the sequence they cover, and which single file is the best
    starting point.

    Args:
        name    : Protein name, gene symbol or UniProt accession.
        organism: Species name or taxon id. "human" by default; "" for any.

    Returns:
        A plain-text summary, or an error message.
    """
    prof, err = resolve_protein(name, organism)
    if err:
        return _fail(err)
    lines = [pacc.as_brief(prof)]
    if prof["regions"]:
        lines.append("Regions of the sequence with structures:")
        for r in prof["regions"][:6]:
            lines.append(f"  residues {r['start']}-{r['end']} ({r['label']}): "
                         f"{r['count']} structures, best {r['best']}")
    if prof["totals"]["cif_only"]:
        lines.append(f"{prof['totals']['cif_only']} of them are too large for the PDB "
                     f"file format and cannot be loaded here.")
    others = state.protein_hits[1:5]
    if others:
        lines.append("Other UniProt matches: " + ", ".join(
            f"{h['accession']} ({h['gene'] or h['protein_name']})" for h in others))
    return _ok("\n".join(x for x in lines if x),
               {"accession": prof["accession"], "gene": prof.get("gene"),
                "structures": prof["totals"].get("structures"),
                "regions": [[r["start"], r["end"], r["count"], r["best"]]
                            for r in prof["regions"][:6]],
                "other_matches": [h["accession"] for h in others]},
               hints=["load_protein to load the best structure",
                      "protein_structures to list them"])


def tool_protein_structures(name: str = "", method: str = "",
                            max_resolution: float = 0.0,
                            ligands_only: bool = False, limit: int = 10) -> ToolResult:
    """
    List the PDB structures of a protein as a table, best first.

    Args:
        name          : Protein name or accession. Empty reuses the last lookup.
        method        : "X-ray", "NMR" or "Cryo-EM" to restrict the technique.
        max_resolution: Keep structures at or better than this, in Å. 0 = any.
        ligands_only  : Only structures with a bound ligand or cofactor.
        limit         : How many rows to return.

    Returns:
        A plain-text table, or an error message.
    """
    prof = state.protein_profile
    if name or prof is None:
        prof, err = resolve_protein(name or state.protein_query or open_structure_accession())
        if err:
            return _fail(err)
    rows = pacc.filter_structures(
        prof["structures"], method=method,
        max_resolution=max_resolution if max_resolution and max_resolution > 0 else None,
        ligands_only=ligands_only, loadable_only=True)
    if not rows:
        return _ok(f"No structure of {prof['protein_name']} matches those criteria "
                   f"({prof['totals']['structures']} exist in total).",
                   {"accession": prof["accession"], "matching": 0,
                    "total": prof["totals"]["structures"]})
    who = prof.get("gene") or "this protein"

    def row_line(r):
        res = f"{r['resolution']:.2f} A" if r["resolution"] is not None else "no resolution"
        lig = ", ".join(l["code"] for l in pacc.notable_ligands(r)[:3]) or "none"
        partners = ", ".join((r.get("partners") or [])[:3])
        return (f"  {r['pdb_id']}: {r['method']}, {res}, construct maps to residues "
                f"{r['start']}-{r['end']} ({r['coverage_pct']:.0f}% of the protein), "
                f"{who} is chain {'/'.join(r['chains']) or '?'} in this entry, ligands: {lig}"
                + (f", bound to: {partners}" if partners else ", no other protein")
                + (f" — {r['title'][:60]}" if r["title"] else ""))

    out = [f"{prof['protein_name']} ({prof['accession']}, {prof.get('length') or '?'} aa) — "
           f"{len(rows)} matching structures. Chain letters are labels inside each "
           f"entry file, not parts of the protein: {who} can be chain A in one entry "
           f"and chain B in another. Group answers by region/entry, never by chain letter."]
    # Unfiltered, the question is usually "what is there for this protein" —
    # which parts of it have structures. A flat top-10 by coverage showed only
    # the extracellular-domain complexes for HER2 and hid its kinase domain.
    filtered = bool(method or (max_resolution and max_resolution > 0) or ligands_only)
    regions = prof.get("regions") or []
    shown = set()
    if regions and not filtered:
        keep = {r["pdb_id"] for r in rows}
        for g in regions[:6]:
            ids = [i for i in g["pdb_ids"] if i in keep]
            if not ids:
                continue
            members = pacc.rank_structures([r for r in rows if r["pdb_id"] in ids])[:3]
            out.append(f"Region {g['start']}-{g['end']} ({g['label']}): "
                       f"{len(ids)} structures, best:")
            out.extend(row_line(r) for r in members)
            shown |= {r["pdb_id"] for r in members}
    else:
        for r in pacc.rank_structures(rows)[:max(1, int(limit or 10))]:
            out.append(row_line(r))
            shown.add(r["pdb_id"])
    rest = len(rows) - len(shown)
    if rest > 0:
        out.append(f"{rest} more not listed; filter by method, resolution or ligands to narrow.")
    return _ok("\n".join(out), {"accession": prof["accession"], "matching": len(rows),
                                "listed": sorted(shown)})


def tool_protein_function(name: str = "") -> ToolResult:
    """
    Report a protein's biological role from UniProt's curated annotation.

    Answers "what does X do", "what is X's function", "what does X interact
    with" — biological role, not structure composition (that's
    describe_structure) and not structure availability (that's
    find_protein). Uses the FUNCTION and SUBUNIT comments UniProt curators
    wrote for this entry; never invents a role from the protein's name.

    Args:
        name: Protein name, gene symbol or UniProt accession. Empty reuses
              the last lookup, so this can follow a find_protein call
              without re-naming the protein.

    Returns:
        The FUNCTION and SUBUNIT text UniProt has on file, or a plain
        statement that UniProt has no function annotation for this entry —
        never a guess assembled from the name alone.
    """
    prof = state.protein_profile
    if name or prof is None:
        prof, err = resolve_protein(name or state.protein_query or open_structure_accession())
        if err:
            return _fail(err)
    lines = [f"{prof['protein_name']} ({prof['accession']})"]
    if prof.get("replaced_accession"):
        lines.append(f"(UniProt merged {prof['replaced_accession']} into {prof['accession']}.)")
    if prof["function"]:
        if prof.get("function_automatic"):
            lines.append("Function (AUTOMATIC annotation — written by UniProt's UniRule/ARBA "
                         "rules from a sequence-family match, not reviewed by a curator): "
                         + prof["function"])
        else:
            lines.append("Function: " + prof["function"])
    if prof["subunit"]:
        lines.append("Subunit structure: " + prof["subunit"])
    data = {"accession": prof["accession"], "curated_function": bool(prof["function"]),
            "automatic": bool(prof["function"] and prof.get("function_automatic")),
            "inferred": False, "structural_neighbours": False}
    if not prof["function"]:
        lines.append("UniProt has no FUNCTION annotation for this entry — this protein "
                     "may be uncharacterized or under-studied.")
        fallback = _function_fallback(prof["accession"])
        neighbours = _structure_function_lines(prof["accession"])
        lines.extend(fallback)
        lines.extend(neighbours)
        # run_agent's caveat footer keys on these, not on the heading text.
        data["inferred"] = any(l.startswith("INFERRED FUNCTION") for l in fallback + neighbours)
        data["structural_neighbours"] = any(
            l.startswith("INFERRED FUNCTION FROM STRUCTURAL NEIGHBOURS") for l in neighbours)
    return _ok("\n".join(lines), data)


# P13: only reached when UniProt has no FUNCTION text; never shown next to one.
_GO_ASPECT = {"F": "Molecular function", "P": "Biological process"}


def _function_fallback(accession: str) -> list:
    """
    Report what UniProt still holds for an entry with no FUNCTION comment.

    GO terms with experimental or curator evidence codes are observations and
    are reported as such. Family membership, InterPro domains, electronically
    transferred GO terms and EC numbers are computational inferences, so they
    go under one explicit LOW CONFIDENCE heading that run_agent keys its
    caveat footer on.
    """
    ev, err = pacc.function_evidence(accession)
    if err:
        return [f"Could not fetch family/GO data to infer a role: {err}"]

    def go_lines(terms):
        out = []
        for aspect, label in _GO_ASPECT.items():
            picked = [f"{t} [{c}]" for a, t, c in terms if a == aspect]
            if picked:
                more = f" (+{len(picked) - 8} more)" if len(picked) > 8 else ""
                out.append(f"  {label}: " + "; ".join(picked[:8]) + more)
        return out

    lines = []
    recorded = go_lines(ev["recorded_go"])
    if recorded:
        lines.append("Recorded GO annotations (experimental or curator evidence code in "
                     "brackets — observations, not predictions):")
        lines.extend(recorded)

    inferred = []
    if ev["family"]:
        inferred.append("  Sequence family: " + "; ".join(ev["family"]))
    if ev["interpro"]:
        inferred.append("  InterPro families/domains: " + "; ".join(
            f"{n} ({i})" for i, n in ev["interpro"][:6]))
    inferred.extend(go_lines(ev["inferred_go"]))
    if ev["ec"]:
        inferred.append("  EC number (rule-assigned): " + ", ".join(ev["ec"]))
    if ev["keywords"]:
        inferred.append("  UniProt keywords: " + ", ".join(n for _, n in ev["keywords"]))
    if inferred:
        lines.append("INFERRED FUNCTION (LOW CONFIDENCE — computational, from sequence-"
                     "family and domain matches, not a curated or measured function):")
        lines.extend(inferred)
        lines.append("Caveat: belonging to a family or carrying a domain suggests a role but "
                     "does not establish it — family members can differ in substrate or "
                     "partner, or have lost activity. Report these as a computational guess, "
                     "not as this protein's known function, and keep this heading's "
                     "LOW CONFIDENCE label in the reply.")
    if not recorded and not inferred:
        lines.append("UniProt has no family, domain or GO information for it either — there "
                     "is nothing to base even a low-confidence guess on. Say so; do not "
                     "guess a role from the name.")
    return lines


def tool_load_protein(name: str, organism: str = "human", prefer: str = "balanced",
                      method: str = "") -> ToolResult:
    """
    Load the best PDB structure of a protein named in words.

    The bridge between the protein layer and the viewer: "load the human
    insulin receptor" picks a file the way the Proteins panel would and adds
    it to the scene, rather than making the user find an accession first.

    Falls back to the AlphaFold DB predicted model when the protein has no
    experimental structure at all (not merely none matching `method`) — most
    UniProt entries have no PDB deposition, and AlphaFold covers nearly all
    of them.

    Args:
        name    : Protein name, gene symbol or UniProt accession.
        organism: Species. "human" by default.
        prefer  : "balanced" (default), "coverage" or "resolution".
        method  : Restrict to a technique, e.g. "X-ray".

    Returns:
        The load confirmation with a line on why that file was chosen.
    """
    prof, err = resolve_protein(name, organism)
    if err:
        return _fail(err)
    rows = pacc.filter_structures(prof["structures"], method=method, loadable_only=True)
    if not rows:
        # A method filter narrowing existing structures to zero is a different
        # situation from the protein having none at all — only the latter
        # should fall back to a predicted model, or the filter would be
        # silently ignored.
        any_rows = (pacc.filter_structures(prof["structures"], loadable_only=True)
                    if method else rows)
        if any_rows:
            return _fail(f"{prof['protein_name']} ({prof['accession']}) has no structure "
                         f"that can be loaded here by {method}.",
                         {"accession": prof["accession"], "loadable": len(any_rows)})
        dest, af_err = download_alphafold(prof["accession"])
        if af_err:
            return _fail(f"{prof['protein_name']} ({prof['accession']}) has no experimental "
                         f"structure in the PDB, and {af_err[0].lower()}{af_err[1:]}",
                         {"accession": prof["accession"]})
        label = f"AF-{prof['accession']}"
        first = not structures()
        note = "" if first else _recolor_for_comparison()
        register_structure(label, dest, source="alphafold")
        state.camera_target = None
        if first and not state.representations:
            state.representations = [dict(r, id=uuid.uuid4().hex[:8])
                                                for r in DEFAULT_REPS]
        return _ok(f"{prof['protein_name']} ({prof['accession']}) has no experimental "
                   f"structure in the PDB — loaded the AlphaFold predicted model "
                   f"({label}) instead. Confidence (pLDDT) varies by residue; treat "
                   f"low-confidence regions as illustrative, not a fitted structure."
                   f"{note}",
                   {"accession": prof["accession"], "loaded": label, "alphafold": True},
                   files=[dest])
    # The top-ranked entry is not always loadable: RCSB serves no PDB-format file
    # for mmCIF-only entries, and the rank is computed from metadata that does not
    # say so. Walk down the ranking rather than failing on the first one, since the
    # user asked for the protein, not for that entry.
    ranked = pacc.rank_structures(rows, prefer)
    best, msg, skipped = None, None, []
    for cand in ranked[:5]:
        msg = tool_add_structure(cand["pdb_id"])
        if msg.ok:
            best = cand
            break
        skipped.append(cand["pdb_id"])
    if best is None:
        return _fail(f"None of the top {len(skipped)} structures of "
                     f"{prof['protein_name']} ({prof['accession']}) could be loaded "
                     f"({', '.join(skipped)}). The last error was: {msg}",
                     {"accession": prof["accession"], "skipped": skipped})
    skipped_note = (f" {', '.join(skipped)} ranked higher but could not be loaded."
                    if skipped else "")
    res = f"{best['resolution']:.2f} Å" if best["resolution"] is not None else "no resolution"
    # Say which chain is the protein asked for, and what else is in the file —
    # the top-ranked entry is often a complex, and its chain A is not
    # necessarily the protein that was searched for.
    entry = find_structure(best["pdb_id"])
    chains = chain_molecules(entry)
    ours = [c for c in chains
            if any(a.split("-")[0] == prof["accession"] for a in c["uniprot"])]
    if ours:
        where = "; ".join(f"chain {c['chain']}, residues {c['first']}-{c['last']} resolved"
                          for c in ours)
        others = [c for c in chains if c not in ours]
        where = (f" {prof.get('gene') or prof['protein_name']} is {where}"
                 + (" (the construct maps to UniProt "
                    f"{best['start']}-{best['end']}, but only the resolved residues are in the file)"
                    if best["start"] and best["end"] else ""))
        if others:
            where += (". The file also contains " + "; ".join(
                f"chain {c['chain']} = {c['molecule'] or 'unnamed'}" for c in others))
        drawn = chains_drawn(entry)
        if drawn and len(drawn) == len(chains):
            where += f". All {len(chains)} chains are drawn in the viewer"
        where += "."
    else:
        where = (f" Residues {best['start']}–{best['end']} of the sequence "
                 f"({best['coverage_pct']:.0f}%).")
    return _ok(f"{msg} {best['pdb_id']} is the {prefer} choice for "
               f"{prof['protein_name']} ({prof['accession']}): {best['method']}, {res}"
               + (f", {best['title']}" if best["title"] else "") + "."
               + where
               + skipped_note
               + f" {len(rows)} structures of this protein are loadable in total "
                 "(protein_structures lists them).",
               {"accession": prof["accession"], "loaded": best["pdb_id"],
                "method": best["method"], "resolution": best["resolution"],
                "protein_chains": [c["chain"] for c in ours],
                "chains": {c["chain"]: c["molecule"] for c in chains},
                "skipped": skipped,
                "loadable": len(rows)},
               files=msg.files)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
