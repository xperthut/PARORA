# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — describe_structure, fold classification, Foldseek neighbours, function lines.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.undo import *  # noqa: F401,F403


@rt.cache_data(show_spinner=False)
def _cached_summary(path: str, mtime: float, schema: int):
    """
    Parse and cache a structure's composition.

    mtime busts the cache when the file changes; schema busts it when the shape
    of the report changes. The second one is not optional: st.cache_data keys on
    this function's own code, not on srep.summarize's, so without it an edit to
    the report would leave the running app feeding stale dicts to the new
    formatters.
    """
    return srep.summarize(path)


def structure_summary(target: str = ""):
    """
    Composition report for a loaded structure, or None if there is no such one.

    Args:
        target: PDB id, label or sid. Empty means the active structure.
    """
    entry = find_structure(target) if target else active_structure()
    if not entry or not Path(entry["path"]).exists():
        return None
    return _cached_summary(entry["path"], Path(entry["path"]).stat().st_mtime,
                           srep.SCHEMA_VERSION)


def tool_describe_structure(target: str = "", detail: str = "brief") -> ToolResult:
    """
    Describe what a structure contains, in plain language.

    "brief" is four lines: what the structure is, how large, and which residues
    are non-standard. "full" adds the per-chain breakdown, missing residues,
    chain breaks and every component's full chemical name.

    Standard means one of the 20 amino acids; everything else that occupies a
    residue slot — modified amino acids, nucleotides, ligands, cofactors, ions,
    buffer components — is reported as non-standard, with water counted
    separately.

    Args:
        target: PDB id of the structure to describe. Empty for the active one.
        detail: "brief" (default) or "full".

    Returns:
        A plain-text report, or an error message.
    """
    if not structures():
        return _fail(NO_STRUCTURE)
    summary = structure_summary(target)
    if summary is None:
        return _fail(f"No structure called '{target}' is loaded. Loaded: "
                     + ", ".join(s["pdb_id"] for s in structures()))
    text = (srep.as_text(summary)
            if (detail or "brief").lower() in ("full", "detailed", "long", "all")
            else srep.as_brief(summary))
    entry = find_structure(target) if target else active_structure()
    return _ok(text + _pocket_summary(entry),
               {"pdb_id": entry["pdb_id"] if entry else target,
                "totals": summary["totals"], "models": summary["models"],
                "waters": summary["waters"],
                "components": {c["code"]: c["count"] for c in summary["components"]}})


def _pocket_summary(entry) -> str:
    """
    One line on pockets already found for this file by find_pockets, so a
    later composition question does not read as "no ligand = no binding
    site". Only reuses a finished run — never starts fpocket itself.
    """
    found = state.get("pockets")
    if not entry or not found or found["path"] != entry["path"] or not found["by_rank"]:
        return ""
    ps = list(found["by_rank"].values())
    drug = [p for p in ps if p.get("drug_score", 0) >= pkt.DRUGGABLE]
    tail = (f"; predicted druggable: " + ", ".join(
        f"pocket {p['rank']} ({p['drug_score']:.2f}"
        + (", holds " + p["occupants"][0]["label"] if p["occupants"] else ", empty") + ")"
        for p in drug) if drug else "; none predicted druggable")
    return f"\nPockets (fpocket, found earlier): {len(ps)} candidate pocket(s){tail}."


@rt.cache_data(show_spinner=False, ttl=3600)
def _cached_classification(pdb_id: str, schema: int):
    """
    Look up and cache a PDB entry's CATH/SCOP classification (PDBe SIFTS).

    ttl caps how long a transient SIFTS outage would otherwise be remembered
    as "no classification" — same reasoning as _cached_protein_profile's ttl.
    """
    return topo.lookup_classification(pdb_id)


@rt.cache_data(show_spinner=False, ttl=3600)
def _cached_observed_segments(pdb_id: str, schema: int):
    """Cache a PDB entry's observed-residue segments (PDBe polymer_coverage)."""
    return topo.observed_segments(pdb_id)


@rt.cache_data(show_spinner=False)
def _cached_dssp(path: str, mtime: float, schema: int):
    """Run and cache DSSP on a structure; mtime and schema bust the cache."""
    return topo.run_dssp(path)


@rt.cache_data(show_spinner=False)
def _cached_foldseek(path: str, mtime: float, chains: tuple, max_hits: int,
                     exclude: str, db: str, schema: int):
    """
    Run and cache a Foldseek search; mtime, db and schema bust the cache.
    db is a local database prefix, or "online" for search.foldseek.com.
    """
    if db == "online":
        return fsk.search_online(path, list(chains), max_hits=max_hits,
                                 exclude_pdb_id=exclude)
    return fsk.search(path, list(chains), max_hits=max_hits, exclude_pdb_id=exclude,
                      db=db)


def _foldseek_choice(entry: dict, info: dict = None) -> str:
    """
    The question to put to the user when there is no local Foldseek
    database and they have not agreed to an online search: which of the two
    they want. Deliberately a question — uploading their structure and
    downloading gigabytes are both the user's call, never the model's.
    """
    state, detail = fsk.download_status()
    if state == "running":
        return ("Structural similarity search: the local Foldseek database is still "
                "downloading — try again in a few minutes. Or, if the user prefers, "
                "search online now (uploads this structure's coordinates to "
                "search.foldseek.com).")
    download = (f"download the Foldseek PDB database locally — one-time, "
                f"~{fsk.DOWNLOAD_GB} GB download, ~{fsk.DISK_GB} GB on disk, runs in "
                "the background; searches then stay on this machine")
    if not fsk.find_foldseek():
        download += (" (needs the foldseek binary first: conda create -n foldseek "
                     "-c conda-forge -c bioconda foldseek)")
    failed = (f" A previous download failed: {detail.strip()[-150:]}"
              if state == "failed" else "")
    state.foldseek_pending = entry["pdb_id"]
    if info is not None:
        info["needs_user_choice"] = True
    # The model tends to shorten this question to "online or download?" and
    # drop the upload warning and the size, so run_agent appends this exact
    # wording to its reply instead of trusting the paraphrase.
    state.foldseek_question = (
        f"**Structural similarity search needs your choice** — no local Foldseek "
        f"database is installed.\n"
        f"1. **Search online** — uploads {entry['pdb_id']}'s coordinates to "
        f"search.foldseek.com, a public third-party server. Fine for published "
        f"structures, not for confidential ones.\n"
        f"2. **{download[0].upper()}{download[1:]}.**{failed}\n\n"
        f"Reply *search online* or *download the database*.")
    return ("NEEDS USER CHOICE — structural similarity search has no local Foldseek "
            "database. Ask the user which they want, and do not pick for them: "
            f"(1) search online — uploads {entry['pdb_id']}'s coordinates to "
            "search.foldseek.com, a public third-party server; fine for published "
            "structures, not for confidential ones; or "
            f"(2) {download}.{failed}")


def tool_download_foldseek_database() -> ToolResult:
    """
    Start downloading the local Foldseek PDB database, in the background.

    Only reachable when the user asked for it in their own words (a hard
    gate in run_agent, not just the system prompt) — this is gigabytes of
    someone else's disk and bandwidth.
    """
    state, _ = fsk.download_status()
    if state == "ready":
        return _ok("The local Foldseek database is already installed — searches run locally.",
                   {"status": "ready"})
    ok, msg = fsk.start_download()
    if ok:
        state.pop("foldseek_pending", None)
    return ToolResult(msg, ok, {"status": "downloading" if ok else "failed"})


def _fold_key(c: dict):
    """(label, name) of a CATH topology / SCOP fold — what 'same fold' means."""
    if c["source"] == "CATH":
        return (f"CATH topology {'.'.join(c['cath_id'].split('.')[:3])}", c["topology"])
    return ("SCOP fold", c["fold"])


# Hits kept per chain for the fold consensus, however many are displayed
# (Foldseek itself stops near 1000): the top hits of a well-studied protein
# are mostly its own other depositions (6VXX spike: 552 of 586 hits are
# >= 80% identical spike entries), which would otherwise crowd out
# classified homologs further down.
FOLD_POOL = 1000
# Most hits of each kind (distant / near-identical) whose classification is
# looked up for the vote — bounds the SIFTS round-trips per search.
FOLD_VOTERS = 20
# At or above this sequence identity a hit is (almost certainly) the same
# protein — one more deposition, not independent evidence of the fold.
NEAR_IDENTICAL = 0.95


def _domain_text(c: dict) -> str:
    """One CATH/SCOP domain, as reported to the model."""
    if c["source"] == "CATH":
        return (f"CATH {c['cath_id']} {c['name']} ({c['class']} / "
                f"{c['architecture']} / {c['topology']} / {c['homology']})")
    return f"SCOP {c['name']} (fold: {c['fold']})"


def _range_text(c: dict) -> str:
    """A domain's author-numbered residue ranges, e.g. '82-145' or '5-40, 90-120'."""
    return ", ".join(f"{s}-{e}" for s, e in c.get("ranges", []) if s is not None)


def _hit_domains(hits: list) -> dict:
    """
    For every PDB hit, the classified domains its alignment actually covers.

    SIFTS lookups for all distinct hit entries run in parallel (a pool of 20
    hits sequentially is ~20 s of HTTP round-trips). Observed-residue
    segments are fetched only for multi-domain chains — the only case where
    the exact numbering decides the answer.

    Returns:
        {id(hit): (all_domains_of_chain, covered_domains)}.
    """
    pdb_hits = [h for h in hits if h["kind"] == "pdb"]
    ids = sorted({h["pdb_id"] for h in pdb_hits})
    if not ids:
        return {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        cls = dict(zip(ids, pool.map(
            lambda i: _cached_classification(i, topo.SCHEMA_VERSION), ids)))
        multi = sorted({h["pdb_id"] for h in pdb_hits
                        if len(cls[h["pdb_id"]].get(h["chain"], [])) > 1})
        segs = dict(zip(multi, pool.map(
            lambda i: _cached_observed_segments(i, topo.SCHEMA_VERSION), multi)))
    out = {}
    for h in pdb_hits:
        doms = cls[h["pdb_id"]].get(h["chain"], [])
        seg = segs.get(h["pdb_id"], {}).get(h["chain"])
        out[id(h)] = (doms, topo.pick_domains(doms, h["tstart"], h["tend"], seg))
    return out


def _spread(hits: list, n: int) -> list:
    """
    n hits spread evenly over the identity range, lowest identity first.

    Taking the first n by E-value picks n variants of the query's own
    protein at 90-94% identity; spreading picks distinct homolog families,
    which are the independent evidence a fold vote needs.
    """
    ranked = sorted(hits, key=lambda h: h["fident"])
    if len(ranked) <= n:
        return ranked
    step = len(ranked) / n
    return [ranked[int(i * step)] for i in range(n)]


def _fold_consensus(hits: list, doms_of: dict) -> str:
    """
    Which known fold(s) the classified hits in the pool point at.

    Every hit votes once for each fold its aligned domain(s) belong to.
    Near-identical hits (>= NEAR_IDENTICAL identity: the same protein again)
    are left out of the vote whenever more distant classified hits exist, so
    twenty copies of one protein cannot outvote real homologs — and are
    used, but labelled, when they are all there is.
    """
    classified = [h for h in hits if doms_of.get(id(h), ((), ()))[1]]
    if not classified:
        return (f"    None of the hits checked ({len(hits)} found, classification "
                f"looked up for up to {FOLD_VOTERS} spread across the identity "
                "range) has a CATH/SCOP classification covering the aligned "
                "region, so no known fold can be named from them.")
    distant = [h for h in classified if h["fident"] < NEAR_IDENTICAL]
    voters = distant or classified
    votes = {}
    for h in voters:
        for key in {_fold_key(d) for d in doms_of[id(h)][1]}:
            votes.setdefault(key, set()).add(h["pdb_id"].upper())
    ranked = sorted(votes.items(), key=lambda kv: -len(kv[1]))
    (kind, name), top = ranked[0]
    note = (f"{len(hits)} hits found; classification looked up for up to "
            f"{FOLD_VOTERS} spread across the identity range")
    skipped = len(classified) - len(distant)
    if distant and skipped:
        note += (f"; {skipped} near-identical hit(s) (≥{NEAR_IDENTICAL:.0%} "
                 "sequence identity, same protein) left out of the vote")
    elif not distant:
        note += (f"; every classified hit is ≥{NEAR_IDENTICAL:.0%} identical — "
                 "other depositions of the same protein, not independent homologs")
    line = (f"    Fold consensus: {len(top)} of {len(voters)} classified hits "
            f"share {kind} ({name}) [{note}].")
    others = [f"{k} ({n}) — {len(v)} hit(s)" for (k, n), v in ranked[1:3] if len(v) >= 2]
    if others:
        line += " Also aligned to: " + "; ".join(others) + "."
    return line


@rt.cache_data(show_spinner=False, ttl=3600)
def _cached_uniprot_by_chain(pdb_id: str, schema: int):
    """Cache a PDB entry's chain -> UniProt accession map (PDBe SIFTS)."""
    return topo.uniprot_by_chain(pdb_id)


# Neighbours whose UniProt entry is looked up for a function to transfer.
FUNCTION_TRANSFER_CANDIDATES = 12


def _structure_function_lines(accession: str) -> list:
    """
    P13 structure-based transfer: the curated functions of the proteins a
    loaded structure of `accession` resembles (Foldseek), for an entry with
    no FUNCTION of its own.

    Local databases only — this runs without being asked for, so it must not
    upload the user's structure; online search stays behind
    find_structural_neighbors' consent question. Every transferred function
    sits under an INFERRED ... LOW CONFIDENCE heading with the evidence
    (TM-score, identity, coverage) next to it.
    """
    acc = (accession or "").strip().upper()
    entry, chains = None, []
    for s in structures():
        if _foldseek_exclude(s).upper() == acc:
            entry, chains = s, list(_atoms_of(s)["chains_present"])
            break
        mine = [m["chain"] for m in srep.chain_molecules(s["path"])
                if acc in [u.upper() for u in m.get("uniprot") or []]]
        if mine:
            entry, chains = s, mine
            break
    if not entry:
        return ["Structure-based check: not run — no structure of this protein is loaded "
                "(load it to have its structural neighbours' known functions compared)."]
    dbs = [d for d in (fsk.find_database() if fsk.availability()[0] else None,
                       fsk.find_afdb_database() if fsk.find_foldseek() else None) if d]
    if not dbs:
        return ["Structure-based check: not run — no local Foldseek database. "
                "find_structural_neighbors can search online if the user agrees to upload "
                "the structure."]

    hits = []
    for db in dbs:
        ok, msg, result = _cached_foldseek(
            entry["path"], Path(entry["path"]).stat().st_mtime, tuple(chains),
            FOLD_POOL, _foldseek_exclude(entry), db, fsk.SCHEMA_VERSION)
        if ok:
            hits += [h for g in result.values() for h in g["hits"]]
    hits.sort(key=lambda h: h["evalue"])
    pdb_ids = sorted({h["pdb_id"] for h in hits if h["kind"] == "pdb"}
                     )[:FUNCTION_TRANSFER_CANDIDATES * 3]
    with ThreadPoolExecutor(max_workers=8) as pool:
        maps = dict(zip(pdb_ids, pool.map(
            lambda i: _cached_uniprot_by_chain(i, topo.SCHEMA_VERSION), pdb_ids)))
    best = {}          # neighbour accession -> its best (lowest E) hit
    for h in hits:
        n_acc = (h.get("accession") if h["kind"] == "afdb"
                 else maps.get(h["pdb_id"], {}).get(h["chain"]))
        n_acc = (n_acc or "").split("-")[0].upper()
        if n_acc and n_acc != acc and n_acc not in best:
            best[n_acc] = h
        if len(best) >= FUNCTION_TRANSFER_CANDIDATES:
            break
    if not best:
        return ["Structure-based check: Foldseek found no confident structural neighbour "
                "(E-value ≤ 1e-3) that maps to a UniProt entry — nothing to transfer."]
    with ThreadPoolExecutor(max_workers=8) as pool:
        known = list(pool.map(lambda a: pacc.known_function(a)[0], list(best)))
    rows = [(k, best[k["accession"]]) for k in known
            if k and k["function"] and not k["automatic"]][:3]
    if not rows:
        return [f"Structure-based check: {len(best)} structural neighbours checked; none has "
                "a curated UniProt function to transfer."]
    lines = ["INFERRED FUNCTION FROM STRUCTURAL NEIGHBOURS (LOW CONFIDENCE — Foldseek "
             "similarity of this structure to proteins with curated functions; similar "
             "shape does not mean same function):"]
    for k, h in rows:
        tm = f"TM-score {min(h['tmscore'], 1.0):.2f}, " if h["tmscore"] is not None else ""
        cov = (h["qend"] - h["qstart"] + 1) / max(h["qlen"], 1)
        src = (f"PDB {h['pdb_id'].upper()} chain {h['chain']}" if h["kind"] == "pdb"
               else "AlphaFold model")
        text = k["function"] if len(k["function"]) <= 300 else k["function"][:297] + "…"
        lines.append(f"  {k['name']} ({k['accession']}, {k['organism']}; {src}) — {tm}"
                     f"E={h['evalue']:.1e}, {h['fident']:.0%} sequence identity, aligned "
                     f"over {cov:.0%} of the query: {text}")
    lines.append("Caveat: a shared fold often goes with a shared broad role but can differ "
                 "in substrate, partner or activity — and sequence identity below ~30% makes "
                 "a specific transfer unreliable. Report these as candidates, not as this "
                 "protein's function, and keep the LOW CONFIDENCE label.")
    return lines


def _foldseek_exclude(entry: dict) -> str:
    """The id of the query's own entry, so it is not reported as its own neighbour."""
    # An AlphaFold model, however it was loaded: "AF-O95905" (load_protein),
    # "AF_O95905" (its cached file name, re-fetched or loaded locally).
    m = re.match(r"AF[-_]([A-Za-z0-9]+)", entry["pdb_id"])
    if m:
        return m.group(1)
    if entry.get("source") == "rcsb":
        return entry["pdb_id"]
    return ""


def _afdb_neighbor_lines(entry: dict, chains: list, max_hits: int,
                         info: dict = None) -> list:
    """
    Foldseek hits against the local AlphaFold DB (Swiss-Prot) database.

    Reaches reviewed proteins with no experimental structure — the case
    where the PDB search finds nothing (AF-O95905: no PDB match, but its
    mouse, plant and fly orthologs here). Hits are predicted models with no
    CATH/SCOP classification, so they name proteins, never a fold.
    Local only: nothing is uploaded, so no consent question is needed.
    Returns [] when the database is not installed. `info`, when given, gets
    "afdb_neighbours" (the hits' accessions) for run_agent's provenance note.
    """
    info = {} if info is None else info
    db = fsk.find_afdb_database()
    if not db or not fsk.find_foldseek():
        return []
    ok, msg, result = _cached_foldseek(
        entry["path"], Path(entry["path"]).stat().st_mtime, tuple(chains),
        max_hits, _foldseek_exclude(entry), db, fsk.SCHEMA_VERSION)
    if not ok:
        return [f"  AlphaFold DB search failed: {msg}"]
    info["afdb_neighbours"] = [h.get("accession") or h.get("target")
                               for g in result.values() for h in g["hits"]]
    lines = [f"  AlphaFold DB neighbours (Foldseek vs the local "
             f"'{Path(db).name}' database — AlphaFold predicted models of reviewed "
             "UniProt entries, E-value ≤ 1e-3; no CATH/SCOP classification exists "
             "for these, so they name similar proteins, not a fold):"]
    for group in result.values():
        label = ", ".join(group["chains"])
        if not group["hits"]:
            lines.append(f"    chain {label}: no confident match here either.")
            continue
        lines.append(f"    chain {label}:")
        for i, h in enumerate(group["hits"], 1):
            tm = (f"TM-score {min(h['tmscore'], 1.0):.2f}, "
                  if h["tmscore"] is not None else "")
            who = (f"UniProt {h['accession']}" if h["kind"] == "afdb" else h["target"])
            lines.append(
                f"      {i}. {who} — {h['description']} — {tm}homology probability "
                f"{h['prob']:.2f}, E={h['evalue']:.1e}, {h['fident']:.0%} sequence "
                f"identity, query positions {h['qstart']}-{h['qend']} of {h['qlen']}")
    return lines


def _structural_neighbor_lines(entry: dict, chains: list, max_hits: int,
                               where: str = "auto", database: str = "pdb",
                               info: dict = None) -> list:
    """
    Foldseek hits for some chains of a structure, each annotated with the
    hit's own CATH/SCOP classification, plus a per-chain fold consensus.

    Shared by tool_find_structural_neighbors and tool_describe_fold's
    no-classification fallback. Every fold named here is a curated
    classification of a real aligned PDB chain — never inferred.

    where: "local", "online" or "auto". Auto uses the local database when
    installed, the online server only if the user already agreed to it this
    session, and otherwise returns the question of which one they want.

    database: "pdb" (default) — chains with no confident PDB match then also
    get the local AlphaFold DB search, when installed; "alphafold" — only
    the local AlphaFold DB search.

    info: optional dict filled with what the lines say, for ToolResult.data —
    "needs_user_choice", "error", "hits" (PDB id + chain), "no_pdb_match"
    (chains), "afdb_neighbours".
    """
    info = {} if info is None else info
    if database == "alphafold":
        lines = _afdb_neighbor_lines(entry, chains, max_hits, info)
        if not lines:
            info["error"] = "AlphaFold DB Foldseek database not installed"
        return lines or [
            "The AlphaFold DB (Swiss-Prot) Foldseek database is not installed "
            "(~1.6 GB download, ~2.4 GB on disk). Install: foldseek databases "
            f"Alphafold/Swiss-Prot {fsk.DEFAULT_AFDB} /tmp/fs — or set FOLDSEEK_AFDB."]

    local_ok, local_msg = fsk.availability()
    online_ok = entry["path"] in state.get("foldseek_online_ok", set())
    if where == "local" and not local_ok:
        if fsk.find_database():
            info["error"] = local_msg
            return [local_msg]
        return [_foldseek_choice(entry, info)]
    if where == "online" and not online_ok:
        return [_foldseek_choice(entry, info)]
    if where == "auto":
        if local_ok:
            where = "local"
        elif online_ok:
            where = "online"
        else:
            return [_foldseek_choice(entry, info)]

    exclude = _foldseek_exclude(entry)
    db = "online" if where == "online" else fsk.find_database()
    ok, msg, result = _cached_foldseek(
        entry["path"], Path(entry["path"]).stat().st_mtime, tuple(chains),
        max(max_hits, FOLD_POOL), exclude, db, fsk.SCHEMA_VERSION)
    if not ok:
        info["error"] = msg
        return [msg]
    state.pop("foldseek_pending", None)
    info["where"] = where

    against = (f"the {fsk.ONLINE_DB} database on search.foldseek.com (online)"
               if where == "online" else f"the local '{Path(db).name}' database")
    lines = [f"Structural neighbours (Foldseek, this structure's own coordinates vs "
             f"{against}, E-value ≤ 1e-3):"]
    no_pdb_match = []
    for rep, group in result.items():
        label = ", ".join(group["chains"])
        pool_hits = group["hits"]
        if not pool_hits:
            lines.append(f"  chain {label}: no confident structural match to any "
                         "entry in the database — no known fold can be named from "
                         "structural similarity.")
            no_pdb_match.append(rep)
            continue
        lines.append(f"  chain {label}:")
        info.setdefault("hits", []).extend(
            f"{h['pdb_id'].upper()}:{h['chain']}" if h["kind"] == "pdb"
            else (h.get("accession") or h.get("name") or "") for h in pool_hits[:max_hits])
        # Classify what is shown plus the distant hits (the independent
        # evidence); near-identical ones only when no distant hit is classified.
        shown = pool_hits[:max_hits]
        distant = _spread([h for h in pool_hits if h["fident"] < NEAR_IDENTICAL],
                          FOLD_VOTERS)
        doms_of = _hit_domains(shown + [h for h in distant if h not in shown])
        if not any(doms_of.get(id(h), ((), ()))[1] for h in distant):
            near = [h for h in pool_hits if h["fident"] >= NEAR_IDENTICAL
                    and id(h) not in doms_of][:FOLD_VOTERS]
            doms_of.update(_hit_domains(near))
        for i, h in enumerate(shown, 1):
            tm = (f"TM-score {min(h['tmscore'], 1.0):.2f}, "
                  if h["tmscore"] is not None else "")
            stats = (f"{tm}homology probability "
                     f"{h['prob']:.2f}, E={h['evalue']:.1e}, {h['fident']:.0%} sequence "
                     f"identity, query positions {h['qstart']}-{h['qend']} of {h['qlen']}")
            if h["kind"] == "pdb":
                all_doms, covered = doms_of.get(id(h), ([], []))
                if not all_doms:
                    cls = "no CATH/SCOP classification on file"
                elif len(all_doms) == 1:
                    cls = _domain_text(all_doms[0])
                elif covered:
                    cls = "; ".join(
                        f"aligned to its domain {all_doms.index(d) + 1} of "
                        f"{len(all_doms)} (residues {_range_text(d)}): {_domain_text(d)}"
                        for d in covered)
                else:
                    cls = (f"chain has {len(all_doms)} classified domains, none "
                           "covering the aligned region")
                lines.append(f"    {i}. PDB {h['pdb_id'].upper()} chain {h['chain']} — "
                             f"{h['description']} — {stats} — {cls}")
            elif h["kind"] == "afdb":
                lines.append(f"    {i}. AlphaFold DB model of UniProt {h['accession']} — "
                             f"{h['description']} — {stats} — predicted model, no "
                             "CATH/SCOP lookup")
            else:
                lines.append(f"    {i}. {h['name']} — {h['description']} — {stats}")
        lines.append(_fold_consensus(pool_hits, doms_of))
    if no_pdb_match:
        info["no_pdb_match"] = list(no_pdb_match)
        lines.extend(_afdb_neighbor_lines(entry, no_pdb_match, max_hits, info))
    return lines


def tool_describe_fold(chain: str = "") -> ToolResult:
    """
    Report a structure's fold/topology — real, sourced data, never a guess.

    Two independent sources, reported separately: an existing CATH/SCOP
    classification (a database lookup via PDBe SIFTS, used when the entry
    has one — more accurate than anything computed) and a DSSP-computed
    secondary-structure topology string from this structure's own
    coordinates (attempted always, and the fallback when no classification
    exists — e.g. an AlphaFold model, which has no PDB accession for SIFTS
    to key on). This is fold/topology, not composition — use
    describe_structure for ligands, chains and residues — and never a
    model-guessed fold name assembled from the structure's name.

    Args:
        chain: Restrict to one chain, e.g. "A". Empty covers every chain,
               grouping identical folds together (e.g. hemoglobin's A/C and
               B/D) instead of repeating them.

    Returns:
        A plain-text report, or an honest statement that neither source has
        anything for this structure — never an invented fold name.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)

    atoms = _atoms_of(entry)
    chains = atoms["chains_present"]
    wanted_chain = ""
    if (chain or "").strip():
        wanted_chain = chain.strip().upper().replace("CHAIN", "").strip()
        if wanted_chain not in chains:
            return _fail(f"Chain {wanted_chain} is not in {entry['pdb_id']}. "
                         f"Chains present: {', '.join(chains)}", {"chains": list(chains)})
        chains = [wanted_chain]

    lines = [f"Fold/topology for {entry['pdb_id']}"
            + (f", chain {wanted_chain}" if wanted_chain else "")]

    # 1. Existing classification, only meaningful for a real PDB accession.
    classification = {}
    if entry.get("source") == "rcsb":
        classification = _cached_classification(entry["pdb_id"], topo.SCHEMA_VERSION)
        groups = {}
        for ch in chains:
            doms = classification.get(ch)
            if not doms:
                continue
            key = tuple((d["source"], d.get("cath_id") or d.get("sunid"),
                         tuple(d["ranges"])) for d in doms)
            groups.setdefault(key, {"doms": doms, "chains": []})["chains"].append(ch)

        def _dom_line(c):
            if c["source"] == "CATH":
                return (f"CATH {c['cath_id']} — {c['name']} ({c['class']} / "
                        f"{c['architecture']} / {c['topology']} / {c['homology']})")
            return (f"SCOP — {c['name']} ({c['class']} / fold: {c['fold']} / "
                    f"superfamily: {c['superfamily']})")

        if groups:
            lines.append("Existing classification (CATH/SCOP):")
            for g in groups.values():
                doms, chain_label = g["doms"], ", ".join(g["chains"])
                if len(doms) == 1:
                    lines.append(f"  chain {chain_label}: {_dom_line(doms[0])}")
                    continue
                lines.append(f"  chain {chain_label}: {len(doms)} domains, "
                             "N- to C-terminal:")
                for n, d in enumerate(doms, 1):
                    lines.append(f"    domain {n}, residues {_range_text(d)}: {_dom_line(d)}")
        else:
            lines.append("No CATH/SCOP classification on file for this entry.")
    else:
        lines.append(
            f"No CATH/SCOP lookup attempted — {entry['pdb_id']} is "
            + ("an AlphaFold predicted model" if entry.get("source") == "alphafold"
               else "a local file")
            + ", not a PDB accession SIFTS can classify.")

    # 2. DSSP-computed topology, attempted regardless — corroborates a
    #    database hit, or stands in when there isn't one.
    if topo.dssp_available():
        ok, msg, per_residue = _cached_dssp(
            entry["path"], Path(entry["path"]).stat().st_mtime, topo.SCHEMA_VERSION)
        if ok:
            seen = {}
            for ch in chains:
                s = topo.topology_string(per_residue, ch)
                if s:
                    seen.setdefault(s, []).append(ch)
            if seen:
                lines.append("Computed topology (DSSP, this structure's own coordinates):")
                for s, chs in seen.items():
                    lines.append(f"  chain {', '.join(chs)}: {s}")
            else:
                lines.append("DSSP found no helix or strand content for the requested chain(s).")
        else:
            lines.append(msg)
    else:
        lines.append(
            "DSSP not installed — computed topology unavailable. Set DSSP_BIN "
            "or install: conda create -n dssp -c conda-forge dssp")

    # 3. Chains with no classification of their own: which classified
    #    structures do they resemble? (Foldseek, optional.)
    unclassified = [ch for ch in chains if ch not in classification]
    info = {}
    if unclassified:
        lines.extend(_structural_neighbor_lines(entry, unclassified, max_hits=3, info=info))

    # One verdict line up front. With the classification, DSSP and the
    # "no classification" wording all in one report, qwen2.5:7b wrote "does
    # not have an existing fold classification... categorized as Globin-like"
    # for 4HHB chain A, which has one.
    classified = [ch for ch in chains if ch in classification]
    names = []
    for ch in classified:
        for d in classification[ch]:
            n = d.get("name") or d.get("fold") or ""
            if n and n not in names:
                names.append(n)
    if classified and not unclassified:
        verdict = (f"every requested chain ({', '.join(classified)}) HAS a CATH/SCOP "
                   f"classification: {'; '.join(names)}.")
    elif classified:
        verdict = (f"chain(s) {', '.join(classified)} HAVE a CATH/SCOP classification "
                   f"({'; '.join(names)}); chain(s) {', '.join(unclassified)} have "
                   "none of their own — see the Foldseek section for those.")
    else:
        verdict = ("no requested chain has a CATH/SCOP classification — any fold named "
                   "below comes from DSSP topology or structural neighbours, not a database "
                   "entry for this structure.")
    lines.insert(1, "SUMMARY: " + verdict)

    return _ok("\n".join(lines),
               {"pdb_id": entry["pdb_id"], "classified": classified,
                "unclassified": unclassified, "folds": names,
                "classification": {ch: [d.get("cath_id") or d.get("sunid")
                                        for d in classification[ch]] for ch in classified},
                **{k: v for k, v in info.items() if k != "error"}})


def tool_find_structural_neighbors(chain: str = "", max_hits: int = 5,
                                   where: str = "auto", database: str = "pdb") -> ToolResult:
    """
    Find known structures that the loaded structure resembles in 3D.

    Runs Foldseek on this structure's own coordinates — against a local
    reference database, or search.foldseek.com if the user agreed to an
    online search — and reports each hit's own CATH/SCOP classification
    plus a per-chain fold consensus: evidence for "which known fold is
    this like", even for an AlphaFold model or a local file with no
    classification of its own. Identical chains are searched once. With no
    local database and no online consent yet, returns the question of which
    the user wants instead of choosing.

    Args:
        chain   : Restrict to one chain, e.g. "A". Empty searches every
                  distinct protein chain.
        max_hits: Neighbours reported per chain (1-20).
        where   : "auto" (default), "local" or "online".
        database: "pdb" (default; chains with no PDB match fall back to the
                  local AlphaFold DB when installed) or "alphafold" (local
                  AlphaFold DB Swiss-Prot only).

    Returns:
        A plain-text report, or why the search could not run.
    """
    entry = active_structure()
    if not entry:
        return _fail(NO_STRUCTURE)
    chains = []
    if (chain or "").strip():
        wanted = chain.strip().upper().replace("CHAIN", "").strip()
        present = _atoms_of(entry)["chains_present"]
        if wanted not in present:
            return _fail(f"Chain {wanted} is not in {entry['pdb_id']}. "
                         f"Chains present: {', '.join(present)}", {"chains": list(present)})
        chains = [wanted]
    try:
        max_hits = max(1, min(int(max_hits), 20))
    except (TypeError, ValueError):
        max_hits = 5
    lines = [f"Structural similarity search for {entry['pdb_id']}"
             + (f", chain {chains[0]}" if chains else "")]
    where = (where or "auto").strip().lower()
    if where not in ("auto", "local", "online"):
        where = "auto"
    database = (database or "pdb").strip().lower()
    database = "alphafold" if database in ("alphafold", "afdb", "af", "swissprot",
                                          "swiss-prot") else "pdb"
    info = {}
    lines.extend(_structural_neighbor_lines(entry, chains, max_hits, where, database, info))
    return ToolResult("\n".join(lines), "error" not in info,
                      {"pdb_id": entry["pdb_id"], "database": database, **info})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
