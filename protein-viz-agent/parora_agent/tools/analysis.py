# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — MDAnalysis-backed analysis tools (chains, residues, B-factors, contacts, salt bridges, H-bonds).

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.scene_edit import *  # noqa: F401,F403


def _format_chain_summary(df) -> str:
    """Convert chain-summary output into readable scientific prose."""
    if df is None or df.empty:
        return "No chain or segment information was found."

    if "error" in df.columns:
        return str(df.iloc[0]["error"])

    rows = df.to_dict(orient="records")

    # Protein residues usually contain multiple atoms per residue. Groups with
    # approximately one atom per residue are commonly waters or ions.
    protein_rows = []
    auxiliary_rows = []

    for row in rows:
        atoms = int(row.get("n_atoms", 0))
        residues = int(row.get("n_residues", 0))
        atoms_per_residue = atoms / residues if residues else 0

        if residues >= 10 and atoms_per_residue >= 2:
            protein_rows.append(row)
        else:
            auxiliary_rows.append(row)

    if not protein_rows:
        protein_rows = rows
        auxiliary_rows = []

    descriptions = []
    for row in protein_rows:
        chain = row.get("chain_or_segment") or "unlabeled"
        descriptions.append(
            f"chain {chain} contains "
            f"{int(row.get('n_residues', 0)):,} residues and "
            f"{int(row.get('n_atoms', 0)):,} atoms"
        )

    count = len(protein_rows)
    label = "primary protein chain" if count == 1 else "primary protein chains"

    response = (
        f"The loaded structure contains {count} {label}: "
        + "; ".join(descriptions)
        + "."
    )

    if auxiliary_rows:
        response += (
            f" It also contains {len(auxiliary_rows)} smaller segment"
            f"{'s' if len(auxiliary_rows) != 1 else ''}, which may represent "
            "ligands, ions, solvent, or other non-protein components."
        )

    return response


def _salt_bridge_pairs(df):
    """(within one chain, between chains) residue pairs of a salt-bridge table."""
    def _chain(label):
        return str(label).rsplit(":", 1)[-1] if ":" in str(label) else ""

    # Each pair with its closest atom contact: asked "which is the shortest",
    # qwen2.5:14b picked the first pair listed (2.717 Å) over a 2.519 Å one
    # further down the atom table (S7).
    if "distance_A" in df.columns:
        closest = df.groupby(["acidic_residue", "basic_residue"], sort=False)["distance_A"].min()
        pairs = [(a, b, float(d)) for (a, b), d in closest.items()]
    else:
        pairs = [(r.acidic_residue, r.basic_residue, None) for r in
                 df[["acidic_residue", "basic_residue"]].drop_duplicates().itertuples(index=False)]
    return ([p for p in pairs if _chain(p[0]) == _chain(p[1])],
            [p for p in pairs if _chain(p[0]) != _chain(p[1])])


def _pair_label(p) -> str:
    a, b, d = p
    return f"{a}–{b}" + (f" {d:.2f} Å" if d is not None else "")


def _df_failed(df) -> bool:
    """An analysis_tools table that reports an error instead of rows."""
    return df is not None and "error" in df.columns


def _df_rows(df) -> int:
    """Data rows in an analysis_tools table (its 'result' row means none)."""
    if df is None or df.empty or "error" in df.columns or "result" in df.columns:
        return 0
    return len(df)


def _format_salt_bridge_summary(df, cutoff: float, max_rows: int = 100) -> str:
    """Summarize geometric acidic-basic contacts."""
    if df is None or df.empty:
        return (
            f"No candidate acidic–basic contacts were found within "
            f"the {cutoff:.1f} Å cutoff."
        )

    if "error" in df.columns:
        return str(df.iloc[0]["error"])

    if "result" in df.columns:
        return str(df.iloc[0]["result"])

    required = {"acidic_residue", "basic_residue"}
    if not required.issubset(df.columns):
        return df.to_string(index=False)

    # Every pair is listed, split by whether it joins two chains: with only
    # three "representative" pairs, qwen2.5:7b said "four" while listing
    # three, and called same-chain pairs inter-chain.
    intra, inter = _salt_bridge_pairs(df)
    pairs = intra + inter

    def _list(ps):
        shown = ", ".join(_pair_label(p) for p in ps[:40])
        return shown + (f", …and {len(ps) - 40} more" if len(ps) > 40 else "")

    response = (
        f"SUMMARY: {len(pairs)} candidate salt-bridge residue pairs "
        f"({len(df)} acidic–basic atom contacts within {cutoff:.1f} Å): "
        f"{len(intra)} within one chain, {len(inter)} between two chains."
    )
    dists = [p for p in pairs if p[2] is not None]
    if dists:
        best = min(dists, key=lambda p: p[2])
        response += f" Closest pair: {_pair_label(best)}."
    if intra:
        response += f"\nWithin one chain ({len(intra)}): {_list(intra)}."
    if inter:
        response += f"\nBetween chains ({len(inter)}): {_list(inter)}."
    response += (
        "\nThese are geometry-based candidates rather than confirmed stable "
        "salt bridges. The atom-contact table is shown below"
        + (f" (first {max_rows} of {len(df)} rows)." if len(df) > max_rows else ".")
    )

    return response + "\n\n" + df.head(max_rows).to_string(index=False)


def _format_nearby_residue_summary(df, selection: str, cutoff: float) -> str:
    """Summarize residues located near a target selection."""
    if df is None or df.empty:
        return f"No residues were found within {cutoff:g} Å of {selection}."

    if "error" in df.columns:
        return str(df.iloc[0]["error"])

    residues = []
    for row in df.to_dict(orient="records"):
        label = (
            f"{row.get('resname', '')}{row.get('resid', '')}:"
            f"{row.get('chain_or_segment', '')}"
        ).rstrip(":")
        if label and label not in residues:
            residues.append(label)

    preview = ", ".join(residues[:8])

    response = (
        f"PARORA found {len(residues)} residue"
        f"{'s' if len(residues) != 1 else ''} within "
        f"{cutoff:g} Å of {selection}."
    )

    if preview:
        response += f" Nearby residues include {preview}"
        if len(residues) > 8:
            response += f", and {len(residues) - 8} additional residues"
        response += "."

    response += " These residues have been highlighted in the viewer."

    return response + "\n\n" + df.to_string(index=False)


def tool_summarize_chains() -> ToolResult:
    """Summarize chains/segments in the currently loaded structure."""
    # Chain identities come from the file's own COMPND/DBREF records, so this
    # names each chain's molecule even when MDAnalysis is unavailable.
    names = chain_map_line(active_structure(),
                           (state.focus or {}).get("accession", ""))
    entry = active_structure()
    data = {"pdb_id": entry["pdb_id"] if entry else None,
            "chains": {c["chain"]: c["molecule"] for c in chain_molecules(entry)} if entry else {}}
    u = get_universe()
    if not u:
        return (_ok(names, data) if names else
                _no_universe("requesting a chain summary"))

    try:
        df = summarize_chains_from_universe(u)
        if _df_rows(df):
            data["segments"] = {str(r["chain_or_segment"]): int(r["n_residues"])
                                for r in df.to_dict(orient="records")}
        return _ok((names + "\n\n" if names else "") + _format_chain_summary(df), data)
    except Exception as e:
        return _ok(names, data) if names else _fail(f"Error summarizing chains: {e}")


def tool_list_residues(
    chain: str = "",
    max_rows: int = 200
) -> ToolResult:
    """List residues, optionally restricted to one chain or segment."""
    u = get_universe()
    if not u:
        return _no_universe("listing residues")

    chain = str(chain or "").strip()
    max_rows = _safe_int(max_rows, 200)

    try:
        df = list_residues_from_universe(
            u,
            chain=chain or None,
            max_rows=max_rows,
        )

        if "error" in df.columns:
            return _fail(str(df.iloc[0]["error"]))

        prefix = f"Chain {chain} residues:\n" if chain else ""
        return _ok(prefix + df.to_string(index=False),
                   {"chain": chain or None, "listed": len(df),
                    "residues": [f"{r['resname']}{r['resid']}:{r['chain_or_segment']}"
                                 for r in df.to_dict(orient="records")]})

    except Exception as e:
        return _fail(f"Error listing residues: {e}")


def tool_bfactor_summary() -> ToolResult:
    """Summarize B-factor/tempfactor values for the loaded structure."""
    u = get_universe()
    if not u:
        return _fail("MDAnalysis unavailable — cannot summarize B-factors",
                     {"unavailable": "mdanalysis"})

    try:
        df = bfactor_summary_from_universe(u)
        if _df_failed(df):
            return _fail(str(df.iloc[0]["error"]))
        row = df.iloc[0]
        return _ok(df.to_string(index=False),
                   {k: round(float(row[k]), 2) for k in ("mean_bfactor", "min_bfactor",
                                                         "max_bfactor") if k in df.columns})
    except Exception as e:
        return _fail(f"Error summarizing B-factors: {e}")


def tool_detect_contacts(
    sel1: str = "protein",
    sel2: str = "protein",
    cutoff: float = 4.0,
    max_rows: int = 100
) -> ToolResult:
    """Detect residue-level contacts between two selections."""
    u = get_universe()
    if not u:
        return _fail("MDAnalysis unavailable — cannot detect contacts",
                     {"unavailable": "mdanalysis"})

    try:
        df = contact_detection_from_universe(
            u,
            sel1=sel1,
            sel2=sel2,
            cutoff=cutoff,
            max_rows=max_rows
        )
        if _df_failed(df):
            return _fail(str(df.iloc[0]["error"]))
        return _ok(df.to_string(index=False),
                   {"sel1": sel1, "sel2": sel2, "cutoff": cutoff, "contacts": _df_rows(df),
                    "pairs": ([f"{r['residue_1']} — {r['residue_2']} {r['min_distance_A']}"
                               for r in df.to_dict(orient="records")] if _df_rows(df) else [])})
    except Exception as e:
        return _fail(f"Error detecting contacts: {e}")


def tool_detect_salt_bridges(
    chain: str = "",
    cutoff: float = 4.0,
    max_rows: int = 100
) -> ToolResult:
    """
    Detect and summarize candidate salt bridges.

    When a chain is provided, both residues in every returned pair must
    belong to that chain.
    """
    u = get_universe()
    if not u:
        return _no_universe("identifying salt bridges")

    chain = str(chain).strip()
    cutoff = _safe_float(cutoff, 4.0)
    max_rows = _safe_int(max_rows, 100)

    try:
        df = salt_bridge_detection_from_universe(
            u,
            chain=chain or None,
            cutoff=cutoff,
            # Count every contact; max_rows only trims the printed table. The
            # detector stops at its row limit, which made pair counts wrong.
            max_rows=10**6,
        )

        summary = _format_salt_bridge_summary(df, cutoff, max_rows)
        if _df_failed(df):
            return _fail(summary)
        if chain:
            summary = f"Chain {chain} analysis: {summary}"
        # run_agent attaches this count and the short pair lists to the reply
        # (the model miscounted pairs and mislabelled same-chain ones).
        data = {"chain": chain or None, "cutoff": cutoff, "atom_contacts": _df_rows(df),
                "pairs": 0, "within": [], "between": []}
        if _df_rows(df) and {"acidic_residue", "basic_residue"} <= set(df.columns):
            intra, inter = _salt_bridge_pairs(df)
            data.update(pairs=len(intra) + len(inter),
                        within=[_pair_label(p) for p in intra],
                        between=[_pair_label(p) for p in inter],
                        summary=f"{len(intra) + len(inter)} candidate salt-bridge residue "
                                f"pairs ({_df_rows(df)} acidic–basic atom contacts within "
                                f"{cutoff:.1f} Å): {len(intra)} within one chain, "
                                f"{len(inter)} between two chains.")
        return _ok(summary, data)
    except Exception as e:
        return _fail(f"Error detecting salt bridges: {e}")

def tool_detect_hydrogen_bonds(
    cutoff: float = 3.5,
    max_rows: int = 100
) -> ToolResult:
    """Detect candidate hydrogen bonds using a distance-only donor/acceptor screen."""
    u = get_universe()
    if not u:
        return _fail("MDAnalysis unavailable — cannot detect hydrogen bonds",
                     {"unavailable": "mdanalysis"})

    cutoff = _safe_float(cutoff, 3.5)
    max_rows = _safe_int(max_rows, 100)
    try:
        # Count every pair; max_rows only trims the printed list. The detector
        # stopped at 100, so "how many H-bonds" read 100, and the full table
        # (26 KB for 1CRN) overflowed the model's context — its reply was "The".
        df = hydrogen_bond_detection_from_universe(u, cutoff=cutoff, max_rows=10**6)
        if _df_failed(df):
            return _fail(str(df.iloc[0]["error"]))
        rows = df.to_dict(orient="records") if "donor_residue" in df.columns else []
        if not rows:
            return _ok(f"No hydrogen-bond candidates within {cutoff:.1f} Å.",
                       {"cutoff": cutoff, "hbonds": 0, "truncated": False})
        pairs = [f"{r['donor_residue']} {r['donor_atom']} → {r['acceptor_residue']} "
                 f"{r['acceptor_atom']} {r['distance_A']:.2f} Å" for r in rows]
        head = (f"{len(rows)} candidate hydrogen bonds (donor → acceptor heavy atoms "
                f"{HBOND_MIN_DISTANCE}–{cutoff:.1f} Å apart; a distance-only screen, no "
                "angle or hydrogen-position check).")
        shown = pairs[:max_rows]
        more = f"\n…and {len(pairs) - len(shown)} more." if len(pairs) > len(shown) else ""
        return _ok(head + "\n" + "\n".join(shown) + more,
                   {"cutoff": cutoff, "hbonds": len(rows), "summary": head,
                    "truncated": len(pairs) > len(shown)})
    except Exception as e:
        return _fail(f"Error detecting hydrogen bonds: {e}")

def tool_nearby_residues(
    selection: str,
    cutoff: float = 5.0,
    max_rows: int = 100
) -> ToolResult:
    """Find and summarize residues near an MDAnalysis selection."""
    u = get_universe()
    if not u:
        return _no_universe("finding nearby residues")

    selection = _clean_mda_selection(selection)
    cutoff = _safe_float(cutoff, 5.0)

    if _selection_missing(selection):
        return _fail(
            "To find nearby residues, specify a ligand, residue, atom, or "
            "MDAnalysis selection. For example: find residues within 5 Å "
            "of resname DCK."
        )

    try:
        df = nearby_residues_from_universe(
            u,
            target_selection=selection,
            radius=cutoff,
        )

        if max_rows and len(df) > _safe_int(max_rows, 100):
            df = df.head(_safe_int(max_rows, 100))

        text = _format_nearby_residue_summary(df, selection, cutoff)
        if _df_failed(df):
            return _fail(text)
        residues = sorted({f"{r.get('resname', '')}{r.get('resid', '')}:"
                           f"{r.get('chain_or_segment', '')}"
                           for r in df.to_dict(orient="records")}) if _df_rows(df) else []
        return _ok(text, {"selection": selection, "cutoff": cutoff, "residues": residues})
    except Exception as e:
        # The model passes residue specs here ("A/HIS87", "A/87") that are not
        # MDAnalysis syntax; find_contacts' parser reads those, so answer with it
        # rather than fail twice and leave the model to make residues up.
        if active_structure() and re.search(r"\d", selection) and not re.search(
                r"\b(resid|resname|segid|name|and|or|around)\b", selection):
            alt = tool_find_contacts(selection, radius=cutoff)
            if alt.ok:
                return alt
        return _fail(f"Error finding nearby residues: {e}")


def _mda_measurement(text: str, kind: str, selections: list) -> ToolResult:
    """
    Wrap analysis_tools' angle/dihedral line ("... = 109.47° using atom
    counts ..." or "<Kind> failed: ...") as a result with the value in data.
    """
    text = str(text)
    m = re.search(r"=\s*(-?\d+(?:\.\d+)?)°", text)
    if text.lower().startswith(f"{kind} failed") or not m:
        return _fail(text)
    return _ok(text, {"selections": selections, kind: float(m.group(1))})


def tool_measure_mda_angle(sel1: str, sel2: str, sel3: str) -> ToolResult:
    """Measure an angle between three MDAnalysis atom selections."""
    u = get_universe()
    if not u:
        return _no_universe("measuring an angle")

    selections = [
        _clean_mda_selection(sel1),
        _clean_mda_selection(sel2),
        _clean_mda_selection(sel3),
    ]

    if any(_selection_missing(sel) for sel in selections):
        return _fail(
            "To calculate an angle, specify three atoms or atom selections. "
            "For example: calculate the angle between the CA atoms of "
            "residues 50, 51, and 52 in chain A."
        )

    generic = {"protein", "ligand", "nonstandard", "non-standard", "chain", "chains"}
    if any(sel.lower() in generic for sel in selections):
        return _fail(
            "An angle requires three specific atom selections rather than a "
            "whole protein, chain, or ligand."
        )

    try:
        result = measure_angle_from_universe(
            u,
            sel1=selections[0],
            sel2=selections[1],
            sel3=selections[2],
        )
        return _mda_measurement(result, "angle", selections)
    except Exception as e:
        return _fail(f"Error measuring angle: {e}")


def tool_measure_mda_dihedral(sel1: str, sel2: str, sel3: str, sel4: str) -> ToolResult:
    """Measure a dihedral angle between four MDAnalysis atom selections."""
    u = get_universe()
    if not u:
        return _no_universe("measuring a dihedral")

    selections = [
        _clean_mda_selection(sel1),
        _clean_mda_selection(sel2),
        _clean_mda_selection(sel3),
        _clean_mda_selection(sel4),
    ]

    if any(_selection_missing(sel) for sel in selections):
        return _fail(
            "To calculate a dihedral, specify four atoms or atom selections. "
            "For example: use the N, CA, C, and N atoms across two adjacent "
            "residues in chain A."
        )

    generic = {"protein", "ligand", "nonstandard", "non-standard", "chain", "chains"}
    if any(sel.lower() in generic for sel in selections):
        return _fail(
            "A dihedral requires four specific atom selections rather than a "
            "whole protein, chain, or ligand."
        )

    try:
        result = measure_dihedral_from_universe(
            u,
            sel1=selections[0],
            sel2=selections[1],
            sel3=selections[2],
            sel4=selections[3],
        )
        return _mda_measurement(result, "dihedral", selections)
    except Exception as e:
        return _fail(f"Error measuring dihedral: {e}")


__all__ = [n for n in list(globals()) if not n.startswith("__")]
