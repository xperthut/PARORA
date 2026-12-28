# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Anti-hallucination and ambiguity checks, deterministic fast-path workflows.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.context import *  # noqa: F401,F403


# Lines a local model sometimes appends that describe its own tool use rather
# than answer the user, e.g. "No further tools are needed based on the current
# request."
_META_LINE = re.compile(
    r"^\s*(\(?\s*)?(no (further|additional|more|other) (tool|function)s?( calls?)? (are |is )?"
    r"(needed|required|necessary)|i (will|do) not (need to )?call (any )?(more |further )?tools?|"
    r"tool execution is complete)\b.*$",
    re.IGNORECASE)


# "Other chains/structures available for this protein", "I mean the protein, not
# the scene" — questions about the protein across the PDB, not the loaded file.
PROTEIN_LEVEL_RE = re.compile(
    r"\b(other|more|all|available|different|additional)\s+(\w+\s+)?"
    r"(chains?|structures?|entries|pdbs?|depositions?|models?)\b"
    r"|\bthe protein,?\s+not\b|\bnot\s+(just\s+)?(what|which|the one)?.{0,20}\b(current\s+)?scene\b"
    r"|\bbeyond\s+(the\s+)?(current\s+|loaded\s+)?(scene|file|structure)\b")


# Identifiers and measurements a reply can state. A 4-character token starting
# with a digit is a PDB id only if it has a letter and is not an ordinal ("20th").
_PDB_TOKEN = re.compile(r"\b[1-9][A-Za-z0-9]{3}\b")
_UNIPROT_TOKEN = re.compile(
    r"\b(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")
_DECIMAL = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")


def _unsupported_facts(reply: str, evidence: str) -> list:
    """
    PDB ids, UniProt accessions and decimal numbers in a reply that the
    evidence never mentions. A number counts as supported when some number in
    the evidence rounds to it at the reply's precision (2.9 for 2.93).
    """
    ev_upper = evidence.upper()
    bad = []
    for tok in sorted(set(_PDB_TOKEN.findall(reply))):
        if not re.search(r"[A-Za-z]", tok) or re.fullmatch(r"\d+(st|nd|rd|th|aa|kd|mer)", tok, re.I):
            continue
        if tok.upper() not in ev_upper:
            bad.append(tok)
    for acc in sorted(set(_UNIPROT_TOKEN.findall(reply))):
        if acc not in ev_upper:
            bad.append(acc)
    ev_nums = {float(x) for x in _DECIMAL.findall(evidence)}
    for num in sorted(set(_DECIMAL.findall(reply))):
        places, value = len(num.split(".")[1]), float(num)
        if not any(abs(round(e, places) - value) < 1e-9 for e in ev_nums):
            bad.append(num)
    # Named residues ("GLN86", "Asp 88"): after two failed nearby_residues
    # calls qwen2.5:7b answered "near HIS 87: GLN86, ASP88" — neither is in
    # 4HHB at those positions. Name and number must appear together somewhere.
    ev_res = {(r.upper(), n) for r, n in _RESIDUE_TOKEN.findall(evidence)}
    for r, n in sorted(set(_RESIDUE_TOKEN.findall(reply))):
        if (r.upper(), n) not in ev_res and f"{r.upper()}{n}" not in bad:
            bad.append(f"{r.upper()}{n}")
    return bad


_RESIDUE_TOKEN = re.compile(
    r"\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|"
    r"TYR|VAL)\s?-?(\d{1,5})\b", re.IGNORECASE)


# Tools whose string arguments are identifiers or free text, not residue
# selections — PDB ids, accessions, file names, the question itself.
NUMBER_GATE_EXEMPT = {
    "ask_user", "recall", "list_more_tools", "fetch_structure", "add_structure",
    "replace_scene", "load_protein",
    "find_protein", "protein_structures", "protein_function", "load_local",
    "remove_structure", "render_image", "save_structure", "set_background",
    "download_foldseek_database", "find_structural_neighbors", "superpose_structures",
    "clear_superposition", "describe_structure", "list_structures", "clear_scene",
    "prepare_structure", "inspect_preparation", "orient_membrane", "build_membrane",
    "membrane_status", "clear_labels", "list_labels", "describe_fold", "undo_last",
    # Scene bookkeeping: a structure label, a visibility flag, a line kind.
    "set_active_structure", "show_structure", "clear_measurements",
    "cancel_membrane_build",
    # Simulation setup: component codes (08Q, 1PE) and physical settings, no
    # residue selections.
    "parameterize_ligand", "setup_amber", "setup_gromacs", "setup_rosetta_docking",
    "setup_qm", "setup_oniom",
    # Jobs (S13): job ids and run settings, no residue selections.
    "run_simulation", "job_status", "cancel_job", "analyze_trajectory",
    # S14: a SMILES is numbers and brackets, a sequence is letters, a
    # literature query is free text, and a conservation run takes a chain.
    # compute_ddg is deliberately NOT here — its residue number is exactly
    # what the gate is for.
    "dock_ligand", "predict_structure", "search_literature", "score_conservation",
    # T1/D1: a chain, a count and an RSA cut-off — no residue selection, and
    # the positions it reports are the ones it measured, not ones it was given.
    "find_buried_residues",
    # S15: a recipe's name, phrase and description are free text.
    "save_recipe",
}

# Arguments that are free text or styling, never residue numbers.
NUMBER_GATE_FREE_ARGS = {"color", "text", "name", "style", "rep_type", "filename",
                         "quality", "operator", "profile", "types", "where",
                         "mutant", "wildtype", "kind", "altloc"}


_VIEWER_VERBS = re.compile(r"\b(colou?r|show|hide|select|highlight|label|zoom|remove|delete|"
                           r"superpose|align|measure|display|render|make|turn|set)\b")


def _ambiguity_question(prompt: str) -> str:
    """
    Ask up front about requests known to split between two readings.

    Deliberately narrow: only patterns the model has been seen to guess on.
    Everything else is left to the model, which has `ask_user` and a rule for
    it. Returns the question text for the chat, or "" to carry on.
    """
    p = prompt.lower()
    entry, focus = active_structure(), state.get("focus")

    # "Other chains / chains available" with a protein in focus and a file
    # loaded: the chains inside that file, or the protein's other PDB entries?
    # Both readings are common, and they need different tools.
    if (entry and focus and re.search(r"\bchains?\b", p)
            and re.search(r"\b(other|more|available|else|rest|remaining|additional)\b", p)
            and not _VIEWER_VERBS.search(p)
            and not re.search(r"\b(scene|loaded|viewer|this file|this entry|this structure|"
                              r"screen|displayed|visible|shown)\b", p)
            and not re.search(r"\b(pdb|entries|entry|structures|depositions?|database)\b", p)
            and not any(s["pdb_id"].lower() in p for s in structures())):
        who = focus.get("gene") or focus["protein_name"]
        base = focus["accession"]
        chains = chain_molecules(entry)
        others = [c for c in chains if not any(a.split("-")[0] == base for a in c["uniprot"])]
        inside = (", ".join(f"{c['chain']} = {c['molecule'] or 'unnamed'}" for c in others)
                  if others else f"it holds only {who}")
        opts = [
            {"label": f"The other chains inside the loaded file {entry['pdb_id']} ({inside})",
             "meaning": f"list every chain inside the loaded structure {entry['pdb_id']} and "
                        f"which molecule each one is (answer from the scene chain list)"},
            {"label": f"Other PDB structures of {who} — different entries and regions of the protein",
             "meaning": f"list the other PDB structures of {who} (UniProt {base}) beyond "
                        f"{entry['pdb_id']}, grouped by sequence region — call protein_structures"},
            {"label": f"Molecules {who} is bound to across its PDB structures",
             "meaning": f"list the partner molecules (other chains) {who} is bound to across "
                        f"its PDB structures — call protein_structures and report the "
                        f"'bound to' partners"},
        ]
        ask_clarification(
            f"By “other chains”, do you mean inside the loaded {entry['pdb_id']}, "
            f"or across other structures of {who}?", opts, prompt)
        return clarification_text()

    # "Compare it" / "what is the RMSD" with nothing to compare against: the
    # model superposed a structure onto itself and reported an RMSD of 0.0.
    names_target = (any(t for t in _PDB_TOKEN.findall(prompt) if re.search(r"[A-Za-z]", t))
                    or re.search(r"\b(with|to|against|and|onto|vs\.?|versus)\s+\w", p))
    # An RMSD of a simulation (S13) is over its own frames: nothing to pick.
    about_md = re.search(r"\b(simulat\w*|md|trajector\w*|jobs?|dynamics|frames?)\b", p)
    if (entry and len(structures()) < 2 and not names_target and not about_md
            and re.search(r"\b(compare|comparison|superpos|superimpos|align|overlay|rmsd)", p)):
        opts = []
        prof = state.get("protein_profile")
        if focus and prof and prof.get("accession") == focus.get("accession"):
            loaded = {s["pdb_id"] for s in structures()}
            cands = [r for r in pacc.rank_structures(pacc.filter_structures(
                prof["structures"], loadable_only=True)) if r["pdb_id"] not in loaded][:3]
            who = focus.get("gene") or focus["protein_name"]
            for r in cands:
                res = f", {r['resolution']:.2f} Å" if r["resolution"] is not None else ""
                opts.append({
                    "label": f"{r['pdb_id']} — another {who} structure ({r['method']}{res}, "
                             f"residues {r['start']}-{r['end']})",
                    "meaning": f"load {r['pdb_id']} and superpose it onto {entry['pdb_id']}, "
                               f"then report the RMSD"})
        ask_clarification(
            f"Only {entry['pdb_id']} is loaded — compare it with which structure? "
            + ("Pick one, or type a PDB ID." if opts else "Type a PDB ID or a protein name."),
            opts, prompt)
        return clarification_text()
    return ""


# The Scene block is prompt context; a repair turn once pasted it into the reply.
_SCENE_ECHO = re.compile(r"^\s*(Scene — current structure|Remembered results of earlier "
                         r"requests|Plan progress:|Tool results:)")


def _clean_reply(text: str) -> str:
    """Drop tool-use meta remarks, and prompt blocks echoed back, from a final reply."""
    paras = [p for p in re.split(r"\n\s*\n", text) if not _SCENE_ECHO.match(p)]
    kept = [ln for ln in "\n\n".join(paras).splitlines() if not _META_LINE.match(ln)]
    return "\n".join(kept).strip()


def _tc_args(tc: dict) -> dict:
    """
    Safely extract tool-call arguments as a dict regardless of whether they're a str or dict.

    Null values are dropped: qwen2.5:7b sends "chain": null for "which salt
    bridges stabilize this protein", and a.get("chain", "") then passes None
    through, so detect_salt_bridges searched a chain literally named "None"
    and reported hemoglobin as having no salt bridges.
    """
    raw = tc.get("function", {}).get("arguments", {})
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return {}
    if not isinstance(raw, dict):
        return {}
    # In place, so the tool_calls echoed back into the history match what ran.
    for k in [k for k, v in raw.items() if v is None]:
        del raw[k]
    return raw


def _calls_from_text(content: str) -> list:
    """
    Tool calls the model wrote into its text instead of the tool_calls field.

    qwen2.5:14b on Ollama 0.40.22's CUDA build (RTX 5070 Ti) answered
    "net charge 0" with the content 'CallCheck\\n{"name": "parameterize_ligand",
    "arguments": {...}}\\nCallCheck' and no tool call, so nothing ran and the
    plan ended (eval plan-resume-after-question, 3 of 4 PC runs). Only a reply
    that is nothing but such calls counts: every object must name a real tool,
    and what is left around them must be a few stray tokens, not prose — a
    reply that explains a call in words stays a reply.
    """
    if not content or '"name"' not in content:
        return []
    dec, calls, spans, i = json.JSONDecoder(), [], [], 0
    while (i := content.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(content, i)
        except ValueError:
            i += 1
            continue
        if not (isinstance(obj, dict) and obj.get("name") in TOOL_DISPATCH):
            return []
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return []
        if not isinstance(args, dict):
            return []
        calls.append({"function": {"name": obj["name"], "arguments": args}})
        spans.append((i, end))
        i = end
    rest = content
    for a, b in reversed(spans):
        rest = rest[:a] + " " + rest[b:]
    rest = re.sub(r"</?tool_call>|```(?:json)?", " ", rest)
    if not calls or len(rest.split()) > 4 or len(rest.strip()) > 40:
        return []
    return calls


# ============================================================
# Deterministic workflow pre-router
# ============================================================
#
# Returns:
#   - str: workflow was recognized and completed/failed deterministically
#   - None: prompt was not recognized; continue through the existing agent
#
# This function is intentionally narrow so unrelated PARORA functions
# continue through the original LLM/tool-calling pathway unchanged.
def handle_deterministic_workflow(user_prompt):
    import re

    prompt = str(user_prompt or "").strip()
    prompt_lower = prompt.lower()

    if not prompt:
        return None

    # Workflow 1 (load structure -> summarize chains -> visualize one
    # chain) used to live here as hard-coded regex + a tool_show
    # compatibility shim (P4 in todo.txt). Retired: with the workflow
    # disabled, qwen2.5:7b + the full tool schema list correctly sequences
    # fetch_structure -> summarize_chains -> show on its own, and even
    # handles a nonexistent chain better than the old code did (says so,
    # instead of calling tool_show blindly with no such check) — verified
    # against real Ollama before removal.

    # --------------------------------------------------------
    # Workflow 2:
    # Validate CA atoms -> highlight -> measure angle
    # --------------------------------------------------------
    #
    # Example:
    # Highlight the CA atoms of residues 50, 51, and 52 in
    # chain A and measure the angle they form.
    asks_for_angle = (
        "angle" in prompt_lower
        and "dihedral" not in prompt_lower
    )

    asks_for_ca_atoms = bool(
        re.search(
            r"\bca\b|\bc[-\s]?alpha\b|\balpha carbon",
            prompt_lower,
        )
    )

    asks_for_highlight = any(
        word in prompt_lower
        for word in (
            "highlight",
            "show",
            "display",
            "select",
            "visualize",
        )
    )

    if asks_for_angle and asks_for_ca_atoms and asks_for_highlight:
        angle_chain_match = re.search(
            r"\bchain\s+([A-Za-z0-9]+)\b",
            prompt,
            flags=re.IGNORECASE,
        )

        residue_section = re.search(
            r"\bresidues?\s+(.+?)(?:\s+in\s+chain\b|\s+of\s+chain\b|$)",
            prompt,
            flags=re.IGNORECASE,
        )

        if not angle_chain_match:
            return (
                "Please specify the chain for the angle workflow, "
                "for example: chain A."
            )

        # Restrict number extraction to the residue portion when possible,
        # preventing a PDB identifier or distance value from being mistaken
        # for a residue number.
        number_source = (
            residue_section.group(1)
            if residue_section
            else prompt
        )

        residue_numbers = re.findall(
            r"\b\d+\b",
            number_source,
        )

        if len(residue_numbers) != 3:
            return (
                "Please provide exactly three residue numbers for the "
                "CA-angle workflow."
            )

        chain = angle_chain_match.group(1).upper()
        r1, r2, r3 = residue_numbers

        try:
            universe = get_universe()
        except Exception as exc:
            return (
                "PARORA could not access the currently loaded structure: "
                f"{type(exc).__name__}: {exc}"
            )

        if universe is None:
            return (
                "Load a protein structure before highlighting atoms "
                "or measuring an angle."
            )

        # PDB files may expose chain labels through either segid
        # or chainID in MDAnalysis. Resolve the valid form from the
        # currently loaded structure before building atom selections.
        chain_selector = None

        for candidate in (
            f"segid {chain}",
            f"chainID {chain}",
        ):
            try:
                candidate_atoms = universe.select_atoms(candidate)
            except Exception:
                continue

            if len(candidate_atoms) > 0:
                chain_selector = candidate
                break

        if chain_selector is None:
            available_segids = sorted(
                {
                    str(value).strip()
                    for value in getattr(universe.atoms, "segids", [])
                    if str(value).strip()
                }
            )

            available_chainids = sorted(
                {
                    str(value).strip()
                    for value in getattr(universe.atoms, "chainIDs", [])
                    if str(value).strip()
                }
            )

            return (
                f"Chain {chain} was not found in the currently loaded structure. "
                f"Available segids: {available_segids or 'none'}; "
                f"available chainIDs: {available_chainids or 'none'}."
            )

        atom_selections = [
            f"{chain_selector} and resid {r1} and name CA",
            f"{chain_selector} and resid {r2} and name CA",
            f"{chain_selector} and resid {r3} and name CA",
        ]

        validation_errors = []

        for resid, selection in zip(
            (r1, r2, r3),
            atom_selections,
        ):
            try:
                atoms = universe.select_atoms(selection)
            except Exception as exc:
                validation_errors.append(
                    f"residue {resid}: selection error "
                    f"({type(exc).__name__}: {exc})"
                )
                continue

            if len(atoms) == 0:
                validation_errors.append(
                    f"residue {resid}: no CA atom found in chain {chain}"
                )
            elif len(atoms) > 1:
                validation_errors.append(
                    f"residue {resid}: matched {len(atoms)} CA atoms "
                    f"in chain {chain}"
                )

        if validation_errors:
            return (
                "The requested angle could not be measured because "
                "the atom selections were not valid:\n- "
                + "\n- ".join(validation_errors)
            )

        highlight_expression = (
            f"{chain_selector} and "
            f"(resid {r1} or resid {r2} or resid {r3}) "
            f"and name CA"
        )

        selection_name = (
            f"angle_ca_{chain}_{r1}_{r2}_{r3}"
        )

        # Change the viewer only after all three atoms pass validation.
        try:
            highlight_result = tool_select(
                name=selection_name,
                expression=highlight_expression,
            )
        except Exception as exc:
            return (
                "The atoms were validated, but the viewer highlight failed: "
                f"{type(exc).__name__}: {exc}"
            )

        try:
            angle_result = tool_measure_angle(
                atom_selections[0],
                atom_selections[1],
                atom_selections[2],
            )
        except Exception as exc:
            return (
                f"{highlight_result}\n\n"
                f"The atoms were highlighted, but angle measurement failed: "
                f"{type(exc).__name__}: {exc}"
            )

        return (
            f"{highlight_result}\n\n"
            f"{angle_result}"
        )

    # Prompt did not match a deterministic workflow.
    # Preserve the existing PARORA agent behavior.
    return None


__all__ = [n for n in list(globals()) if not n.startswith("__")]
