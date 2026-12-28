# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Scene/history blocks for the model, S5 working memory and recall.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.routing import *  # noqa: F401,F403


def _state_block() -> str:
    """
    The live scene, as a block for the newest user message.

    This used to be the opening sentence of the system prompt, rebuilt every
    turn. That made the first bytes of the prompt change whenever a tool
    loaded a structure or added a selection, and llama.cpp only reuses the KV
    cache for the longest *common prefix* — so each turn re-processed the whole
    ~8,000-token preamble of tool schemas and rules from scratch. Keeping the
    system message byte-identical and putting the volatile part last means the
    preamble is prefilled once and reused for every later turn, and across
    chat messages too.
    """
    pdb = state.pdb_id or "none"
    sels = ", ".join(state.selections.keys()) or "none"
    loaded = ", ".join(s["pdb_id"] for s in structures()) or "none"
    fits = "; ".join(f"{s['pdb_id']} superposed on {s.get('fit_reference', '?')}"
                     for s in structures() if s["matrix"]) or "none"
    focus = focus_line()

    # Spelled out layer-by-layer, not just a count — a count told the model
    # nothing to answer "are you showing all the chains?" or "why only chain
    # B?" with, so it improvised an answer instead. This is the actual,
    # complete list of what the viewer draws; nothing outside it is visible.
    rep_desc = "; ".join(
        f"{r['type']} on '{r['selection']}' ({r.get('color', 'element')})"
        for r in state.representations
    ) or "none"

    label_desc = "; ".join(
        f"'{a['text']}' on {a.get('desc') or a.get('target') or '?'}"
        for a in state.annotations
    ) or "none"

    # run_agent sends only trimmed history, so a bare "download it" / "search
    # online" reply would otherwise arrive with nothing to answer.
    pending = state.get("foldseek_pending")
    pending_line = (
        f" Pending question to the user: structural similarity search for {pending} "
        "needs a choice — search online (uploads the structure to search.foldseek.com) "
        "or download the local Foldseek database. If this message answers it: online → "
        "find_structural_neighbors(where='online'); download → download_foldseek_database."
        if pending else "")
    # Chain identities of every loaded file. Every chain of a loaded file is in
    # the scene — "which chain is loaded" was otherwise answered "chain A" by
    # guesswork, for a file whose chain A was a different protein.
    acc = (state.focus or {}).get("accession", "")
    chain_desc = " ".join(x for x in (chain_map_line(s, acc, show_drawn=True)
                                      for s in structures()) if x)
    memory = _memory_block()
    return (
        f"Scene — current structure: {pdb}. Structures in the scene: [{loaded}]. "
        + (f"Every chain of each loaded file is in the scene: {chain_desc}. " if chain_desc else "")
        + f"Named selections: [{sels}]. "
        f"Representations currently drawn (this is everything the viewer shows, nothing "
        f"else is visible): [{rep_desc}]. "
        f"Text labels currently pinned: [{label_desc}]. "
        f"Superpositions: [{fits}]." + (f" {focus}" if focus else "") + pending_line
        + (f"\n{memory}" if memory else ""))


HISTORY_TURNS = 6          # chat messages (user + assistant) carried into a request
HISTORY_CHARS = 500        # per message; long tool dumps are trimmed


def _history_block() -> str:
    """
    The last few chat turns, as context for the newest request.

    run_agent used to send no history at all, so a follow-up such as "I am
    talking about the protein, not the scene" arrived with nothing to correct
    — the model guessed a new question (protein_function) instead of
    answering the one it had just missed. The focus line pins the protein;
    this carries what was actually asked and answered. Kept short and in the
    volatile user message so the cached system prefix is untouched.
    """
    msgs = state.get("messages") or []
    # The chat handler appends the current prompt before calling run_agent.
    if msgs and msgs[-1].get("role") == "user":
        msgs = msgs[:-1]
    recent = msgs[-HISTORY_TURNS:]
    if not recent:
        return ""
    lines = []
    for m in recent:
        text = " ".join(str(m.get("content", "")).split())
        if len(text) > HISTORY_CHARS:
            text = text[:HISTORY_CHARS] + " … [trimmed]"
        who = "User" if m.get("role") == "user" else "You"
        lines.append(f"{who}: {text}")
    return "Earlier conversation (context only — act on the newest request):\n" + "\n".join(lines)


# ── Working memory (suggestion.txt S5) ───────────────────────────────────────
# _history_block keeps 6 trimmed messages, so "compare that to the pocket you
# found earlier" had nothing to work from once that answer scrolled out. Every
# tool call that succeeds is kept in state.facts with the call that
# produced it (provenance): the newest few ride in _state_block as one line
# each, and `recall` returns any of them in full. The history stays context
# only; facts come from here, and everything here is tool-produced.

# Topic words `recall` matches on, besides the tool name and the result text.
MEMORY_TOPICS = {
    "structure load loaded entry": {"fetch_structure", "add_structure", "load_protein",
                                    "load_local", "remove_structure", "clear_scene",
                                    "set_active_structure"},
    "chain chains residue residues composition ligand": {
        "describe_structure", "summarize_chains", "list_residues", "list_structures"},
    "selection residues near within": {"select_within", "select_by_bfactor", "nearby_residues"},
    "measurement distance angle dihedral": {
        "measure_distance", "measure_angle", "measure_dihedral", "measure_mda_distance",
        "measure_mda_angle", "measure_mda_dihedral"},
    "contact contacts near": {"find_contacts", "detect_contacts", "nearby_residues"},
    "interaction interactions bond bonds salt bridge hydrogen disulfide": {
        "find_interactions", "detect_salt_bridges", "detect_hydrogen_bonds"},
    "pocket pockets cavity binding site druggable": {"find_pockets"},
    "mutation mutant variant score esm": {"predict_mutation_effect"},
    "conservation conserved variable grade homolog": {"score_conservation"},
    "docking docked pose vina score ligand": {"dock_ligand"},
    "prediction predicted model esmfold plddt sequence": {"predict_structure"},
    "ddg stability destabilizing foldx rosetta": {"compute_ddg"},
    "core buried burial interior packed accessibility rsa": {"find_buried_residues"},
    "literature paper papers pmid citation reference published": {"search_literature"},
    "protein function uniprot structures": {"find_protein", "protein_structures",
                                            "protein_function"},
    "fold topology neighbour neighbor foldseek similar": {"describe_fold",
                                                          "find_structural_neighbors"},
    "superposition rmsd alignment compare": {"superpose_structures", "align_structures"},
    "bfactor b-factor flexibility": {"bfactor_summary", "select_by_bfactor"},
    "preparation prepared simulation amber gromacs rosetta qm oniom ligand parameters": {
        "inspect_preparation", "prepare_structure", "parameterize_ligand", "setup_amber",
        "setup_gromacs", "setup_rosetta_docking", "setup_qm", "setup_oniom"},
    "membrane": {"orient_membrane", "build_membrane", "membrane_status",
                 "cancel_membrane_build"},
    "job jobs run md trajectory minimization rmsd rmsf stayed": {
        "run_simulation", "analyze_trajectory"},
    "image render figure": {"render_image"},
    "file files saved written": {"save_structure", "remove_solvent"},
}

# Calls whose outcome is the live scene, which _state_block already spells out,
# or that only ask/list: remembering them would bury the results among clicks.
MEMORY_SKIP = {"ask_user", "recall", "list_more_tools", "select", "highlight", "show",
               "show_all", "hide", "hide_all", "color", "set_transparency", "zoom", "set_background",
               "add_label", "clear_labels", "list_labels", "clear_superposition",
               "download_foldseek_database", "undo_last", "job_status", "cancel_job",
               "run_recipe",
               # Scene bookkeeping the Scene block already spells out.
               "set_active_structure", "show_structure", "clear_measurements"}

MEMORY_LINES = 12          # remembered results shown in the Scene block
MEMORY_LINE_CHARS = 220    # per line; `recall` has the rest
_RECALL_STOP = {"the", "a", "an", "of", "you", "i", "we", "that", "this", "it", "earlier",
                "before", "found", "find", "result", "results", "what", "was", "were",
                "my", "your", "last", "previous", "first", "about", "from", "for", "on",
                "in", "and", "to", "did", "do"}


def _topics_of(tool: str) -> list:
    return [w for words, tools in MEMORY_TOPICS.items() if tool in tools
            for w in words.split()]


def _remember(name: str, args: dict, result: ToolResult) -> None:
    """Keep one successful tool call and its result as a fact (S5)."""
    if not result.ok or name in MEMORY_SKIP or result.data.get("needs_user_choice"):
        return
    facts = state.setdefault("facts", [])
    facts.append({
        "id": f"F{len(facts) + 1}",
        "request": state.get("request_no", 0),
        "prompt": state.get("current_request", ""),
        "tool": name,
        "args": json.loads(json.dumps(args, default=str)),
        "structure": state.pdb_id or "",
        "summary": result.summary[:4000],
        "data": json.loads(json.dumps(result.data, default=str)),
        "files": list(result.files),
    })


def _fact_call(f: dict) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in f["args"].items())
    return f"{f['tool']}({args})" + (f" on {f['structure']}" if f["structure"] else "")


def _fact_gist(f: dict) -> str:
    """One line of what a remembered call found."""
    text = f["data"].get("summary") if isinstance(f["data"].get("summary"), str) else ""
    if not text:
        text = " ".join(ln.strip() for ln in f["summary"].splitlines()[:3] if ln.strip())
    text = " ".join(text.split())
    if f["files"]:
        text += " Files: " + ", ".join(Path(p).name for p in f["files"][:3])
    return text if len(text) <= MEMORY_LINE_CHARS else text[:MEMORY_LINE_CHARS] + " …"


def _memory_block() -> str:
    """
    Results of earlier requests, one line each, for the Scene block. This
    request's own calls are left out — their full results are in the turn.
    """
    now = state.get("request_no", 0)
    old = [f for f in state.get("facts", []) if f["request"] < now]
    if not old:
        return ""
    loaded = {s["pdb_id"] for s in structures()}
    shown = old[-MEMORY_LINES:]
    lines = [f"{f['id']} (request {f['request']}) {_fact_call(f)}"
             + (" [structure no longer loaded]" if f["structure"] and f["structure"] not in loaded
                else "")
             + f" → {_fact_gist(f)}" for f in shown]
    more = (f" {len(old) - len(shown)} older result(s) not listed — `recall` finds them."
            if len(old) > len(shown) else "")
    return ("Remembered results of earlier requests (tool output, with the call that "
            "produced it; `recall` gives the full result):" + more + "\n" + "\n".join(lines))


def request_files(request_no=None, limit: int = 12) -> list:
    """
    Files this session wrote, newest first, as (path, tool) pairs.

    The panels each had their own download button; a request answered in the
    chat wrote the same files and said only where they were on disk, which is
    no use to a browser on another machine. Every write is already recorded
    as a fact with its ToolResult.files, so the front ends read them from
    here rather than each guessing at output directories.

    Args:
        request_no: Only files written by that request. None for the session.
        limit     : Most pairs to return.

    Returns:
        [(path, tool), ...] for files that still exist, newest first.
    """
    out, seen = [], set()
    for f in reversed(state.get("facts", [])):
        if request_no is not None and f["request"] != request_no:
            continue
        for path in f.get("files", []):
            try:
                if not path or path in seen or not Path(path).is_file():
                    continue
            except OSError:
                continue
            seen.add(path)
            out.append((path, f["tool"]))
            if len(out) >= limit:
                return out
    return out


def tool_recall(topic: str = "", limit: int = 5) -> ToolResult:
    """
    Earlier tool results matching `topic` — a fact id ('F3'), a tool name, a
    topic word ('pocket', 'distance', 'salt bridge', 'file'), a PDB id or a
    residue — newest first, in full.
    """
    facts = state.get("facts", [])
    if not facts:
        return _ok("Nothing is remembered yet — no tool has produced a result in this "
                   "session.", {"facts": []})
    words = [w for w in re.findall(r"[a-z0-9]+", (topic or "").lower()) if w not in _RECALL_STOP]
    ranked = []
    for i, f in enumerate(facts):
        tags = set(_topics_of(f["tool"])) | set(f["tool"].split("_"))
        hay = " ".join([f["id"], f["tool"], f["structure"], json.dumps(f["args"]),
                        f["summary"][:3000], " ".join(f["files"])]).lower()
        if words and f["id"].lower() in words:
            score = 100
        else:
            score = sum(3 if (w in tags or w.rstrip("s") in tags) else
                        1 if (w in hay or w.rstrip("s") in hay) else 0 for w in words)
        if score or not words:
            ranked.append((score, i, f))
    if not ranked:
        known = sorted({f["tool"] for f in facts})
        return _ok(f"No remembered result matches '{topic}'. Remembered tool results: "
                   + ", ".join(known) + ". Run the tool again if it is needed.",
                   {"facts": [], "topic": topic})
    try:
        limit = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        limit = 5
    picked = [f for _, _, f in sorted(ranked, key=lambda x: (-x[0], -x[1]))[:limit]]
    out = []
    for f in picked:
        body = f["summary"] if len(f["summary"]) <= 1500 else f["summary"][:1500] + " …"
        asked = f" (\"{f['prompt'][:120]}\")" if f["prompt"] else ""
        out.append(f"{f['id']} — request {f['request']}{asked}: {_fact_call(f)}\n{body}"
                   + (f"\nFiles: {', '.join(f['files'])}" if f["files"] else ""))
    return _ok(f"{len(picked)} remembered result(s) for '{topic or 'everything'}':\n\n"
               + "\n\n".join(out),
               {"facts": [{k: f[k] for k in ("id", "request", "tool", "args", "structure",
                                             "data", "files")} for f in picked],
                "topic": topic})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
