# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S10 tool retrieval: TOOL_GROUPS, ranking, offered tools, list_more_tools.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.prompt import *  # noqa: F401,F403


# ═══════════════════════════════════════════════════════════════════════════════
# Tool routing
# ═══════════════════════════════════════════════════════════════════════════════
# All 38 schemas are ~6,300 tokens, and they were sent on every call of every
# turn. Almost none are relevant to any one message: "color chain A red" does
# not need the membrane builder or the QM tools described to it. Sending the
# core set plus whichever groups the message actually touches cuts the prefix
# by roughly two thirds, and a smaller menu also makes a 3B model pick better.
#
# Routing is deliberately generous — it is far worse to withhold the one tool
# the user needed than to send a few extra. When nothing matches, when the
# routed set would be most of the list anyway, or when the model comes back
# empty-handed on the first turn, the full list is used instead.

TOOL_GROUPS = {
    "lookup":   (r"protein|uniprot|gene|structures for|structures of|entries|"
                 r"depositions|search|look up|homolog|species|isoform|function|\brole\b|"
                 r"what does .{0,40}\bdo\b|what (it|they) does?\b|"
                 r"what (is|are) (it|this|that|they)( \w+){0,2} for\b",
                 {"find_protein", "protein_structures", "load_protein", "protein_function"}),
    "load":     (r"\bload|fetch|download|open|add\b|remove structure|unload|clear|reset|"
                 r"start over|upload|local file",
                 {"fetch_structure", "load_local", "add_structure", "remove_structure",
                  "clear_scene", "load_protein", "set_active_structure",
                  "show_structure"}),
    "style":    (r"show|display|hide|colou?r|transparen|opacit|cartoon|surface|"
                 r"ribbon|spacefill|licorice|ball|stick|backbone|highlight|select|"
                 r"zoom|background|render|image|figure|picture|png|ray ?trace|style",
                 {"select", "select_within", "select_by_bfactor", "show", "hide",
                  "hide_all", "show_all", "color", "set_transparency", "highlight",
                  "zoom", "set_background", "render_image", "show_structure",
                  "clear_measurements"}),
    "measure":  (r"distance|how far|angle|dihedral|torsion|contact|near|within|"
                 r"\bclose to\b|measure|segid|resid",
                 {"measure_distance", "measure_angle", "measure_dihedral",
                  "find_contacts", "measure_mda_distance", "measure_mda_angle",
                  "measure_mda_dihedral", "select_within", "nearby_residues",
                  "clear_measurements"}),
    "interact": (r"interact|hydrogen bond|h-?bond|salt bridge|disulfide|"
                 r"pi-?stack|hydrophobic|binding site|active site|pocket",
                 {"find_interactions", "highlight", "find_contacts",
                  "detect_salt_bridges", "detect_hydrogen_bonds", "detect_contacts",
                  "clear_measurements"}),
    "pocket":   (r"pocket|cavit|cleft|groove|druggab|binding site|where .*\bbind|"
                 r"fpocket",
                 {"find_pockets", "highlight"}),
    "conserve": (r"conserv|invariant|variable|consurf|evolutionar|across species|"
                 r"between species|under selection|homolog|\bmsa\b|alignment depth",
                 {"score_conservation", "highlight"}),
    "dock":     (r"\bdock|vina|autodock|\bpose|would .{0,20}\bbind\b|could .{0,20}\bbind\b|"
                 r"fit(s)? (in|into) the (pocket|site)|virtual screen",
                 {"dock_ligand", "find_pockets", "setup_rosetta_docking"}),
    "predict":  (r"predict (the )?structure|esmfold|alphafold|fold (this|my) (sequence|"
                 r"protein)|from (the )?sequence|no (pdb|structure|entry)|designed protein|"
                 r"\bconstruct\b",
                 {"predict_structure", "load_protein", "protein_structures"}),
    "stability": (r"\bdd?g\b|ΔΔ?g|free energy|stabili[sz]|destabili[sz]|thermostab|"
                  r"melting|unfold|foldx|cartesian_ddg|rosetta ddg",
                  {"compute_ddg", "predict_mutation_effect", "score_conservation"}),
    # T1/D1: "the core" is a burial question, and nothing answered it before
    # find_buried_residues — a core goal planned find_contacts around residue 1.
    "burial":   (r"\bcore\b|\bburied\b|\bburial\b|\binterior\b|\bpacked\b|"
                 r"solvent accessib|\brsa\b|\bexposed\b|\bsurface residues?\b",
                 {"find_buried_residues", "highlight"}),
    "literature": (r"literature|\bpapers?\b|publicat|publish|pubmed|europe pmc|\bpmid\b|"
                   r"known about|has anyone|reported|\bcitation|\breferences?\b|"
                   r"\bstud(y|ies)\b|in the field|\bdoi\b",
                   {"search_literature"}),
    "describe": (r"describe|what is in|what.s in|composition|ligand|cofactor|"
                 r"residue|chain|how many|non-?standard|sequence|resolution|summar|"
                 r"b-?factor|flexib|mobil|rigid|disorder",
                 {"describe_structure", "list_structures", "summarize_chains",
                  "list_residues", "bfactor_summary"}),
    "prepare":  (r"prepare|clean|fix|protonat|hydrogen|altloc|missing|state|model|"
                 r"nmr|ready|amber|rosetta|simulat|solvent|water|save|write|export",
                 {"inspect_preparation", "prepare_structure", "save_structure",
                  "remove_solvent"}),
    "simulate": (r"simulat|\bmd\b|molecular dynamics|amber|tleap|prmtop|gromacs|\bmdp\b|"
                 r"rosetta|docking|\bdock\b|\bqm\b|quantum|\bdft\b|gaussian|\borca\b|psi4|"
                 r"oniom|qm/mm|force ?field|gaff|antechamber|parameteri[sz]|"
                 r"production run|equilibrat|\d+\s*ns\b|nanosecond",
                 {"parameterize_ligand", "setup_amber", "setup_gromacs",
                  "setup_rosetta_docking", "setup_qm", "setup_oniom",
                  "prepare_structure", "inspect_preparation", "run_simulation"}),
    "jobs":     (r"\bjobs?\b|minimi[sz]|relax|short md|run (a |the )?(short )?(md|simulation)|"
                 r"trajector|\bps\b|picosecond|simulation (done|finish|status|result)|"
                 r"is it (done|finished)|stay\w* (in|bound)|during (the )?(md|simulation)|"
                 r"cancel|time left|how long",
                 {"run_simulation", "job_status", "cancel_job", "analyze_trajectory"}),
    "membrane": (r"membrane|bilayer|lipid|popc|pope|cholesterol|embed|orient|opm",
                 {"orient_membrane", "build_membrane", "membrane_status",
                  "cancel_membrane_build", "add_label", "clear_labels", "list_labels"}),
    "label":    (r"label|annotat|mark\b|caption|text|name it|write\b|legend|"
                 r"\bdomain\b|\btm\b|transmembrane|extracellular|intracellular",
                 {"add_label", "clear_labels", "list_labels", "describe_structure"}),
    "fold":     (r"\bfold|topolog|secondary structure|barrel|\bcath\b|\bscop\b|"
                 r"foldseek|structural(ly)? (neighbo|homolog|similar|relative)|"
                 r"similar to|resembl|look(s)? like",
                 {"describe_fold", "find_structural_neighbors",
                  "download_foldseek_database"}),
    "mutation": (r"mutat|substitut|variant|\bmutant|tolerat|deleterious|damaging|"
                 r"pathogenic|conserv|constrain|\b[a-z]\d+[a-z]\b|"
                 r"\bto (ala|gly|val|leu|ile|pro|phe|trp|met|ser|thr|cys|tyr|asn|gln|"
                 r"asp|glu|lys|arg|his)",
                 {"predict_mutation_effect"}),
    "superpose": (r"superpose|superimpose|align|overlay|compare|rmsd|fit\b",
                  {"superpose_structures", "clear_superposition", "list_structures",
                   "add_structure", "fetch_structure", "show_structure",
                   "set_active_structure"}),
    "memory":   (r"earlier|\bbefore\b|previous|\bago\b|at the start|first time|you (found|"
                 r"measured|saved|computed|got|said)|remember|recall|\bthat (pocket|"
                 r"distance|score|file|result)",
                 {"recall"}),
    "undo":     (r"\bundo|\brevert|go back|put (it|that|them) back|the way it was|"
                 r"previous (view|scene|look)",
                 {"undo_last"}),
    "recipe":   (r"recipe|workflow|routine|protocol|\bmy (standard|usual|normal)\b|"
                 r"\bthe usual\b|\bas (usual|always)\b|standard (prep|report|analysis)|"
                 r"\breport\b|overview|assessment|\bmd prep|remember (this|that) as|"
                 r"save (this|that) as",
                 {"run_recipe", "save_recipe"}),
}

# Always offered: asking, loading, the basic view, orientation, memory, and
# the way to reach a tool retrieval did not send.
CORE_TOOLS = {"ask_user", "recall", "fetch_structure", "load_protein", "select", "show",
              "color", "highlight", "describe_structure", "list_structures", "list_more_tools"}

# S10: tools ranked per request instead of all ~66 schemas (~10k tokens) on
# every call. Score = TF-IDF over each tool's own words and the example
# prompts that use it, plus a bonus when a TOOL_GROUPS pattern hits — the
# regexes catch stems ("transparen", "simulat") word matching misses.
TOOL_TOP_K = int(os.environ.get("PARORA_TOOL_K", "10"))   # 0 = send every schema
TOOL_GROUP_BONUS = 0.3


# S15: the recipe tools arrive through the "recipe" TOOL_GROUPS regex, not the
# ranker — their documents shifted the IDF of every other tool and dropped
# run_simulation from a plan prompt's picks (plan-crambin-sim, qwen2.5:14b).
_UNRANKED = {"run_recipe", "save_recipe",
             # T1/D1, same reason: a new tool's words shift the IDF of every
             # other tool's document and re-order picks for requests that have
             # nothing to do with burial (rule 5 — model input a feature does
             # not own stays byte-identical). find_buried_residues arrives
             # through the "burial" TOOL_GROUPS regex instead, and the research
             # drafter is given it by name (_tool_catalog(burial=True)).
             "find_buried_residues"}


@functools.lru_cache(maxsize=1)
def _tool_ranker() -> DocRanker:
    docs = []
    for t in TOOLS:
        fn = t["function"]
        if fn["name"] in _UNRANKED:
            continue
        params = fn.get("parameters", {}).get("properties", {})
        docs.append((fn["name"], fn["name"]))
        docs.append((fn["name"], " ".join(
            [fn["name"], fn.get("description", "")]
            + [f"{k} {v.get('description', '')}" for k, v in params.items()])))
    # Example prompts whose grounding names a tool describe it in users' words.
    for ex in all_examples():
        for name in _tools_named(ex["grounding"]) - _UNRANKED:
            docs.append((name, ex["prompt"]))
    return DocRanker(docs)


def _tools_named(text: str) -> set:
    """Tool names written out in `text` — a nudge, a hint, a plan step."""
    return {n for n in TOOL_DISPATCH if re.search(rf"(?<![\w.]){n}(?![\w.])", text)}


def _pick_tools(prompt: str, k: int = TOOL_TOP_K, extra_text: str = "",
                prior: set = frozenset()) -> set:
    """
    The tool names worth sending for this request: CORE_TOOLS, the top `k` by
    score, tools `extra_text` names (plan steps, a pending question), and
    `prior` — what the previous request ran, for "now do the same for chain B".
    """
    if k <= 0:
        return set(TOOL_DISPATCH)
    low = prompt.lower()
    words = _tool_ranker().scores(prompt)
    scores = dict(words)
    hit_groups = [names for pattern, names in TOOL_GROUPS.values() if re.search(pattern, low)]
    for names in hit_groups:
        for n in names:
            scores[n] = scores.get(n, 0.0) + TOOL_GROUP_BONUS
    ranked = [n for n, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0]
    picked = set(CORE_TOOLS) | set(ranked[:k]) | _tools_named(extra_text) | set(prior)
    # A long request hits many groups and their bonuses tie; each group still
    # gets its two best by words — "…, label lysine 48, and zoom to it" lost
    # add_label to the style group's thirteen otherwise.
    for names in hit_groups:
        picked |= set(sorted(names, key=lambda n: -words.get(n, 0.0))[:2])
    return picked & set(TOOL_DISPATCH)


_SCHEMA_BY_NAME = {t["function"]["name"]: t for t in TOOLS}


def _offer_tools(names) -> list:
    """
    Add `names` to this session's offered tools and return their schemas.

    The list only grows, and new tools go at its end: Ollama reuses the KV
    cache for the longest common prefix, and the tool block follows the
    system prompt, so a set re-sorted per request re-read ~2-8k tokens every
    request (6-9 s on qwen2.5:14b) where the full, unchanging list cost 0.2 s
    once warm. Appending keeps the earlier tools cached; a long session
    converges on the full list.
    """
    offered = state.setdefault("offered_tools", [])
    if not offered:
        offered.extend(n for n in _SCHEMA_BY_NAME if n in CORE_TOOLS)
    offered.extend(n for n in _SCHEMA_BY_NAME if n in set(names) and n not in offered)
    return [_SCHEMA_BY_NAME[n] for n in offered]


def tool_list_more_tools(query: str = "") -> ToolResult:
    """The tools not sent this turn that best match `query`; run_agent adds them."""
    scores = _tool_ranker().scores(query or "")
    ranked = [n for n, s in sorted(scores.items(), key=lambda kv: -kv[1])
              if s > 0 and n != "list_more_tools"][:8]
    if not ranked:
        names = sorted(n for n in TOOL_DISPATCH if n != "list_more_tools")
        return _ok("No tool matches that well. Every tool: " + ", ".join(names),
                   data={"tools": []})
    desc = {t["function"]["name"]: t["function"]["description"].split(". ")[0]
            for t in TOOLS}
    lines = [f"- {n}: {desc.get(n, '')[:160]}" for n in ranked]
    return _ok("These tools are now available — call the one that fits:\n" + "\n".join(lines),
               data={"tools": ranked})


__all__ = [n for n in list(globals()) if not n.startswith("__")]
