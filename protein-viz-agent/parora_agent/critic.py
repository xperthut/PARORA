# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S7 self-check / critic pass.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.recipe_flow import *  # noqa: F401,F403


def _tool_description(name: str) -> str:
    return next((t["function"].get("description", "") for t in TOOLS
                 if t["function"]["name"] == name), "")


# ── Self-check before answering (S7) ─────────────────────────────────────────
# _unsupported_facts checks ids, decimals and residue names token by token; it
# cannot see that "and who deposited it?" went unanswered, that "the shortest
# is ASP6–LYS127 (2.717 Å)" ignores a 2.519 Å pair in the same table, or that
# a B-factor table became "this loop moves the most in solution". One extra
# JSON call reads the request, plan, evidence and draft, lists the request's
# parts with answered or not, and the draft's unsupported or overstated
# sentences with the reason. Code keeps only what it can pin down — a part
# must be the user's words, a flagged sentence must be in the draft and carry
# something checkable, hedged wording is never an overclaim — so the critic
# cannot invent work. Problems → one repair turn (tools allowed); what a second
# check still finds is noted under the reply. View-only and tool-less replies
# skip it: nothing to check against, and they are most requests.

CRITIC = os.getenv("PARORA_CRITIC", "1").strip().lower() not in ("0", "false", "off", "no")
CRITIC_EVIDENCE_CHARS = 9000
CRITIC_RESULT_CHARS = 2500
_CRITIC_CLAIM = {"type": "object",
                 "properties": {"quote": {"type": "string"}, "why": {"type": "string"}},
                 "required": ["quote", "why"]}
_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "parts": {"type": "array", "items": {
            "type": "object",
            "properties": {"part": {"type": "string"}, "answered": {"type": "boolean"},
                           "tool": {"type": "string"}},
            "required": ["part", "answered", "tool"]}},
        "unsupported": {"type": "array", "items": _CRITIC_CLAIM},
        "overclaims": {"type": "array", "items": _CRITIC_CLAIM},
    },
    "required": ["parts", "unsupported", "overclaims"],
}
# What each kind of evidence cannot show, for the tools that ran.
_CRITIC_LIMITS = [
    ({"predict_mutation_effect"},
     "An ESM-2 score is a sequence-model prediction: stating as certain that a mutation "
     "damages, destroys or preserves function or stability, giving a ΔΔG, or calling it a "
     "drug-resistance mutation, overclaims."),
    ({"bfactor_summary", "select_by_bfactor"},
     "B-factors are crystallographic displacement (mobility, disorder or model error) in "
     "one crystal: stating that a region moves or is flexible in solution as fact overclaims."),
    ({"find_contacts", "nearby_residues", "detect_contacts", "find_interactions",
      "detect_hydrogen_bonds", "detect_salt_bridges", "select_within"},
     "Contacts, distances and interaction lists give geometry only: binding strength, "
     "affinity or which residue binds 'most strongly' stated as fact overclaims."),
    ({"find_pockets"},
     "fpocket pockets and druggability are predictions: calling one the real binding "
     "site or the best drug target as fact overclaims."),
    ({"protein_function"},
     "A function under INFERRED / LOW CONFIDENCE stated as the protein's known "
     "function overclaims."),
    ({"find_structural_neighbors", "describe_fold"},
     "AlphaFold DB hits are predicted models: calling them experimental or known "
     "structures overclaims."),
    ({"analyze_trajectory"},
     "One short MD run (picoseconds to a few ns) checks the starting pose only: stating "
     "binding affinity, a binding free energy, or that the ligand is stably bound in "
     "general as fact overclaims."),
    ({"run_simulation"},
     "run_simulation only STARTS a job: any RMSD, energy, stability or 'the ligand "
     "stayed' claim before analyze_trajectory ran is unsupported."),
    ({"score_conservation"},
     "Conservation grades rank positions within one chain against the homologs a "
     "database happens to hold: calling a residue invariant in all life, or saying what "
     "a conserved residue does (catalysis, binding) on conservation alone, overclaims."),
    ({"dock_ligand"},
     "A Vina score is an empirical scoring-function estimate, and its pose ranking is "
     "unreliable: stating a measured affinity, a binding free energy, a Kd, or that the "
     "molecule binds or is a hit, overclaims. Only a redock RMSD the tool reported says "
     "docking reproduced a known pose."),
    ({"predict_structure"},
     "An ESMFold model is a single-sequence prediction of one chain: calling it the "
     "structure, reading geometry out of low-pLDDT stretches, or claiming an oligomeric "
     "state, a ligand site or a conformational state from it, overclaims."),
    ({"compute_ddg"},
     "A FoldX or Rosetta ΔΔG is an empirical prediction with about 1 kcal/mol error: "
     "quoting it as a measured ΔΔG, or reading a difference under that error as real, "
     "overclaims. It is the stability of the fold only — calling a mutation a cause of "
     "drug resistance, or a change in ligand binding, affinity or activity, from a ΔΔG "
     "overclaims."),
    ({"search_literature"},
     "Europe PMC records are other people's published findings, and abstracts are not "
     "full texts: a finding stated without attributing it and citing its PMID, a claim "
     "no returned quote supports, or a citation the tool did not return, is unsupported."),
]
_CRITIC_STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "are", "it", "this", "that",
                "what", "which", "how", "does", "do", "in", "on", "for", "with", "me", "tell",
                "there", "be", "its", "any", "them", "they", "you", "can", "i"}
# Hedged wording is the right way to state a prediction, never an overclaim:
# qwen2.5:14b flagged "likely tolerated according to the ESM-2 model" twice.
# A sentence that names the evidence's own limit ("higher crystallographic
# displacement or disorder") was flagged as overclaiming flexibility.
_HEDGE = re.compile(r"\b(likely|unlikely|suggests?|suggesting|predict\w*|may|might|could|"
                    r"possibl[ey]|probabl[ey]|candidates?|estimat\w*|appears?|potential(ly)?|"
                    r"proxy|crystallographic|displacement|disorder|geometry-based|"
                    r"distance-only|sequence statistics|not (an? )?(experimental|measure\w*))\b",
                    re.I)
# Something an unsupported claim can be wrong about: a number, a residue or id
# token, a superlative or a comparison with a norm. Plain background ("higher
# B-factors mean more mobility") is not a claim about this structure's data.
_CHECKABLE = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|dozen|hundred)\b|"
    r"\b[A-Z][A-Za-z]{2}\s?\d+\b|\b(shortest|longest|closest|strongest|weakest|highest|"
    r"lowest|largest|smallest|most|least|only|all|none|no)\b|"
    r"\b(typical|usual|normal|average|unusual|compared|than)\b", re.I)
# Claims that pick or compare: their numbers being in the evidence does not
# make the pick right ("the shortest is 2.717 Å" when 2.519 Å is listed too).
_PICKS = re.compile(r"\b(shortest|longest|closest|strongest|weakest|highest|lowest|largest|"
                    r"smallest|most|least|only|none|typical|usual|normal|average|unusual|"
                    r"compared|than)\b", re.I)
# An offer or suggestion ("you can run find_interactions to see ...") claims
# nothing; it was flagged as an overclaim of a failed call.
_OFFER = re.compile(r"^\W*(to \w+|if you|you can|we can|i can|would you|shall i|let me)\b|"
                    r"\b(you|we|i) (can|could) (run|call|use|highlight|select|show|try)\b", re.I)
# A sentence that declines a part outright answers it (rule B: "say plainly
# that you cannot tell"); the critic still listed "who deposited it?" after
# "The depositor information is not available".
_DECLINE = re.compile(r"\b(cannot|can't|can ?not|could ?n[o']t|unable|failed|not found|"
                      r"(does|do|did)(n't| not) exist|no (such|chain|residue|structure)|"
                      r"not (available|provided|possible|"
                      r"included|listed|known|determin\w*|in the (data|file|results))|"
                      r"no (data|information|tool|record|way)|no further (analysis|comparison)|"
                      r"(comparative|reference|typical|average) (data|values?|ranges?) (is|are) not|does(n't| not) (say|include|"
                      r"contain|list|report|give|provide|specify|state|mention|show)|without (experimental|further|"
                      r"additional))\b",
                      re.I)


def _words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _CRITIC_STOP]


def _quoted_in(quote: str, text: str) -> bool:
    """A critic quote is really in `text`: verbatim, or 3/4 of its words."""
    norm = lambda s: " ".join(re.findall(r"[a-z0-9.]+", s.lower()))
    if norm(quote) and norm(quote) in norm(text):
        return True
    q = _words(quote)
    return len(q) >= 3 and sum(w in set(_words(text)) for w in q) >= 0.75 * len(q)


# The critic's own reason sometimes agrees with the sentence it flags ("the
# draft correctly identifies the shortest contact", "Pocket 2 has the highest
# druggability score" for "Pocket 2 is the most druggable").
_WHY_AGREES = re.compile(r"(?<!not )(?<!in)\b(correct(ly)?|accurate(ly)?|is supported|"
                         r"matches the evidence|was (correctly )?reported)\b", re.I)


def _numbers_backed(quote: str, evidence: str) -> bool:
    """
    Every number and residue/chain token in `quote` is in the evidence, and it
    picks nothing. Tokens, not just numbers: chain-A pairs relabelled
    "ASP6:A–LYS127:B" kept every distance right.
    """
    nums = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", quote)
    ev = re.sub(r"\s+", "", evidence.upper())
    tokens = re.findall(r"\b[A-Za-z]{1,3}\d+(?:[:/][A-Za-z0-9])?\b|\b[A-Za-z0-9]/\d+\b|"
                        r"\b[\w.-]+\.(?:pdb|cif|zip|png|prmtop|inpcrd|rst7|gjf|com|xyz|mol2|"
                        r"frcmod|top|gro|mdp|in|sh)\b", quote)
    return (bool(nums or tokens) and not _PICKS.search(quote)
            and not _unsupported_facts(" ".join(nums), evidence)
            and all(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", evidence)
                    for n in nums if "." not in n)
            and all(re.sub(r"\s+", "", t.upper()) in ev for t in tokens))


# Comparison words a decline rephrases: "is that more than typical" declined
# as "cannot state if this number is above average" shares no stem (S9 eval).
_STEM_SAME = {"typic": "norm", "avera": "norm", "usual": "norm", "norma": "norm",
              "expec": "norm", "above": "more", "highe": "more", "great": "more",
              "excee": "more", "below": "less", "lower": "less", "fewer": "less"}


def _declined(part: str, draft: str) -> bool:
    """The draft says outright that it cannot answer `part`."""
    def stems(text):
        return {_STEM_SAME.get(w[:5], w[:5]) for w in _words(text) if len(w) >= 4}
    want = stems(part)
    return any(_DECLINE.search(sent) and want & stems(sent)
               for sent in re.split(r"(?<=[.!?])\s+|\n+", draft))


# "What does it do / what is it for" about the protein itself: protein_function
# is the only tool that answers it. The critic model misses this part when the
# draft describes the loaded structure ("load human myoglobin and what does it
# do?" → "3RGK has been loaded, X-ray, 1.65 Å" checked clean), and a request
# whose other tools were all view changes was never checked at all ("color it
# by chain, then tell me what it does").
_FUNCTION_ASK = re.compile(
    r"\bwhat (does|do) (it|this|that|they|this protein|the protein) do\b|"
    r"\bwhat (it|they) do(es)?\b|"
    r"\bwhat (is|are) (it|this|that|they)( \w+){0,2} for\b", re.I)


def _function_unasked(request: str, ran: list) -> str:
    """The request's 'what does it do' part when protein_function has not run, else ''."""
    m = _FUNCTION_ASK.search(request or "")
    if not m or any(n == "protein_function" for n, _ in ran):
        return ""
    return m.group(0)


def _critic_wanted(ran: list, request: str = "") -> bool:
    """Self-check only replies built on tool results beyond view changes."""
    if not CRITIC:
        return False
    worked = [n for n, r in ran if n not in MEMORY_SKIP]
    # A view-only turn is still checked when it left the protein's function
    # unasked: nothing else catches that part.
    if ran and not worked and _function_unasked(request, ran):
        return True
    # A pocket-only request gets fpocket's own report as the reply (P12).
    return bool(worked) and not all(n == "find_pockets" for n in worked)


def _critic_check(request: str, draft: str, ran: list, plan: dict | None) -> dict:
    """
    One JSON call: the parts of `request` the draft leaves unanswered, and the
    draft's claims the evidence does not back or overstates, each with why.
    Items code cannot verify against the request/draft are dropped.
    Returns {"unanswered": [{part, tool}], "unsupported": [{quote, why}],
    "overclaims": [{quote, why}]}, or {} when the call fails.
    """
    tools = {n for n, _ in ran}
    limits = [txt for names, txt in _CRITIC_LIMITS if names & tools]
    ev_text = "\n".join([_state_block()] + [r.summary for _, r in ran]
                        + [json.dumps(r.data, default=str) for _, r in ran if r.data])
    evidence, used = [], 0
    for n, r in ran:
        body = r.summary.strip()
        if r.data.get("summary") and r.data["summary"] not in body:
            body = f"{r.data['summary']}\n{body}"
        body = body[:CRITIC_RESULT_CHARS] + (" …" if len(body) > CRITIC_RESULT_CHARS else "")
        line = f"[{n}] {'ok' if r.ok else 'FAILED — changed nothing'}: {body}"
        if used + len(line) > CRITIC_EVIDENCE_CHARS:
            evidence.append(f"[{n}] (result omitted for length)")
            continue
        evidence.append(line)
        used += len(line)
    system = (
        "You check a protein-structure assistant's draft reply before the user sees it. "
        "Return JSON {\"parts\": [{\"part\", \"answered\"}], \"unsupported\": [{\"quote\", "
        "\"why\"}], \"overclaims\": [{\"quote\", \"why\"}]}.\n"
        "- parts: split the REQUEST into each separate question or action, in the user's "
        "own words, and mark answered=true if the DRAFT answers or does it, or plainly says "
        "it could not and why; answered=false if the draft skips it, only offers to do it "
        "later, or replies to something else. For a part not answered, `tool` is the one "
        "tool from TOOLS that would provide it, or \"\" if none can; for others \"\".\n"
        "- unsupported: sentences of the DRAFT, quoted word for word, that state a specific "
        "fact about this structure — a count, number, residue, chain, name, method, date, "
        "person, a 'shortest/highest/only' pick, or a comparison with what is typical — "
        "that neither the EVIDENCE nor the SCENE contains, or that the EVIDENCE contradicts "
        "(check superlatives against every row). `why`: what the evidence actually says, "
        "or that it has nothing on it. General background with no specific fact is fine.\n"
        "- overclaims: sentences of the DRAFT, quoted word for word, that state as certain "
        "what the evidence can only suggest, or report a FAILED call as having worked. "
        "`why`: what the evidence can and cannot show. Hedged wording ('suggests', "
        "'predicted', 'may', 'likely', 'candidate') is never an overclaim."
        + ("\nLimits of the evidence here:\n- " + "\n- ".join(limits) if limits else "")
        + "\nStandard caveat notes (ESM-2, inferred function, AlphaFold DB, tool counts) are "
        "appended to the reply by code: never flag one as missing. Empty lists are the "
        "normal answer; report only clear problems.")
    plan_text = f"PLAN (code-tracked):\n{_render_plan(plan)}\n\n" if plan else ""
    user = (f"TOOLS:\n{_tool_catalog()}\n\n"
            f"REQUEST: {request}\n\n{plan_text}SCENE:\n{_state_block()[:3000]}\n\n"
            f"EVIDENCE (tool results of this request):\n" + "\n\n".join(evidence)
            + f"\n\nDRAFT:\n{draft}")
    try:
        response = ollama_client.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=_CRITIC_SCHEMA,
            options={**OLLAMA_OPTIONS, "temperature": 0},
            keep_alive=KEEP_ALIVE,
            think=THINK,
        )
        raw = json.loads(response.get("message", {}).get("content", "") or "{}")
    except Exception as e:
        _log(f"⚠️ Self-check failed ({e}) — reply kept as is", logging.WARNING)
        return {}
    req_words = set(_words(request))
    unanswered, dropped = [], []
    for p in raw.get("parts") or []:
        if not isinstance(p, dict) or p.get("answered") is not False:
            continue
        part, w = str(p.get("part", "")).strip()[:300], _words(str(p.get("part", "")))
        tool = str(p.get("tool") or "").strip()
        # A hint only for a tool this part's own words route to, not yet run:
        # the critic offered predict_mutation_effect for "how tightly does
        # benzamidine bind", and the repair reply then discussed it.
        routed = set().union(*(names for pat, names in TOOL_GROUPS.values()
                               if re.search(pat, part.lower())))
        if tool not in routed or tool in tools:
            tool = ""
        # A missing part must be something the user said, not a new task. The
        # word test cannot see a part of nothing but stop words: _words("tell me
        # what it does") is [], so "load the human insulin receptor and tell me
        # what it does" had its one real question dropped here and the reply
        # described the structure instead of the protein's function. A part
        # quoted straight out of the request is something the user said.
        said = part.lower() in request.lower()
        if not said and (not w or sum(x in req_words for x in w) < 0.5 * len(w)):
            dropped.append(f"part: {part}")
        elif _declined(part, draft):
            dropped.append(f"declined: {part}")
        else:
            unanswered.append({"part": part, "tool": tool})
    # Backstop for the protein's function (see _FUNCTION_ASK): the critic model
    # either missed the part or flagged it with no tool to run.
    ask = _function_unasked(request, ran)
    if ask and not _declined(ask, draft):
        same = [u for u in unanswered if ask.lower() in u["part"].lower()
                or u["part"].lower().rstrip("?. ") in ask.lower()]
        if same:
            same[0]["tool"] = "protein_function"
        else:
            unanswered.insert(0, {"part": ask, "tool": "protein_function"})
    claims = {}
    for kind in ("unsupported", "overclaims"):
        kept = []
        for c in raw.get(kind) or []:
            if not isinstance(c, dict):
                continue
            quote, why = str(c.get("quote", "")).strip()[:300], str(c.get("why", "")).strip()[:300]
            if not quote or not _quoted_in(quote, draft):
                dropped.append(f"{kind} not in draft: {quote}")
            elif _HEDGE.search(quote) and (kind == "overclaims" or not re.search(r"\d", quote)):
                dropped.append(f"hedged: {quote}")
            elif _OFFER.search(quote) or _DECLINE.search(quote):
                dropped.append(f"offer/decline: {quote}")
            elif _numbers_backed(quote, ev_text):
                dropped.append(f"numbers in evidence: {quote}")
            elif _WHY_AGREES.search(why):
                dropped.append(f"why agrees: {quote}")
            elif kind == "unsupported" and not _CHECKABLE.search(quote):
                dropped.append(f"nothing checkable: {quote}")
            else:
                kept.append({"quote": quote, "why": why})
        claims[kind] = kept[:4]
    found = {"unanswered": unanswered[:4], **claims}
    _log(f"🧐 Self-check: {json.dumps(found, ensure_ascii=False)}"
         + (f" — dropped {dropped}" if dropped else ""))
    return found


def _critic_repair_note(found: dict) -> str:
    """The repair instruction for the model, from a self-check's findings."""
    parts = []
    if found.get("unanswered"):
        parts.append("These parts of the request are not answered: "
                     + "; ".join(f"\"{u['part']}\""
                                 + (f" (`{u['tool']}` can provide it)" if u["tool"] else "")
                                 for u in found["unanswered"])
                     + ". Answer each, first in the reply — call the tool named if it has not "
                     "run with the right arguments. If no tool can, write one sentence saying "
                     "you cannot tell from the available data, and why; never leave it out.")
    if found.get("unsupported"):
        parts.append("These statements do not match the tool results: "
                     + "; ".join(f"\"{c['quote']}\"" + (f" ({c['why']})" if c["why"] else "")
                                 for c in found["unsupported"])
                     + ". Re-read the results and correct them, or remove them.")
    if found.get("overclaims"):
        parts.append("These statements claim more than the evidence shows: "
                     + "; ".join(f"\"{c['quote']}\"" + (f" ({c['why']})" if c["why"] else "")
                                 for c in found["overclaims"])
                     + ". Reword each as what the tool actually measured or predicted, "
                     "with its limit.")
    return ("Self-check of your draft: " + " ".join(parts) + " Keep everything else that "
            "was right, and reply in full, written for the user: do not name tools and do "
            "not mention this check.")


def _critic_note(found: dict) -> str:
    """What a second self-check still found, shown under the reply."""
    bits = []
    if found.get("unanswered"):
        bits.append("not answered: " + "; ".join(f"“{u['part']}”" for u in found["unanswered"]))
    claims = found.get("unsupported", []) + found.get("overclaims", [])
    if claims:
        bits.append("may not be backed by the results: "
                    + "; ".join(f"“{c['quote']}”" for c in claims))
    return ("\n\n_Self-check — " + " · ".join(bits) + "._") if bits else ""


__all__ = [n for n in list(globals()) if not n.startswith("__")]
