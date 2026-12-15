# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — ToolResult and its builders (_ok/_fail/_blocked/_skipped), model-side truncation.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.scene import *  # noqa: F401,F403


# ═══════════════════════════════════════════════════════════════════════════════
# Tool implementations
# ═══════════════════════════════════════════════════════════════════════════════

class ToolResult(str):
    """
    What every tool_* returns (suggestion.txt S4): {ok, summary, data, files,
    next_hints}.

    A str whose text is `summary` — what the model reads — so the panels that
    show a tool's reply (st.toast, st.markdown, *_msg session keys) work
    unchanged. run_agent's guards read the fields instead of re-parsing that
    text with regexes:
      ok          False: the call failed and changed nothing.
      data        ids, counts, measured values and flags the result rests on;
                  added to the fact check's evidence (_unsupported_facts).
      files       paths the call wrote.
      next_hints  follow-ups the model may offer the user, never run unasked.
    Concatenating or formatting one returns a plain str without the fields —
    build a new result instead.
    """

    def __new__(cls, summary="", ok: bool = True, data: dict = None,
                files=None, next_hints=None):
        obj = super().__new__(cls, str(summary))
        obj.ok = bool(ok)
        obj.data = dict(data or {})
        obj.files = [str(f) for f in (files or []) if f]
        obj.next_hints = [str(h) for h in (next_hints or []) if h]
        return obj

    @property
    def summary(self) -> str:
        return str.__str__(self)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "summary": self.summary, "data": self.data,
                "files": self.files, "next_hints": self.next_hints}


def _ok(summary, data: dict = None, files=None, hints=None) -> ToolResult:
    """A successful tool result. A ToolResult passed in keeps its own status."""
    if isinstance(summary, ToolResult):
        return summary
    return ToolResult(summary, True, data, files, hints)


def _fail(summary, data: dict = None, hints=None) -> ToolResult:
    """
    A failed tool result: nothing happened. A ToolResult passed in keeps its
    own status — a helper's `err` may be a question for the user (see
    ask_clarification), which is not a failure.
    """
    if isinstance(summary, ToolResult):
        return summary
    return ToolResult(summary, False, data, None, hints)


NO_STRUCTURE = "No structure is loaded — fetch one first."


# Migration fallback only: a tool that still returns a bare string is read
# the way every result was before S4. run_agent logs each one it meets.
_LEGACY_FAILED = re.compile(
    r"^(error|tool error|blocked|warning|unknown tool|no structure|nothing)|"
    r"could not|couldn't|cannot|not found|no such|failed|must be different|"
    r"matched 0 atoms|nothing was", re.IGNORECASE)


def as_tool_result(raw) -> ToolResult:
    """Any tool return value as a ToolResult (adapter for old string returns)."""
    if isinstance(raw, ToolResult):
        return raw
    text = "" if raw is None else str(raw)
    return ToolResult(text, not _LEGACY_FAILED.search(text[:240]))


def _blocked(text: str) -> ToolResult:
    """A call a run_agent gate stopped before it ran."""
    return ToolResult(text, False, {"status": "blocked"})


def _skipped(text: str, ok: bool = True) -> ToolResult:
    """A duplicate call run_agent did not repeat; ok=False if the first one failed."""
    return ToolResult(text, ok, {"status": "skipped"})


MODEL_RESULT_CHARS = 8000   # per tool result; the rest stays in data / the trace


def _for_model(result: ToolResult) -> str:
    """A result as the model reads it: the summary, then any follow-up hints."""
    text = result.summary
    if result.data.get("recovered"):           # S8: say what the ladder fixed
        text = f"({result.data['recovered']})\n{text}"
    # A 26 KB table filled the 16k context and the reply came back as "The".
    if len(text) > MODEL_RESULT_CHARS:
        cut = text.rfind("\n", 0, MODEL_RESULT_CHARS)
        cut = cut if cut > MODEL_RESULT_CHARS // 2 else MODEL_RESULT_CHARS
        text = (text[:cut] + f"\n…(output trimmed: {len(text) - cut} more characters not "
                "shown — say the list is longer; never guess the rest)")
    if not result.next_hints:
        return text
    return (f"{text}\n(Possible follow-ups — offer them, do not run them unasked: "
            + "; ".join(result.next_hints) + ")")


__all__ = [n for n in list(globals()) if not n.startswith("__")]
