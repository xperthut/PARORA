# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-09
# =============================================================================
"""
S19: render a chat call exactly as Ollama's qwen2.5 template does.

Training text must be the text the served model will read. The Hugging Face
chat template differs from Ollama's (one <tool_call> block per call instead
of one for the whole turn; Go's JSON for the tool schemas), so the training
set is rendered with this port of `ollama show qwen2.5:7b --modelfile`'s
TEMPLATE, and the tuned model is served with that same TEMPLATE
(make_modelfile.py). check_render.py verifies it against Ollama's own
prompt_eval_count for captured calls. Stdlib only.
"""
import json

IM_START, IM_END = "<|im_start|>", "<|im_end|>"

_TOOLS_HEAD = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
               "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
               "\n<tools>")
_TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name "
               "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
               '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def go_json(x) -> str:
    """encoding/json.Marshal: compact, HTML-escaped (<, >, & as \\u00XX)."""
    s = json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


# Field order of Ollama's api.ToolFunction / ToolFunctionParameters /
# ToolProperty structs (omitempty fields dropped when empty).
_FN_KEYS = ("name", "description", "parameters")
_PARAM_KEYS = ("type", "$defs", "items", "required", "properties")
_PROP_KEYS = ("anyOf", "type", "items", "description", "enum", "properties")
SORT_PROPERTIES = True       # Ollama 0.30's properties map marshals sorted


def _ordered(d: dict, keys, always=()) -> dict:
    return {k: d[k] for k in keys if k in d and (d[k] not in (None, "", [], {}) or k in always)}


def _prop(p: dict) -> dict:
    out = _ordered(p, _PROP_KEYS)
    if isinstance(out.get("properties"), dict):
        out["properties"] = _props(out["properties"])
    return out


def _props(ps: dict) -> dict:
    items = sorted(ps.items()) if SORT_PROPERTIES else ps.items()
    return {k: _prop(v) for k, v in items}


def _go_v(x) -> str:
    """fmt's %v for the non-JSON parts: nil, []string."""
    if x in (None, {}):
        return "<nil>"
    if isinstance(x, list):
        return "[" + " ".join(str(v) for v in x) + "]"
    return go_json(x)


def tool_json(tool: dict) -> str:
    """What `{{ .Function }}` prints in Ollama 0.30: api.ToolFunction has no
    String method, so text/template uses fmt's %v on the struct —
    {Name Description {Type $defs Items Required Properties}} — and only the
    properties map (a type with MarshalJSON, keys sorted) comes out as JSON.
    Seen by having the model echo its own tools block, then confirmed by
    prompt_eval_count (check_render.py)."""
    fn = tool.get("function", tool)
    p = fn.get("parameters") or {}
    props = go_json(_props(p.get("properties") or {}))      # empty → {}
    params = "{%s %s %s %s %s}" % (p.get("type", ""), _go_v(p.get("$defs")), _go_v(p.get("items")),
                                   _go_v(p.get("required") or []), props)
    return "{%s %s %s}" % (fn.get("name", ""), fn.get("description", ""), params)


def _args_json(args) -> str:
    if isinstance(args, str):
        return args
    return go_json(args)


def _collate(messages: list):
    """Ollama's template.collate: system messages → .System (joined by a
    blank line); consecutive messages of one role are merged."""
    system, out = [], []
    for m in messages:
        if m["role"] == "system":
            system.append(m.get("content") or "")
            continue
        if out and out[-1]["role"] == m["role"] and m["role"] in ("user", "system"):
            out[-1] = {**out[-1], "content": out[-1]["content"] + "\n\n" + (m.get("content") or "")}
            continue
        out.append(dict(m))
    return "\n\n".join(system), out


def render_assistant(m: dict) -> str:
    """The assistant message body as the model emits it (no end token)."""
    content = m.get("content") or ""
    if content:
        return content
    tcs = m.get("tool_calls") or []
    if not tcs:
        return ""
    body = "".join('{"name": "%s", "arguments": %s}\n' % (
        tc["function"]["name"], _args_json(tc["function"].get("arguments", {}))) for tc in tcs)
    return "<tool_call>\n" + body + "</tool_call>"


def render(messages: list, tools: list = None) -> str:
    """The full prompt Ollama builds for /api/chat, ending with the open
    assistant turn when the last message is not the assistant's."""
    system, msgs = _collate(messages)
    s = ""
    if system or tools:
        s += IM_START + "system"
        if system:
            s += "\n" + system
        if tools:
            s += _TOOLS_HEAD
            for t in tools:
                s += '\n{"type": "function", "function": ' + tool_json(t) + "}"
            s += _TOOLS_TAIL
        s += IM_END + "\n"
    for i, m in enumerate(msgs):
        last = i == len(msgs) - 1
        role = m["role"]
        if role == "user":
            s += IM_START + "user\n" + (m.get("content") or "") + IM_END + "\n"
        elif role == "assistant":
            s += IM_START + "assistant\n" + render_assistant(m)
            if not last:
                s += IM_END + "\n"
        elif role == "tool":
            s += IM_START + "user\n<tool_response>\n" + (m.get("content") or "") \
                 + "\n</tool_response>" + IM_END + "\n"
        if role != "assistant" and last:
            s += IM_START + "assistant\n"
    return s


def training_pair(messages: list, tools: list, response: dict):
    """(prompt, completion) — completion ends with the end-of-turn token,
    which the model must learn to emit.

    A reply with both text and tool calls ("First I will prepare it…" + the
    call) becomes the call alone. The template prints only .Content for such
    a message, which is right for history in the prompt but as a target would
    drop the call and teach the model to narrate and stop (run 1 had this)."""
    if response.get("tool_calls"):
        response = {**response, "content": ""}
    return render(messages, tools), render_assistant(response) + IM_END
