# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# =============================================================================
"""
Workflow recipes (S15): named, parameterised step lists for the expert tasks
that are the same chain every time — a binding-site report, MD prep, a
mutation assessment. A 7-14B model plans these less reliably than it follows
a known list, so a recipe becomes the S6 plan directly: no planning call, the
steps and their argument hints written by a person.

Files: recipes/*.yaml ship with the repo; recipes/user/*.yaml are the ones
the agent saved on request ("remember this as my standard prep"), gitignored,
and win over a shipped recipe of the same name. PARORA_RECIPES_DIR moves the
user folder.

Recipe format (YAML):

    name: binding_site_report            # snake_case, unique
    title: Binding-site report
    description: one line, shown to the planner and the user
    triggers:                            # regexes (case-insensitive) that name it
      - binding[- ]site report
    params:                              # values a step may use as {key}
      ligand: {default: "the ligand", description: "..."}
    steps:
      - tool: find_contacts              # a TOOL_DISPATCH name
        goal: list the residues around {ligand}
        args: {target: "{ligand}"}       # hints; an unresolved one is dropped
        depends_on: [1]                  # 1-based step numbers whose output it uses
        optional: true                   # a failure (missing backend) is skipped, not retried

Pure module: no Streamlit. app.py extracts the parameter values from the
request and turns the expanded steps into its plan.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import yaml

RECIPES_DIR = Path(__file__).parent / "recipes"
USER_DIR = Path(os.environ.get("PARORA_RECIPES_DIR") or RECIPES_DIR / "user")

_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_cache: dict = {"key": None, "recipes": {}}


def _files() -> list[Path]:
    # Dot-names skipped: exFAT/SMB volumes grow ._name AppleDouble sidecars.
    out = []
    for d in (RECIPES_DIR, USER_DIR):
        if d.is_dir():
            out += sorted(p for p in d.glob("*.yaml") if not p.name.startswith("."))
    return out


def _clean(raw: dict, path: Path, user: bool) -> dict | None:
    """A recipe as loaded, or None when it has no name or no steps."""
    if not isinstance(raw, dict):
        return None
    name = slug(str(raw.get("name") or path.stem))
    steps = []
    for s in raw.get("steps") or []:
        if not isinstance(s, dict) or not str(s.get("tool", "")).strip():
            continue
        deps = [int(d) for d in (s.get("depends_on") or [])
                if isinstance(d, (int, float)) and 0 < int(d) <= len(steps)]
        steps.append({"tool": str(s["tool"]).strip(),
                      "goal": str(s.get("goal") or s["tool"].replace("_", " ")).strip(),
                      "args": dict(s.get("args") or {}),
                      "deps": deps,
                      "optional": bool(s.get("optional"))})
    if not name or not steps:
        return None
    params = {}
    for k, v in (raw.get("params") or {}).items():
        v = v if isinstance(v, dict) else {"default": v}
        params[str(k)] = {"default": str(v.get("default") or ""),
                          "description": str(v.get("description") or "")}
    triggers = [str(t) for t in (raw.get("triggers") or []) if str(t).strip()]
    return {"name": name,
            "title": str(raw.get("title") or name.replace("_", " ").capitalize()),
            "description": str(raw.get("description") or "").strip(),
            "triggers": triggers,
            "params": params,
            "steps": steps,
            "user": user,
            "path": str(path),
            "source_request": str(raw.get("source_request") or "")}


def load_recipes() -> dict:
    """name → recipe, user recipes over shipped ones; re-read when a file changes."""
    files = _files()
    key = tuple((str(p), p.stat().st_mtime_ns) for p in files)
    if key == _cache["key"]:
        return _cache["recipes"]
    recipes = {}
    for p in files:
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        r = _clean(raw, p, user=p.parent == USER_DIR)
        if r and (r["user"] or r["name"] not in recipes):
            recipes[r["name"]] = r
    _cache["key"], _cache["recipes"] = key, recipes
    return recipes


def slug(text: str) -> str:
    """'My standard prep!' → 'my_standard_prep'."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text.lower())).strip("_")[:48]


def _name_pattern(name: str) -> str:
    # binding_site_report also matches "binding site report", "binding-site-report".
    return r"\b" + r"[\s_-]*".join(map(re.escape, name.split("_"))) + r"\b"


_SAVE_INTENT = re.compile(
    r"\b(save|remember|store|keep|record|call)\b.{0,60}\b(as|recipe|workflow|routine)\b", re.I)


def is_save_request(prompt: str) -> bool:
    """'remember this as my standard prep' — names a recipe to write, not to run."""
    return bool(_SAVE_INTENT.search(prompt))


def match(prompt: str) -> tuple[dict, tuple[int, int]] | None:
    """
    The recipe the prompt names and the span that named it, or None. A user
    recipe wins over a shipped one; among the rest the longest match wins (the
    most specific phrase).
    """
    best = None
    for r in load_recipes().values():
        for pat in [_name_pattern(r["name"])] + r["triggers"]:
            try:
                m = re.search(pat, prompt, re.I)
            except re.error:
                continue
            if m:
                rank = (r["user"], m.end() - m.start())
                if best is None or rank > best[0]:
                    best = (rank, r, m.span())
    return (best[1], best[2]) if best else None


def _fill(text: str, values: dict, params: dict) -> str:
    def sub(m):
        k = m.group(1)
        return str(values.get(k) or params.get(k, {}).get("default") or m.group())
    return _PLACEHOLDER.sub(sub, text)


def expand(recipe: dict, values: dict) -> list[dict]:
    """
    The recipe's steps with {key} filled from `values` (then each param's
    default) — goal text always, args only when every placeholder resolved;
    an arg still unresolved is dropped for the model (or the tool) to fill.
    """
    params = recipe.get("params", {})
    steps = []
    for i, s in enumerate(recipe["steps"], 1):
        args = {}
        for k, v in s["args"].items():
            if isinstance(v, str):
                filled = _fill(v, values, params)
                if _PLACEHOLDER.search(filled) or not filled.strip():
                    continue
                args[k] = filled
            else:
                args[k] = v
        steps.append({"n": i, "goal": _fill(s["goal"], values, params)[:160],
                      "tool": s["tool"], "deps": list(s["deps"]), "args": args,
                      "optional": s["optional"], "status": "pending", "note": ""})
    return steps


def save(name: str, steps: list[dict], description: str = "", phrase: str = "",
         request: str = "") -> Path:
    """
    Write a user recipe from a finished request's steps and return its path.
    Each step: {tool, goal, args, deps, optional}. An existing user recipe of
    that name is replaced (app.py asks first, and undo moves the file aside).
    """
    name = slug(name)
    if not name:
        raise ValueError("a recipe needs a name")
    triggers = []
    if phrase.strip():
        triggers.append(r"\b" + r"\s+".join(map(re.escape, phrase.lower().split())) + r"\b")
    doc = {
        "name": name,
        "title": phrase.strip().capitalize() or name.replace("_", " ").capitalize(),
        "description": description.strip() or f"Saved from: {request[:120]}",
        "triggers": triggers,
        "saved": time.strftime("%Y-%m-%d %H:%M"),
        "source_request": request[:300],
        "steps": [{k: v for k, v in (("tool", s["tool"]), ("goal", s["goal"]),
                                      ("args", s.get("args") or None),
                                      ("depends_on", s.get("deps") or None),
                                      ("optional", s.get("optional") or None)) if v}
                  for s in steps],
    }
    USER_DIR.mkdir(parents=True, exist_ok=True)
    path = USER_DIR / f"{name}.yaml"
    if path.exists():
        # Undo moves the new file aside; the one it replaced is kept here.
        path.with_suffix(".yaml.prev").write_bytes(path.read_bytes())
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    _cache["key"] = None
    return path


def catalog() -> str:
    """One line per recipe: name — description (for the planner and the list)."""
    return "\n".join(f"- {r['name']}{' (yours)' if r['user'] else ''}: {r['description']}"
                     for r in sorted(load_recipes().values(), key=lambda r: r["name"]))
