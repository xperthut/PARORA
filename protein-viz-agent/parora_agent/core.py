# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent core (S16): everything the agent needs that is not a UI.

Tool registry (TOOLS / TOOL_DISPATCH / TOOL_GROUPS), every tool_* function,
the agent loop (run_agent), planner, recipes, critic, recovery ladder, gates,
working memory, undo, and the NGL scene builder (build_ngl_html). app.py,
app_lite.py and server.py all call it; import the agent only from here:

    from parora_agent import core
    core.init_session(); core.run_agent("load 4HHB")

The code lives in one module per domain (_ORDER below; tools/ holds the tool
implementations). They were one file, and they still behave as one
namespace:

  * each module star-imports the module before it, so module-level code
    sees exactly what was defined above it, as it did in the single file;
  * once all are imported, every module gets every name (forward
    references: a tool calling a helper defined in a later module), with the
    value the single file would have ended with — two names
    (_PDB_TOKEN, _LIGAND_WORDS) are defined twice, and every caller sees the
    later definition, as before;
  * this module is a facade: setting an attribute here (configure(), the
    eval harness's `app.MODEL = ...`, a test patching `get_universe`)
    rebinds that name in every module.

So do not rebind a module-level name with `global` inside a module — it
would change only that module's copy. Mutating a shared dict/list is fine.

Session state is `state` (parora_agent.runtime): st.session_state under
Streamlit, a per-session dict under FastAPI. Call init_session() once per
session (or per Streamlit rerun) before run_agent(). configure(entry_point)
points the agent at one config.yaml entry point's model.
"""

import importlib
import sys
import types

_ORDER = [
    "config", "scene", "results",
    "tools.lookup", "tools.preparation", "tools.membranes", "tools.sim_setup",
    "tools.jobs", "tools.loading", "undo", "tools.describe", "tools.pockets",
    "tools.mutation", "tools.science", "tools.viz", "tools.geometry",
    "tools.scene_edit", "tools.analysis", "tools.labels",
    "registry", "prompt", "routing", "context", "guards", "dispatch",
    "planner", "recipe_flow", "critic", "recovery", "specialists", "loop", "viewer",
    "persist", "research",
]

_MODULES = [importlib.import_module(f"parora_agent.{m}") for m in _ORDER]

# The last module has star-imported every earlier one, so its namespace is
# the single file's final namespace.
_NAMES = {k: v for k, v in vars(_MODULES[-1]).items() if not k.startswith("__")}
for _m in _MODULES:
    vars(_m).update(_NAMES)
globals().update(_NAMES)


def configure(entry_point: str = "app") -> None:
    """Use config.yaml's settings for `entry_point` ("app", "app_lite", "server")."""
    cfg = _MODULES[0]
    cfg.configure(entry_point)          # rebinds config's own globals
    me = sys.modules[__name__]
    for k in ("_CFG", "OLLAMA_HOST", "MODEL", "OLLAMA_OPTIONS",
              "KEEP_ALIVE", "THINK", "ollama_client", "REQUEST_TIMEOUT", "ENTRY_POINT"):
        setattr(me, k, getattr(cfg, k))


class _Facade(types.ModuleType):
    """Module type whose attribute writes reach every agent module."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for m in _MODULES:
                if name in vars(m):
                    setattr(m, name, value)


__all__ = list(dict.fromkeys([*_NAMES, "configure"]))
sys.modules[__name__].__class__ = _Facade
