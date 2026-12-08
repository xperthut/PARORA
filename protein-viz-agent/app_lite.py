# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-06-04 (S16: 2026-12-07)
# Summary   : PARORA Lite — the shared agent (parora_agent.core, the same one
#             app.py and server.py run) behind a minimal Streamlit page: chat
#             on the left, the NGL viewer on the right, no toolbar panels.
#             Its model is config.yaml's `app_lite` entry, so it is the place
#             to try a small or new local model on the real agent loop
#             without the full UI. Every fix to the agent lands here too.
# Run       : streamlit run app_lite.py
# =============================================================================

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="PARORA Lite", page_icon="🧬", layout="wide")

from parora_agent import core            # noqa: E402


@st.cache_resource(show_spinner=False)
def _configure_once() -> str:
    """Point the agent at app_lite's model once per process, not per rerun."""
    core.configure("app_lite")
    core.log.info("PARORA app_lite.py -- shared agent, model=%s", core.MODEL)
    return core.MODEL


MODEL = _configure_once()
core.init_session()
state = st.session_state

# NGL's Load/Prepare/... menu bar opens app.py's panels, which do not exist
# here; hide it. The viewer's own pens (label, style, active structure) work:
# the declared component (viewer_component/, as in app.py) sends their edits
# back, and core.apply_viewer_event applies them.
_HIDE_MENUS = "<style>#toolbar{display:none!important}</style>"
try:
    _viewer = st.components.v1.declare_component(
        "parora_viewer", path=str(Path(__file__).parent / "viewer_component"))
except Exception:                       # directory missing: one-way viewer
    _viewer = None


def _apply_viewer_event(event) -> bool:
    """A new (not replayed) edit from the viewer; True when the scene changed."""
    if not isinstance(event, dict) or not isinstance(event.get("n"), int):
        return False
    if event["n"] <= state.viewer_seq:  # Streamlit replays the last value
        return False
    state.viewer_seq = event["n"]
    return event.get("kind") != "toolbar_open" and core.apply_viewer_event(event)


st.markdown(f"#### 🧬 PARORA Lite  ·  `{MODEL}`")
left, right = st.columns([1, 2])

with left:
    box = st.container(height=520)
    with box:
        for msg in state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    clicked = None
    pending = state.get("clarify")
    if pending:
        st.caption("❔ Pick one, or type your own answer:")
        for i, o in enumerate(pending["options"], 1):
            if st.button(f"{i}. {o['label']}", key=f"lite_opt_{i}",
                         use_container_width=True):
                clicked = o["label"]

    if prompt := (st.chat_input("e.g. Load 4HHB and show the heme contacts") or clicked):
        state.messages.append({"role": "user", "content": prompt})
        with st.status("🤖 Working on it…", expanded=True) as status:
            reply = core.run_agent(prompt, status=status)
            status.update(label="✅ Done", state="complete", expanded=False)
        state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    c1, c2 = st.columns(2)
    if c1.button("↶ Undo", use_container_width=True, disabled=not state.undo_stack):
        state.messages.append({"role": "assistant",
                               "content": core.tool_undo_last().summary})
        st.rerun()
    if c2.button("🆕 Clear scene", use_container_width=True):
        for k, v in core.defaults.items():
            if k != "confirm_before":
                state[k] = core.copy.deepcopy(v)
        st.rerun()

with right:
    html = core.build_ngl_html()
    if html and _viewer is not None:
        if _apply_viewer_event(_viewer(html=_HIDE_MENUS + html, height=700,
                                       key="ngl_viewer", default=None)):
            st.rerun()
    elif html:
        st.components.v1.html(_HIDE_MENUS + html, height=700, scrolling=False)
    else:
        st.info("No structure loaded yet — ask for one, e.g. “Load 4HHB”.")
