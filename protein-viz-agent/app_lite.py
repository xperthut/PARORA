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
from parora_agent.livestatus import activity_title, render_html   # noqa: E402  (S21 panel)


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

# Either fallback puts NGL back on the CDN — see app.py; say so in the log so
# an offline machine's empty viewer has an explanation.
if _viewer is None:
    core.log.warning("Viewer component not declared: NGL falls back to %s and "
                     "the viewer needs network access.", core.NGL_CDN)
elif not core.NGL_LOCAL.exists():
    core.log.warning("Vendored %s is missing: NGL falls back to %s and the "
                     "viewer needs network access.", core.NGL_JS, core.NGL_CDN)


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
        for mi, msg in enumerate(state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # S21: the run's live panel, kept under the reply it produced.
                if _title := activity_title(msg.get("activity")):
                    with st.expander(_title, expanded=False):
                        st.markdown(render_html(msg["activity"], live=False),
                                    unsafe_allow_html=True)
                # A reply that wrote files: the panels app.py has are not here,
                # so this is the only way to get them off the machine.
                for fi, (fp, ft) in enumerate(msg.get("files") or []):
                    try:
                        data = Path(fp).read_bytes()
                    except OSError:
                        continue
                    st.download_button(f"⬇︎ {Path(fp).name}", data, Path(fp).name,
                                       key=f"lite_dl_{mi}_{fi}",
                                       help=f"Written by {ft}",
                                       use_container_width=True)

    clicked = None
    pending = state.get("clarify")
    if pending:
        st.caption("❔ Pick one, or type your own answer:")
        for i, o in enumerate(pending["options"], 1):
            if st.button(f"{i}. {o['label']}", key=f"lite_opt_{i}",
                         use_container_width=True):
                clicked = o["label"]

    with st.expander("📎 Upload a structure", expanded=False):
        up = st.file_uploader("A .pdb / .cif file from this computer",
                              type=["pdb", "ent", "cif"], key="lite_upload",
                              label_visibility="collapsed")
        if up is not None and state.get("_lite_upload_done") != up.name:
            res = core.register_uploaded_structure(up.name, up.getvalue())
            state._lite_upload_done = up.name
            state.messages.append({"role": "user", "content": f"📎 Uploaded {up.name}"})
            state.messages.append({"role": "assistant", "content": res.summary})
            st.rerun()

    if prompt := (st.chat_input("e.g. Load 4HHB and show the heme contacts") or clicked):
        state.messages.append({"role": "user", "content": prompt})
        with st.status("🤖 Working on it…", expanded=True) as status:
            reply = core.run_agent(prompt, status=status)
            status.update(label="✅ Done", state="complete", expanded=False)
        state.messages.append({"role": "assistant", "content": reply,
                               "files": core.request_files(state.get("request_no")),
                               "activity": state.get("last_activity")})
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
        st.components.v1.html(_HIDE_MENUS + html.replace(core.NGL_JS, core.NGL_CDN),
                              height=700, scrolling=False)
    else:
        st.info("No structure loaded yet — ask for one, e.g. “Load 4HHB”.")
