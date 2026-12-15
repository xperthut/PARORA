# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA's shared agent (S16). One agent for every entry point:

    from parora_agent import core            # tools, run_agent, build_ngl_html
    from parora_agent.runtime import session, SessionDict

app.py (Streamlit, full UI), app_lite.py (Streamlit, chat + viewer) and
server.py (FastAPI + SSE) differ only in how they render; see core.py.
"""
