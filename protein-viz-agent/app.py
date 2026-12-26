# =============================================================================
# Developer : Abdullah Al Mamun, Methun Kamruzzaman
# Date      : 2026-03-11
# Summary   : Full-featured agentic protein structure visualizer with
#             MCP-style multi-turn tool-calling via Ollama. Integrates
#             MDAnalysis for server-side structural analysis (B-factor
#             filtering, proximity selections, solvent removal), maintains
#             named selections and layered NGL.js representations, and
#             enforces a gate-based agent loop to prevent redundant or
#             destructive tool calls.
#
#             Any number of structures can share the viewer so they can be
#             compared. Superposition (superpose.py) is applied as a per-
#             structure 4x4 transform rather than by rewriting coordinates, so
#             a fit is reversible and the files on disk always agree with what
#             MDAnalysis measured. Camera orientation and the drag mode are
#             persisted across reruns via localStorage.
#
#             measure.py answers geometric questions, distance between two
#             residues, angle at a residue, what lies within a cutoff of a
#             ligand, from residue specifications
#
#             structure_report.py reads the deposited PDB records directly to
#             report a structure's composition, chains, residue counts,
#             modified residues, ligands, cofactors, ions and crystallization
#             additives, with no MDAnalysis, Biopython or network call.
# =============================================================================

import streamlit as st
import base64
import copy
from pathlib import Path

# ── Asset resolution: works in both Docker (/app/logo/) and local dev (../logo/)
_HERE = Path(__file__).parent
_LOGO_NOTEXT = _HERE / "logo" / "logo_notext.png"
if not _LOGO_NOTEXT.exists():
    _LOGO_NOTEXT = _HERE.parent / "logo" / "logo_notext.png"
_LOGO = _HERE / "logo" / "logo.png"
if not _LOGO.exists():
    _LOGO = _HERE.parent / "logo" / "logo.png"
_SACS_LOGO = _HERE / "logo" / "sacs_logo.png"
if not _SACS_LOGO.exists():
    _SACS_LOGO = _HERE.parent / "logo" / "sacs_logo.png"

st.set_page_config(
    page_title="Molecular Agent",
    page_icon=str(_LOGO_NOTEXT) if _LOGO_NOTEXT.exists() else "🧬",
    layout="wide",
)

# Meharry brand colors; buttons and other accents come from .streamlit/config.toml.
_MAROON, _GOLD, _GOLD_LIGHT = "#650032", "#BE9F2F", "#EBCE7B"
_heading = _GOLD_LIGHT if st.context.theme.type == "dark" else _MAROON

st.markdown(
    "<style>"
    f"h1, h2, h3 {{ color: {_heading} !important; }}"
    f"hr {{ border-color: {_GOLD} !important; background-color: {_GOLD} !important; }}"
    "[data-testid='stChatMessageAvatarUser'] "
    f"{{ background: {_MAROON} !important; color: #fff !important; }}"
    "[data-testid='stChatMessageAvatarAssistant'] "
    f"{{ background: {_GOLD} !important; color: #fff !important; }}"
    "header[data-testid='stHeader'] { height: 0; visibility: hidden; }"
    "[data-testid='stToolbar'] { display: none; }"
    ".block-container { padding-top: 1rem !important; "
    "padding-left: 2rem !important; padding-right: 2rem !important; "
    "max-width: 100% !important; }"
    "</style>",
    unsafe_allow_html=True,
)

# ── Compact header: logo + product name + one-line description, SACS logo right ─
# Built as one inline-flex block, not st.columns — columns reserve a fixed
# fraction of the page width per column regardless of the image's actual
# size, which left a wide dead gap between the 48px logo and the title.
_logo_b64 = base64.b64encode(_LOGO.read_bytes()).decode() if _LOGO.exists() else None
_logo_img = (
    f"<img src='data:image/png;base64,{_logo_b64}' "
    "style='width:48px;height:48px;object-fit:contain;flex-shrink:0;"
    "background:#fff;border-radius:8px;padding:3px;box-sizing:content-box;'>"
    if _logo_b64 else ""
)
# Meharry brand rule: never stretch, tint or crop the logo, so only its height is set.
_sacs_b64 = base64.b64encode(_SACS_LOGO.read_bytes()).decode() if _SACS_LOGO.exists() else None
_sacs_img = (
    f"<img src='data:image/png;base64,{_sacs_b64}' "
    "alt='Meharry School of Applied Computational Sciences' "
    "style='height:60px;width:auto;margin-left:auto;flex-shrink:0;'>"
    if _sacs_b64 else ""
)
st.markdown(
    f"<div style='display:flex;align-items:center;gap:12px;background:{_MAROON};"
    f"border-bottom:4px solid {_GOLD};border-radius:8px;padding:12px 18px;margin-bottom:1rem;'>"
    f"{_logo_img}"
    "<div style='display:flex;flex-direction:column;justify-content:center;'>"
    "<span style='font-size:1.6rem;font-weight:700;line-height:1.2;color:#fff;'>Molecular Agent</span>"
    f"<span style='font-size:0.85rem;color:{_GOLD_LIGHT};'>Natural language → Tool-calling agent → Analyze and visualize molecular structures</span>"
    f"</div>{_sacs_img}</div>",
    unsafe_allow_html=True,
)

# ── Agent core (S16) ──────────────────────────────────────────────────────────
# Tools, the agent loop and the scene builder live in parora_agent/, shared
# with app_lite.py and server.py. Everything is re-exported here so the panels
# below keep calling the same names.
from parora_agent.core import *          # noqa: E402,F401,F403
from parora_agent import core as agent_core  # noqa: E402,F401
from parora_agent.livestatus import activity_title, render_html  # noqa: E402  (S21 panel)

# S17: toolbar panels call tool_* functions directly, not through run_agent.
# Rebind this script's own copies so each panel call is logged in the
# project's provenance (and S5 facts, and the report's steps.json) like an
# agent call. The agent's calls use the core modules' names, which stay as
# they are. Streamlit re-executes this file each run, so this wraps once.
for _n in [n for n, v in list(globals().items()) if n.startswith("tool_") and callable(v)]:
    globals()[_n] = panel_tool(_n, globals()[_n])

init_session()

# ═══════════════════════════════════════════════════════════════════════════════
# Viewer component
# ═══════════════════════════════════════════════════════════════════════════════
# build_ngl_html() used to go straight to st.components.v1.html, which is a
# one-way iframe: Python could draw the scene but the scene could not answer.
# That is why every control had to live in the side panels — anything changed
# inside the viewer was thrown away by the next rerun, and reruns happen on
# every chat message and every widget click.
#
# viewer_component/ is a declared component, so the same generated HTML now
# runs somewhere that can call setComponentValue. The toolbar's pen and style
# menus post an event through window.paroraEmit, it arrives here as the
# component's return value, and handle_viewer_event() folds it into session
# state exactly as the equivalent panel button would.

_VIEWER_DIR = Path(__file__).parent / "viewer_component"
try:
    _viewer_component = st.components.v1.declare_component(
        "parora_viewer", path=str(_VIEWER_DIR))
except Exception:                      # missing directory — fall back below
    _viewer_component = None

# Both fallbacks reach for the CDN, which is exactly what the vendored copy
# exists to avoid, so neither may pass unnoticed: at a venue with no wifi the
# viewer would simply stay empty and nothing would say why.
if _viewer_component is None:
    log.warning("Viewer component not declared (%s): the viewer falls back to "
                "a one-way iframe loading NGL from %s, so it needs network "
                "access.", _VIEWER_DIR, NGL_CDN)
elif not NGL_LOCAL.exists():
    log.warning("Vendored %s is missing from %s: the viewer loads NGL from %s "
                "instead and needs network access. Restore the file.",
                NGL_JS, _VIEWER_DIR, NGL_CDN)


def handle_viewer_event(event) -> bool:
    """
    Apply one edit made inside the viewer.

    Streamlit replays a component's last value on every rerun, so the event
    carries a counter and anything already applied is ignored — otherwise a
    single click would keep re-adding its label for the rest of the session.

    Returns:
        True when session state changed and the page should rerun.
    """
    if not isinstance(event, dict):
        return False
    seq = event.get("n")
    if not isinstance(seq, int) or seq <= st.session_state.viewer_seq:
        return False
    st.session_state.viewer_seq = seq

    kind = event.get("kind", "")
    if kind == "toolbar_open":       # opens a panel: Streamlit-only
        pane = (event.get("top"), event.get("sub"))
        if pane in TOOLBAR_DISPATCH and st.session_state.toolbar_open != pane:
            st.session_state.toolbar_open = pane
            return True
        return False

    changed = apply_viewer_event(event)
    if changed:
        project_autosave_if_changed("viewer")   # S17: a pen edit is part of the project too
    return changed


# ═══════════════════════════════════════════════════════════════════════════════
# Structure manager UI
# ═══════════════════════════════════════════════════════════════════════════════

def _chain_options(path: str) -> list:
    """
    Chain ids present in a structure, for the superposition chain pickers.

    Parsed from the PDB records rather than through MDAnalysis so the picker
    still populates when MDAnalysis is missing — the same reasoning as the
    sequence browser.
    """
    try:
        chains = _load_residues(path, Path(path).stat().st_mtime)
    except Exception:
        return []
    # Keep file order — chain A first — and drop chains with no protein in them,
    # since a superposition is fitted on protein residues.
    return [c for c, residues in chains.items()
            if c != "_" and any(r["kind"] == "protein" for r in residues)]


def _fit_selection(chain: str) -> str:
    """MDAnalysis selection for the whole protein, or one chain of it."""
    return "protein" if chain == "All chains" else f"protein and segid {chain}"


def structure_manager_ui() -> None:
    """
    Load, hide, remove and superpose structures.

    The agent can drive all of this too, but a superposition has parameters a
    language model tends to guess at — which structure moves, which chain to
    fit on, how residues are paired — and getting one of them wrong produces a
    confident-looking, wrong overlay. These widgets set them explicitly.
    """
    st.markdown("#### 🧱 Structures")

    # ── Add another structure ────────────────────────────────────────────────
    a1, a2, a3 = st.columns([3, 1.2, 1.2])
    with a1:
        new_id = st.text_input(
            "Add a structure", value="", key="add_struct_id",
            placeholder="PDB accession (e.g. 1UBQ) or a path to a local .pdb",
            label_visibility="collapsed",
        )
    with a2:
        add_clicked = st.button("➕ Add", key="add_struct_btn",
                                use_container_width=True,
                                help="Load this alongside the structures already open")
    with a3:
        replace_clicked = st.button("↻ Replace", key="replace_struct_btn",
                                    use_container_width=True,
                                    help="Load this as the only structure in the scene")

    if add_clicked or replace_clicked:
        name = new_id.strip()
        if not name:
            st.warning("Enter a PDB accession or a file path first.")
        else:
            if Path(name).exists():
                msg = tool_load_local(name, replace=replace_clicked)
            elif replace_clicked:
                msg = tool_fetch_structure(name)
            else:
                msg = tool_add_structure(name)
            st.session_state.superpose_msg = None
            st.toast(msg)
            st.rerun()

    upload = st.file_uploader("Or upload a .pdb / .cif file", type=["pdb", "ent", "cif"],
                              key="struct_upload", label_visibility="collapsed")
    if upload is not None:
        dest = STRUCTURES_DIR / upload.name
        # Re-uploading the same file on every rerun would otherwise re-register
        # it endlessly; the registry dedupes by label, so only the write repeats.
        dest.write_bytes(upload.getbuffer())
        if not find_structure(Path(upload.name).stem):
            _recolor_for_comparison()
            register_structure(Path(upload.name).stem, dest, source="local")
            st.rerun()

    if not structures():
        return

    # ── Loaded structures ────────────────────────────────────────────────────
    st.caption("Loaded — the active one is what selections and analysis apply to")
    active = st.session_state.active_sid
    for s in structures():
        c0, c1, c2, c3, c4 = st.columns([0.5, 3.4, 1.3, 1.1, 0.7])
        with c0:
            st.markdown(
                f"<div style='width:14px;height:14px;border-radius:50%;margin-top:9px;"
                f"background:{s['color']};box-shadow:0 0 0 1px #8888'></div>",
                unsafe_allow_html=True)
        with c1:
            label = f"**{s['pdb_id']}**"
            if s["fit"]:
                label += f" · fitted on {s.get('fit_reference', '?')} — {s['fit']}"
            elif s["source"] == "local":
                label += " · local file"
            elif s["source"] == "alphafold":
                label += " · AlphaFold predicted model"
            st.markdown(label)
        with c2:
            vis = st.checkbox("Visible", value=s["visible"], key=f"svis_{s['sid']}")
            s["visible"] = vis
        with c3:
            if s["sid"] == active:
                st.caption("active")
            elif st.button("Make active", key=f"sact_{s['sid']}"):
                st.session_state.active_sid = s["sid"]
                _sync_active()
                st.rerun()
        with c4:
            if st.button("🗑", key=f"sdel_{s['sid']}", help=f"Remove {s['pdb_id']}"):
                drop_structure(s["sid"])
                st.rerun()

    # ── Superposition ────────────────────────────────────────────────────────
    if len(structures()) < 2:
        st.caption("Add a second structure to superimpose them.")
        return

    st.divider()
    st.markdown("##### 🎯 Superimpose")
    if not sup.available():
        st.caption("Superposition needs MDAnalysis, which is not importable here.")
        return

    names = [s["pdb_id"] for s in structures()]
    f1, f2, f3 = st.columns(3)
    with f1:
        mobile = st.selectbox("Move this one", names, index=len(names) - 1,
                              key="sp_mobile")
    with f2:
        ref_options = [n for n in names if n != mobile]
        reference = st.selectbox("Onto this one", ref_options, index=0, key="sp_ref")
    with f3:
        method = st.selectbox(
            "Match residues by", sup.methods(), index=0, key="sp_method",
            help="'auto' pairs residues by number and falls back to a sequence "
                 "alignment when the two structures are numbered differently.",
        )

    mob_entry = find_structure(mobile)
    ref_entry = find_structure(reference)
    g1, g2 = st.columns(2)
    with g1:
        mob_chains = ["All chains"] + _chain_options(mob_entry["path"])
        mob_chain = st.selectbox(f"{mobile} — fit on", mob_chains, key="sp_mob_chain")
    with g2:
        ref_chains = ["All chains"] + _chain_options(ref_entry["path"])
        ref_chain = st.selectbox(f"{reference} — fit on", ref_chains, key="sp_ref_chain")

    b1, b2, b3 = st.columns([1.4, 1.4, 2.2])
    with b1:
        if st.button("🎯 Superimpose", key="sp_go", type="primary",
                     use_container_width=True):
            with st.spinner(f"Fitting {mobile} onto {reference}…"):
                tool_superpose(mobile, reference, method,
                               _fit_selection(mob_chain), _fit_selection(ref_chain))
            st.rerun()
    with b2:
        if st.button("↩︎ Undo fits", key="sp_clear", use_container_width=True):
            tool_clear_superposition("all")
            st.rerun()
    with b3:
        # The viewer transforms the component in place, so the only way to get
        # superposed coordinates out of the app is to bake the matrix into a copy.
        if mob_entry.get("matrix"):
            out = STRUCTURES_DIR / f"{mobile}_on_{mob_entry.get('fit_reference', 'ref')}.pdb"
            ok, detail = sup.write_transformed(mob_entry["path"], mob_entry["matrix"], out)
            if ok:
                st.download_button("⬇︎ Superposed .pdb", data=out.read_bytes(),
                                   file_name=out.name, mime="chemical/x-pdb",
                                   key="sp_dl", use_container_width=True)
            else:
                st.caption(detail)

    if st.session_state.superpose_msg:
        st.info(st.session_state.superpose_msg)


# ═══════════════════════════════════════════════════════════════════════════════
# Structure summary UI
# ═══════════════════════════════════════════════════════════════════════════════

def _md_table(headers: list, rows: list) -> str:
    """
    Render a Markdown table.

    Markdown rather than st.dataframe on purpose: the point of this panel is
    that the numbers can be lifted straight out of it, and a Markdown table
    survives a copy-paste into an email, a notebook or a manuscript, while a
    rendered dataframe does not.
    """
    if not rows:
        return ""
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [str(c).replace("|", "\\|") for c in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def structure_summary_ui() -> None:
    """
    Composition report for the active structure: what it holds, in tables.

    Answers the questions people actually open a structure to ask — how many
    residues, which are modified, what the ligands are and which of them are
    only there because of the crystallography — and offers the whole thing as
    CSV, JSON or plain text so it can be pasted into a notebook or a paper.
    """
    entry = active_structure()
    if not entry:
        return
    summary = structure_summary()
    if summary is None:
        st.caption("Could not read this structure's file.")
        return

    t = summary["totals"]

    # ── Overview ─────────────────────────────────────────────────────────────
    if summary.get("title"):
        st.markdown(f"**{summary.get('id') or entry['pdb_id']}** — {summary['title']}")
    meta = []
    if summary.get("method"):
        meta.append(srep.pretty_method(summary["method"]))
    if summary.get("resolution"):
        meta.append(f"{summary['resolution']} Å")
    if summary.get("models", 0) > 1:
        meta.append(f"{summary['models']}-model NMR ensemble (first model counted)")
    if summary.get("organisms"):
        meta.append("; ".join(srep.pretty_organism(o) for o in summary["organisms"]))
    if meta:
        st.caption(" · ".join(meta))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Chains", t["chains"])
    m2.metric("Standard residues", t["standard"],
              help="The 20 standard amino acids")
    m3.metric("Non-standard", t["nonstandard"],
              help="Every residue that is not one of the 20 amino acids — modified "
                   "residues, nucleotides, ligands, cofactors, ions, buffer components. "
                   "Water is counted separately.")
    m4.metric("Ligands + cofactors", t["ligands"] + t["cofactors"],
              help="Copies of bound ligands and cofactors, excluding ions and additives")
    m5.metric("Waters", t["waters"])

    # The one-glance answer, before the tables that back it up.
    st.info(srep.as_brief(summary).split("\n")[-1])

    # ── Chains ───────────────────────────────────────────────────────────────
    st.markdown("**Chains**")
    st.markdown(_md_table(
        ["Chain", "Type", "Residues", "Numbering", "Missing", "Breaks"],
        [[c["chain"], c["type"], c["observed"], f"{c['first']}–{c['last']}",
          c["missing"] if c["missing"] is not None else "—",
          ", ".join(f"{a}→{b}" for a, b, _ in c["gaps"]) or "none"]
         for c in summary["chains"]],
    ))
    if t["missing"]:
        st.caption(f"{t['missing']} residues are in the deposited construct (SEQRES) but "
                   f"have no coordinates — disordered loops and termini that the "
                   f"experiment could not resolve.")

    # ── Standard vs non-standard ─────────────────────────────────────────────
    st.markdown("**Residue composition**")
    breakdown = [["Standard amino acids", t["standard"], "the 20 standard amino acids"]]
    for key, label in srep.NONSTANDARD_KINDS:
        n = sum(e["count"] for e in summary["nonstandard"] if e["kind"] == key)
        if n:
            breakdown.append([label, n, "non-standard"])
    breakdown.append(["Water", t["waters"], "counted separately"])
    st.markdown(_md_table(["Category", "Count", "Counts as"], breakdown))
    st.caption("**Standard** means one of the 20 amino acids. Every other residue — "
               "modified amino acids, nucleotides, ligands, cofactors, ions and buffer "
               "components — is non-standard. Water is counted on its own line so it "
               "does not swamp the total.")

    # ── Non-standard residues ────────────────────────────────────────────────
    if summary["nonstandard"]:
        st.markdown(f"**Non-standard residues ({t['nonstandard']})**")
        st.markdown(_md_table(
            ["Code", "What it is", "Copies", "Chains", "Name"],
            [[e["code"], srep.KIND_LABELS[e["kind"]]
              + (f" (replaces {e['parent']})" if e["kind"] == "modified_aa"
                 and e.get("parent") else ""),
              e["count"], ", ".join(e["chains"]) or "—",
              srep.pretty_chemical(e.get("name", "")) or "—"]
             for e in summary["nonstandard"]],
        ))
        if any(e["kind"] == "additive" for e in summary["nonstandard"]):
            st.caption("Rows marked *Crystallization additive* (glycerol, sulfate, PEG, "
                       "buffers) are there because of how the crystal was grown or frozen, "
                       "not because of the biology. The categories are a curated lookup, "
                       "so check anything surprising against the PDB entry.")
    else:
        st.caption("No non-standard residues — only standard amino acids and water.")

    # ── Export ───────────────────────────────────────────────────────────────
    stem = summary.get("id") or entry["pdb_id"]
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button("⬇︎ CSV", srep.as_csv(summary), f"{stem}_summary.csv",
                           "text/csv", key="sum_csv", use_container_width=True,
                           help="One flat table — opens in Excel or pandas")
    with e2:
        st.download_button("⬇︎ JSON", srep.as_json(summary), f"{stem}_summary.json",
                           "application/json", key="sum_json", use_container_width=True,
                           help="The full report, sequences included")
    with e3:
        st.download_button("⬇︎ Text", srep.as_text(summary), f"{stem}_summary.txt",
                           "text/plain", key="sum_txt", use_container_width=True,
                           help="The same report as plain text")

    with st.expander("Plain-text version (copy-paste)", expanded=False):
        st.code(srep.as_text(summary), language="text")


# ═══════════════════════════════════════════════════════════════════════════════
# Measurement, interaction and highlight UI
# ═══════════════════════════════════════════════════════════════════════════════
# Three separate panels rather than one with nested tabs. "What are the salt
# bridges" and "highlight the binding site" are questions people arrive with,
# and burying them two levels deep behind a control named after distances is
# how a feature ends up invisible.

SPEC_HELP = ("Name residues as `12`, `A/12`, `ARG12`, `12.CA`, a ligand code like "
             "`BEN`, or `1UBQ/A/12` to reach across structures.")


def measurement_ui() -> None:
    """Distances, contact shells and angles between named residues."""
    if not active_structure():
        return
    st.caption(SPEC_HELP)

    tab_dist, tab_contacts, tab_angle, tab_tors = st.tabs(
        ["Distance", "Contacts", "Angle", "Dihedral"])

    with tab_dist:
        d1, d2, d3 = st.columns([2, 2, 1])
        with d1:
            spec_a = st.text_input("From", key="ms_a", placeholder="e.g. HIS57")
        with d2:
            spec_b = st.text_input("To", key="ms_b", placeholder="e.g. ASP102")
        with d3:
            st.write("")
            go = st.button("📏 Measure", key="ms_go", use_container_width=True,
                           type="primary")
        if go:
            if not spec_a.strip() or not spec_b.strip():
                st.warning("Name both residues first.")
            else:
                st.session_state.ms_result = tool_measure_distance(spec_a, spec_b)
                st.rerun()
        if st.session_state.get("ms_result"):
            st.code(st.session_state.ms_result, language="text")

    with tab_contacts:
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            target = st.text_input("Around", key="ms_target", placeholder="e.g. BEN")
        with c2:
            radius = st.slider("Cutoff (Å)", 2.0, 10.0, 4.0, 0.5, key="ms_radius")
        with c3:
            st.write("")
            find = st.button("🔍 Find", key="ms_find", use_container_width=True,
                             type="primary")
        water = st.checkbox("Include water", value=False, key="ms_water")
        if find:
            if not target.strip():
                st.warning("Name a residue or ligand first.")
            else:
                st.session_state.ms_contacts = tool_find_contacts(target, radius, water)
                st.rerun()
        if st.session_state.get("ms_contacts"):
            st.code(st.session_state.ms_contacts, language="text")

    with tab_angle:
        a1, a2, a3, a4 = st.columns([2, 2, 2, 1])
        with a1:
            pa = st.text_input("From", key="ms_ang_a")
        with a2:
            pb = st.text_input("Vertex", key="ms_ang_b")
        with a3:
            pc = st.text_input("To", key="ms_ang_c")
        with a4:
            st.write("")
            go_angle = st.button("📐 Angle", key="ms_ang_go",
                                 use_container_width=True, type="primary")
        if go_angle:
            if not all(x.strip() for x in (pa, pb, pc)):
                st.warning("Name all three residues first.")
            else:
                st.session_state.ms_angle = tool_measure_angle(pa, pb, pc)
                st.rerun()
        if st.session_state.get("ms_angle"):
            st.code(st.session_state.ms_angle, language="text")

    with tab_tors:
        t1, t2, t3, t4, t5 = st.columns([2, 2, 2, 2, 1.2])
        specs = []
        for col, key, label in ((t1, "ms_t_a", "1st"), (t2, "ms_t_b", "2nd"),
                                (t3, "ms_t_c", "3rd"), (t4, "ms_t_d", "4th")):
            with col:
                specs.append(st.text_input(label, key=key))
        with t5:
            st.write("")
            go_tors = st.button("🌀 Torsion", key="ms_t_go",
                                use_container_width=True, type="primary")
        st.caption("Four points, in order along the torsion. Name atoms for a "
                   "backbone angle — phi of residue 57 is `56.C`, `57.N`, "
                   "`57.CA`, `57.C`.")
        if go_tors:
            if not all(x.strip() for x in specs):
                st.warning("Name all four points first.")
            else:
                st.session_state.ms_tors = tool_measure_dihedral(*specs)
                st.rerun()
        if st.session_state.get("ms_tors"):
            st.code(st.session_state.ms_tors, language="text")

    drawn = st.session_state.measurements
    if drawn:
        st.divider()
        st.caption(f"Drawn in the viewer ({len(drawn)}) — white dashed lines")
        for m in drawn:
            r1, r2 = st.columns([6, 1])
            with r1:
                st.markdown(f"`{m['a_label']}` ↔ `{m['b_label']}` — "
                            f"closest {m['closest']:.2f} Å")
            with r2:
                if st.button("✕", key=f"ms_del_{m['id']}", help="Remove this line"):
                    st.session_state.measurements = [
                        x for x in drawn if x["id"] != m["id"]
                    ]
                    st.rerun()
        if st.button("🧹 Clear all measurements", key="ms_clear"):
            st.session_state.measurements = []
            st.rerun()


def interactions_ui() -> None:
    """Detect salt bridges, hydrogen bonds and the rest, and draw them."""
    if not active_structure():
        return
    st.caption("Leave *Around* blank to scan the whole structure, or name a "
               "residue, ligand or chain to see only what it interacts with.")

    i1, i2 = st.columns([2, 2])
    with i1:
        ixn_target = st.text_input(
            "Around (optional)", key="ix_target",
            placeholder="BEN · A/57 · chain B — blank scans everything")
    with i2:
        labels = {ixn.TYPE_LABELS[k]: k for k, _, _ in ixn.INTERACTION_TYPES}
        picked = st.multiselect(
            "Types", list(labels),
            default=[ixn.TYPE_LABELS[k] for k in ixn.DEFAULT_TYPES],
            key="ix_types")
    i3, i4, i5 = st.columns([2, 1.2, 1.2])
    with i3:
        ixn_radius = st.slider("Override cutoff (Å) — 0 keeps the standard criteria",
                               0.0, 8.0, 0.0, 0.5, key="ix_radius")
    with i4:
        ixn_water = st.checkbox("Include water", value=False, key="ix_water")
    with i5:
        st.write("")
        scan = st.button("🔗 Find interactions", key="ix_go",
                         use_container_width=True, type="primary")
    if scan:
        st.session_state.interaction_msg = tool_find_interactions(
            ixn_target, ",".join(labels[p] for p in picked), ixn_radius, ixn_water)
        st.rerun()

    if st.session_state.get("interaction_msg"):
        st.code(st.session_state.interaction_msg, language="text")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🎨 Highlight these residues", key="ix_hl",
                         use_container_width=True):
                tool_highlight("interactions", "ball+stick", "element")
                st.rerun()
        with b2:
            if st.button("🧹 Clear interaction lines", key="ix_clear",
                         use_container_width=True):
                st.session_state.interactions = []
                st.session_state.interaction_msg = None
                st.rerun()


def highlight_ui() -> None:
    """Highlight residues, a ligand or a region, and zoom to them."""
    if not active_structure():
        return
    st.caption(SPEC_HELP)

    h1, h2, h3, h4 = st.columns([2.4, 1.4, 1.4, 1])
    with h1:
        hl_target = st.text_input(
            "Highlight", key="hl_target",
            placeholder="57 · A/57 · BEN · 57, 102, 195 · 100-120")
    with h2:
        hl_style = st.selectbox("Style", NGL_REP_TYPES,
                                index=NGL_REP_TYPES.index("ball+stick"),
                                key="hl_style")
    with h3:
        hl_color = st.selectbox("Colour", list(NGL_COLOR_SCHEMES), key="hl_color")
    with h4:
        st.write("")
        hl_go = st.button("🎨 Show", key="hl_go", use_container_width=True,
                          type="primary")
    if hl_go:
        if not hl_target.strip():
            st.warning("Name what to highlight first.")
        else:
            st.toast(tool_highlight(hl_target, hl_style,
                                    NGL_COLOR_SCHEMES[hl_color]))
            st.rerun()
    st.caption("A range like `100-120` highlights the whole stretch; "
               "`interactions` highlights every residue from the last scan.")


# ═══════════════════════════════════════════════════════════════════════════════
# Representation manager UI
# ═══════════════════════════════════════════════════════════════════════════════

def _color_label(value: str) -> str:
    """Reverse-lookup a display label for a stored NGL colour value."""
    for label, val in NGL_COLOR_SCHEMES.items():
        if val == value:
            return label
    return value


SCOPE_ALL = "All structures"


def _scope_labels() -> list:
    """Choices for a layer's structure scope, all-structures first."""
    return [SCOPE_ALL] + [s["pdb_id"] for s in structures()]


def _scope_to_sid(label: str):
    """Turn a scope label back into a sid, or None for 'All structures'."""
    if label == SCOPE_ALL:
        return None
    s = find_structure(label)
    return s["sid"] if s else None


def _sid_to_scope(sid) -> str:
    """Turn a stored sid back into its scope label."""
    if not sid:
        return SCOPE_ALL
    s = find_structure(sid)
    return s["pdb_id"] if s else SCOPE_ALL


def representation_manager_ui() -> None:
    """
    Direct controls for the representation stack.

    The agent can also manipulate representations, but it is a language model
    and will sometimes pick the wrong tool or argument. These widgets write to
    st.session_state.representations directly, so changing a style never
    depends on the model interpreting a sentence correctly.
    """
    _ensure_rep_ids()

    st.markdown("#### 🎨 Representations")

    # ── One-click scenes ─────────────────────────────────────────────────────
    st.caption("Quick styles — these replace the whole stack")
    preset_names = list(REP_PRESETS.keys())
    for row_start in range(0, len(preset_names), 4):
        cols = st.columns(4)
        for col, name in zip(cols, preset_names[row_start:row_start + 4]):
            with col:
                if st.button(name, key=f"preset_{name}", use_container_width=True):
                    st.session_state.representations = [
                        dict(r, id=uuid.uuid4().hex[:8], visible=True)
                        for r in REP_PRESETS[name]
                    ]
                    st.rerun()

    st.divider()

    # ── Add a layer ──────────────────────────────────────────────────────────
    # The structure column only appears with more than one structure loaded:
    # with a single one, "All structures" and its name mean the same thing and
    # the extra control is just noise.
    multi = len(structures()) > 1
    st.caption("Add a layer")
    if multi:
        a1, a2, a3, a5, a4 = st.columns([2, 2, 2, 1.6, 1])
    else:
        a1, a2, a3, a4 = st.columns([2, 2, 2, 1])
        a5 = None
    with a1:
        new_type = st.selectbox("Style", NGL_REP_TYPES, key="add_rep_type")
    with a2:
        # Named selections made by the agent are offered alongside the presets.
        sel_options = list(SELECTION_PRESETS.keys())
        sel_options += [f"★ {n}" for n in st.session_state.selections.keys()]
        sel_options.append("✏️ Custom…")
        sel_choice = st.selectbox("Selection", sel_options, key="add_rep_sel")
    with a3:
        new_color_label = st.selectbox("Colour", list(NGL_COLOR_SCHEMES.keys()),
                                       key="add_rep_color")
    if a5 is not None:
        with a5:
            scope_choice = st.selectbox("Structure", _scope_labels(),
                                        key="add_rep_scope")
    else:
        scope_choice = SCOPE_ALL
    with a4:
        st.write("")
        add_clicked = st.button("➕ Add", key="add_rep_btn", use_container_width=True)

    custom_sel = ""
    if sel_choice == "✏️ Custom…":
        custom_sel = st.text_input(
            "Custom NGL selection", value="",
            placeholder="e.g. :A and 50-80, or ATP, or @1,2,3",
            key="add_rep_custom",
        )
    new_opacity = st.slider("Opacity", 0.0, 1.0, 1.0, 0.05, key="add_rep_opacity")

    if add_clicked:
        if sel_choice == "✏️ Custom…":
            selection = custom_sel.strip()
        elif sel_choice.startswith("★ "):
            selection = st.session_state.selections.get(sel_choice[2:], "all")
        else:
            selection = SELECTION_PRESETS[sel_choice]

        if not selection:
            st.warning("Enter a custom selection first.")
        else:
            add_representation(new_type, selection,
                               NGL_COLOR_SCHEMES[new_color_label],
                               transparency=1.0 - new_opacity,
                               sid=_scope_to_sid(scope_choice))
            st.rerun()

    # ── Active layers ────────────────────────────────────────────────────────
    reps = [r for r in st.session_state.representations if not r.get("_preview")]
    if not reps:
        st.info("No representations. Pick a quick style or add a layer above.")
        return

    st.divider()
    st.caption(f"Active layers ({len(reps)}) — edits apply immediately")

    to_delete = None
    for i, rep in enumerate(reps):
        rid = rep["id"]
        if multi:
            c0, c1, c2, c3, c4, c6, c5 = st.columns([0.6, 2, 2.6, 2, 2, 1.6, 0.6])
        else:
            c0, c1, c2, c3, c4, c5 = st.columns([0.6, 2, 2.6, 2, 2, 0.6])
            c6 = None

        with c0:
            st.write("")
            visible = st.checkbox(
                "👁", value=rep.get("visible", True), key=f"vis_{rid}",
                help="Show or hide this layer without deleting it",
                label_visibility="collapsed",
            )
        with c1:
            rtype = st.selectbox(
                "Style", NGL_REP_TYPES,
                index=NGL_REP_TYPES.index(rep["type"]) if rep["type"] in NGL_REP_TYPES else 0,
                key=f"type_{rid}", label_visibility="collapsed",
            )
        with c2:
            rsel = st.text_input(
                "Selection", value=rep["selection"], key=f"sel_{rid}",
                label_visibility="collapsed",
            )
        with c3:
            labels = list(NGL_COLOR_SCHEMES.keys())
            current = _color_label(rep.get("color", "element"))
            rcolor_label = st.selectbox(
                "Colour", labels,
                index=labels.index(current) if current in labels else 0,
                key=f"color_{rid}", label_visibility="collapsed",
            )
        with c4:
            ropacity = st.slider(
                "Opacity", 0.0, 1.0,
                round(1.0 - float(rep.get("transparency", 0.0)), 2), 0.05,
                key=f"op_{rid}", label_visibility="collapsed",
            )
        if c6 is not None:
            with c6:
                labels = _scope_labels()
                current_scope = _sid_to_scope(rep.get("sid"))
                rscope = st.selectbox(
                    "Structure", labels,
                    index=labels.index(current_scope) if current_scope in labels else 0,
                    key=f"scope_{rid}", label_visibility="collapsed",
                )
        else:
            rscope = None
        with c5:
            st.write("")
            if st.button("🗑", key=f"del_{rid}", help="Remove this layer"):
                to_delete = i

        # Write the widget values straight back into session state.
        rep.update({
            "visible": visible, "type": rtype, "selection": rsel.strip() or "all",
            "color": NGL_COLOR_SCHEMES[rcolor_label],
            "transparency": round(1.0 - ropacity, 3),
        })
        if rscope is not None:
            rep["sid"] = _scope_to_sid(rscope)

    if to_delete is not None:
        victim = reps[to_delete]["id"]
        st.session_state.representations = [
            r for r in st.session_state.representations if r.get("id") != victim
        ]
        st.rerun()

    d1, d2 = st.columns(2)
    with d1:
        if st.button("🧹 Clear all layers", use_container_width=True):
            st.session_state.representations = []
            st.rerun()
    with d2:
        if st.button("👁 Toggle all visibility", use_container_width=True):
            any_hidden = any(not r.get("visible", True) for r in reps)
            for r in reps:
                r["visible"] = any_hidden
            st.rerun()


@st.cache_data(show_spinner=False)
def _load_residues(pdb_path: str, mtime: float, schema: int = squ.SCHEMA_VERSION):
    """
    Parse and cache a structure's residues.

    mtime busts the cache on edit, schema on a change to the shape
    parse_structure_residues returns — see _cached_summary for why the second
    one is needed.
    """
    return squ.parse_structure_residues(pdb_path)


def sequence_browser_ui() -> None:
    """
    Sequence viewer and residue picker.

    Lists the residues actually present in the coordinates, with their real
    deposited numbering, so the user can read off which residues they want and
    turn them into a named selection without guessing at numbering. Selections
    made here land in st.session_state.selections, which is the same place the
    agent's `select` tool writes, so they immediately appear in the
    representation manager's selection dropdown.
    """
    path = st.session_state.pdb_path
    if not path or not Path(path).exists():
        return

    try:
        chains = _load_residues(path, Path(path).stat().st_mtime)
    except Exception as e:
        st.warning(f"Could not read sequence from {Path(path).name}: {e}")
        return
    if not chains:
        st.info("No residues found in this structure.")
        return

    # ── Chain picker, labelled with what each chain actually contains ────────
    labels = {}
    for cid, residues in chains.items():
        c = squ.chain_summary(residues)
        bits = []
        if c["protein"]:
            bits.append(f"{c['protein']} aa")
        if c["nucleic"]:
            bits.append(f"{c['nucleic']} nt")
        if c["hetero"]:
            bits.append(f"{c['hetero']} het")
        if c["water"]:
            bits.append(f"{c['water']} wat")
        labels[f"Chain {cid} — {', '.join(bits) or 'empty'}"] = cid

    chosen_label = st.selectbox("Chain", list(labels.keys()), key="seq_chain")
    chain_id = labels[chosen_label]
    residues = chains[chain_id]
    polymer = [r for r in residues if r["kind"] in ("protein", "nucleic")]

    # ── The sequence itself ─────────────────────────────────────────────────
    lines = squ.format_sequence_lines(polymer)
    if lines:
        lo, hi = polymer[0]["resseq"], polymer[-1]["resseq"]
        st.caption(
            f"Residues {lo}–{hi} as deposited. The number at the start of each "
            "row is that row's first residue — use these numbers below."
        )
        st.code("\n".join(lines), language=None)
    else:
        st.caption("This chain has no polymer residues.")

    # ── Ligands and other hetero groups, which are usually what gets picked ──
    het = [r for r in residues if r["kind"] == "hetero"]
    if het:
        st.caption("Hetero groups in this chain (click a button to select one)")
        hcols = st.columns(min(len(het), 6))
        for col, r in zip(hcols, het[:6]):
            with col:
                tag = f"{r['resname']}{r['resseq']}"
                if st.button(tag, key=f"het_{chain_id}_{r['resseq']}",
                             use_container_width=True):
                    name = tag.lower()
                    st.session_state.selections[name] = squ.ranges_to_ngl(
                        [(r["resseq"], r["resseq"])], chain_id)
                    st.session_state.camera_target = st.session_state.selections[name]
                    add_representation("ball+stick",
                                       st.session_state.selections[name],
                                       "element", 0.0,
                                       sid=st.session_state.active_sid)
                    st.rerun()

    # ── Build a selection from residue numbers ──────────────────────────────
    st.markdown("**Select residues**")
    if polymer:
        lo, hi = polymer[0]["resseq"], polymer[-1]["resseq"]
        rng = st.slider("Residue range", int(lo), int(hi),
                        (int(lo), int(min(lo + 20, hi))), key="seq_range")
    else:
        rng = None

    spec = st.text_input(
        "…or type specific residues (overrides the slider)",
        value="", placeholder="e.g. 74-80, 95, 100-110", key="seq_spec",
    )

    ranges, errors = squ.parse_residue_spec(spec) if spec.strip() else ([], [])
    if errors:
        st.warning("Could not read: " + ", ".join(errors))
    if not ranges and rng:
        ranges = [(rng[0], rng[1])]

    picked = squ.residues_in_ranges(residues, ranges)
    ngl_sel = squ.ranges_to_ngl(ranges, chain_id)

    if picked:
        preview = "".join(r["one"] for r in picked if r["kind"] != "water")[:60]
        st.caption(f"{len(picked)} residue(s) · NGL selection `{ngl_sel}`"
                   + (f" · {preview}" if preview else ""))
    else:
        st.caption("No residues match that specification.")

    # Live highlight. The viewer is built after this function runs, so the
    # preview layer appears in the same interaction that changed the picker.
    live = st.checkbox("Highlight this selection in the viewer", value=True,
                       key="seq_live")
    st.session_state.representations = [
        r for r in st.session_state.representations if not r.get("_preview")
    ]
    if live and picked:
        st.session_state.representations.append({
            "id": "preview", "type": "licorice", "selection": ngl_sel,
            "color": "magenta", "transparency": 0.0, "visible": True,
            "sid": st.session_state.active_sid, "_preview": True,
        })

    s1, s2, s3 = st.columns([2, 1, 1])
    with s1:
        sel_name = st.text_input("Name", value=f"sel_{chain_id}{ranges[0][0] if ranges else ''}",
                                 key="seq_name", label_visibility="collapsed")
    with s2:
        save = st.button("💾 Save selection", key="seq_save", use_container_width=True)
    with s3:
        showit = st.button("👁 Show + zoom", key="seq_show", use_container_width=True)

    if (save or showit) and picked:
        name = (sel_name or f"sel_{chain_id}").strip()
        st.session_state.selections[name] = ngl_sel
        if showit:
            add_representation("licorice", ngl_sel, "element", 0.0,
                               sid=st.session_state.active_sid)
            st.session_state.camera_target = ngl_sel
        st.rerun()
    elif (save or showit) and not picked:
        st.warning("Nothing selected — adjust the range or specification first.")


# ═══════════════════════════════════════════════════════════════════════════════
# PyMOL ray-tracing UI
# ═══════════════════════════════════════════════════════════════════════════════

def label_ui() -> None:
    """
    Pin text onto regions of the structure, for figures that read on their own.

    A colour key tells someone which colour is which; it does not tell them
    that the middle third of the picture is the part inside the membrane. This
    panel writes that on the picture. The target vocabulary is deliberately the
    same as the measurement tools' — a residue is named the same way here as
    everywhere else — plus the three membrane slabs, which only appear for a
    structure that has been oriented and so has bilayer planes to be relative to.
    """
    st.markdown("#### 🏷️ Labels")
    st.caption("Write a name onto a domain, a residue range or a chain, so the "
               "figure can be read without a key.")

    entry = active_structure()
    if not entry:
        st.info("Load a structure first.")
        return

    names = [x["pdb_id"] for x in structures()]
    c1, c2 = st.columns([1.4, 1])
    with c1:
        which = st.selectbox("Structure", names,
                             index=names.index(entry["pdb_id"]) if entry["pdb_id"] in names else 0,
                             key="lbl_struct")
    target_entry = find_structure(which) or entry
    planes = _structure_planes(target_entry)
    with c2:
        if planes:
            st.caption(f"Bilayer at z {planes[0]:.1f} → {planes[1]:.1f} Å "
                       f"({planes[1] - planes[0]:.1f} Å thick)")
        else:
            st.caption("No bilayer planes — orient it under Simulate → Membrane "
                       "to unlock the membrane targets.")

    presets = ["Custom…"]
    if planes:
        presets = ["Transmembrane (TM)", "Extracellular", "Intracellular"] + presets

    p1, p2 = st.columns([1.2, 1.6])
    with p1:
        preset = st.selectbox("Region", presets, key="lbl_preset")
    defaults_for = {
        "Transmembrane (TM)": ("TM", "transmembrane", 30.0),
        "Extracellular":      ("extracellular", "extracellular", 30.0),
        "Intracellular":      ("intracellular", "intracellular", 30.0),
    }
    d_text, d_target, d_offset = defaults_for.get(preset, ("", "", 30.0))
    with p2:
        if preset == "Custom…":
            target = st.text_input("What to label", value="", key="lbl_target",
                                   placeholder="100-250, A/100-250, chain A, ARG12")
        else:
            target = d_target
            st.text_input("What to label", value=d_target, key="lbl_target_ro",
                          disabled=True)

    t1, t2, t3 = st.columns([2, 1.2, 1.2])
    with t1:
        text = st.text_input("Label text", value=d_text, key="lbl_text",
                             placeholder="e.g. TM, NBD1, catalytic site")
    with t2:
        color = st.selectbox("Colour", list(LABEL_COLORS.keys()), key="lbl_color")
    with t3:
        offset = st.number_input("Push out (Å)", 0.0, 120.0, float(d_offset), 5.0,
                                 key="lbl_offset",
                                 help="Moves the text away from the centre of the "
                                      "region so it is not hidden inside the "
                                      "structure. 0 pins it exactly on the region.")

    if st.button("➕ Add label", key="lbl_add", type="primary",
                 disabled=not (text.strip() and target.strip())):
        st.session_state.label_msg = tool_add_label(
            text, target, target_entry["pdb_id"], color, offset)
        st.rerun()

    if st.session_state.label_msg:
        msg = st.session_state.label_msg
        (st.success if as_tool_result(msg).ok else st.warning)(msg)

    rows = st.session_state.annotations
    if not rows:
        st.caption("No labels yet.")
        return

    st.divider()
    st.markdown(f"**{len(rows)} label(s)**")
    for a in list(rows):
        owner = find_structure(a["sid"])
        r1, r2, r3 = st.columns([2.6, 1, 0.6])
        with r1:
            st.markdown(
                f'<span style="color:{a["color"]};font-weight:600">{a["text"]}</span>'
                f' — {a["desc"] or a["target"]}', unsafe_allow_html=True)
        with r2:
            st.caption(owner["pdb_id"] if owner else "structure gone")
        with r3:
            if st.button("✕", key=f"lbl_del_{a['id']}", help="Remove this label"):
                st.session_state.annotations = [
                    x for x in st.session_state.annotations if x["id"] != a["id"]]
                st.session_state.label_msg = None
                st.rerun()

    if st.button("Clear all labels", key="lbl_clear"):
        st.session_state.annotations = []
        st.session_state.label_msg = None
        st.rerun()


def render_ui() -> None:
    """
    Ray-trace the active structure with PyMOL for a publication figure.

    This is a re-render, not a screenshot, and the difference is worth stating
    plainly in the UI: PyMOL rebuilds the scene from the representation stack
    in its own renderer, with its own camera and its own idea of what
    "spectrum" or "hydrophobicity" colouring looks like. It will not match the
    viewer pixel for pixel and cannot be made to. The viewer's own 📷 PNG
    button is the export that does match.
    """
    st.info(
        "**This re-renders the scene in PyMOL — it will not look identical to "
        "the viewer.** The camera angle, the shading and the exact colours of "
        "the by-residue and by-property schemes are PyMOL's, not NGL's, and "
        "interaction dashes and measurements are not carried over.\n\n"
        "For a picture of **exactly** what you see on screen, use the "
        "**📷 PNG** button in the viewer's toolbar — that is NGL exporting its "
        "own canvas at 3× resolution. Use this tab when you want ray-traced "
        "shadows and ambient occlusion for a figure, and are happy to set the "
        "view up again here."
    )
    if len(structures()) > 1:
        st.caption(
            f"It also renders the **active** structure only "
            f"(`{st.session_state.pdb_id}`), with its superposition applied, "
            f"while the viewer shows all {len(structures())} together."
        )
    if not PYMOL_AVAILABLE:
        st.caption(
            "PyMOL backend not found. Set `PYMOL_PYTHON` to an interpreter that "
            "can `import pymol2` (e.g. a conda env with `pymol-open-source`)."
        )
    else:
        rc1, rc2, rc3 = st.columns([2, 2, 1])
        with rc1:
            quality = st.selectbox(
                "Quality", ["draft", "publication"], index=0, key="render_quality",
                help="Draft renders in seconds. Publication enables fine cartoon "
                     "sampling, surface quality and ambient occlusion — minutes, "
                     "especially with a transparent surface.",
            )
        with rc2:
            res = st.selectbox(
                "Resolution", ["1200x900", "1600x1200", "2400x1800", "900x700"],
                index=0, key="render_res",
            )
        with rc3:
            st.write("")
            go = st.button("Render", type="primary", key="render_btn")

        if go:
            w, h = (int(x) for x in res.split("x"))
            with st.spinner("Ray tracing with PyMOL — this can take a while..."):
                tool_render_image(quality=quality, width=w, height=h)
            st.rerun()

        if st.session_state.render_msg:
            if st.session_state.render_path:
                st.success(st.session_state.render_msg)
            else:
                st.error(st.session_state.render_msg)

        png = st.session_state.render_path
        if png and Path(png).exists():
            st.image(png, use_container_width=True)
            with open(png, "rb") as fh:
                st.download_button(
                    "⬇️ Download PNG", fh.read(),
                    file_name=Path(png).name, mime="image/png",
                    key="render_dl",
                )
            st.caption(pymol_render.describe_backend())


# ═══════════════════════════════════════════════════════════════════════════════
# Preparation UI
# ═══════════════════════════════════════════════════════════════════════════════

ISSUE_ICONS = {"blocker": "🛑", "warn": "⚠️", "note": "ℹ️"}


def prepare_ui() -> None:
    """
    Clean a deposited structure into something a simulation can start from.

    The panel follows the order the decisions actually have to be made in:
    what is wrong with this file, which state of it do you mean, what is the
    structure for, and only then the fine control. The diagnosis comes first
    because most of these problems are invisible until something downstream
    fails in a way that does not mention them — twenty NMR states become one
    silently, an alternate conformation becomes a clash, a glycerol becomes a
    ligand in someone's binding-site analysis.
    """
    st.markdown("#### 🧼 Prepare")
    st.caption("Keep one state of an NMR ensemble, resolve alternate conformations, "
               "drop the crystallography, add hydrogens — and see what still needs "
               "deciding before Amber or Rosetta will do anything sensible with it.")

    if not structures():
        st.info("Load a structure first.")
        return

    names = [x["pdb_id"] for x in structures()]
    active = st.session_state.active_sid
    index = next((i for i, x in enumerate(structures()) if x["sid"] == active), 0)
    target = st.selectbox("Structure", names, index=index, key="prep_target")
    entry, finding = inspection_for(target)
    if not finding:
        st.caption("Could not read this structure's file.")
        return

    # ── What is wrong with it ────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("States", finding["models"],
              help="Models in the file. An NMR entry is an ensemble.")
    m2.metric("Residues", finding["residues"])
    m3.metric("Waters", finding["waters"])
    m4.metric("Hydrogens", finding["hydrogens"])
    m5.metric("Alt. conformations", finding["altloc_residues"],
              help="Residues modelled in more than one position.")

    if finding["issues"]:
        blockers = sum(1 for i in finding["issues"] if i["level"] == "blocker")
        with st.expander(
                f"{len(finding['issues'])} thing(s) to look at"
                + (f" — {blockers} would break a simulation" if blockers else ""),
                expanded=bool(blockers)):
            for issue in finding["issues"]:
                st.markdown(f"{ISSUE_ICONS[issue['level']]} **{issue['title']}**")
                st.caption(issue["detail"])
    else:
        st.success("Nothing obvious needs fixing before simulation.")

    # ── Which state ──────────────────────────────────────────────────────────
    model = None
    if finding["models"] > 1:
        st.markdown("**Which state to keep**")
        ids = finding["model_ids"]
        rep = finding.get("representative_model")
        default = ids.index(rep) if rep in ids else 0
        c1, c2 = st.columns([1, 3])
        with c1:
            model = st.selectbox("Model", ids, index=default, key="prep_model")
        with c2:
            if rep:
                st.caption(f"The depositors nominated model {rep} as the best "
                           "representative conformer. The states are otherwise "
                           "equally valid — they are the spread of the data, not "
                           "a ranking, so if the question is about flexibility, "
                           "the answer is the ensemble and not any one of them.")
            else:
                st.caption("The states are equally valid; this entry nominates no "
                           "representative. Model 1 is the convention, and every "
                           "tool that does not ask uses it.")

    # ── What for ─────────────────────────────────────────────────────────────
    st.markdown("**What is it for**")
    keys = list(prp.PROFILES)
    labels = [prp.PROFILES[k]["label"] for k in keys]
    choice = st.selectbox("Profile", labels, key="prep_profile")
    profile = keys[labels.index(choice)]
    st.caption(prp.PROFILES[profile]["note"])

    settings = {k: v for k, v in prp.PROFILES[profile].items()
                if k not in ("label", "note")}

    with st.expander("Fine control", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            settings["keep_waters"] = st.checkbox(
                "Keep waters", value=settings["keep_waters"], key="prep_wat")
            settings["keep_ions"] = st.checkbox(
                "Keep ions", value=settings["keep_ions"], key="prep_ion")
            settings["keep_ligands"] = st.checkbox(
                "Keep ligands and cofactors", value=settings["keep_ligands"],
                key="prep_lig")
        with c2:
            settings["keep_additives"] = st.checkbox(
                "Keep crystallisation additives", value=settings["keep_additives"],
                key="prep_add",
                help="Glycerol, PEG, sulfate, buffer components — there because of "
                     "how the crystal was grown, not because of the biology.")
            settings["mse_to_met"] = st.checkbox(
                "Selenomethionine → methionine", value=settings["mse_to_met"],
                key="prep_mse")
            settings["cys_to_cyx"] = st.checkbox(
                "Rename disulfide cysteines to CYX", value=settings["cys_to_cyx"],
                key="prep_cyx", help="Amber naming. tleap will not form the bond "
                                     "between two residues called CYS.")
        with c3:
            settings["altloc"] = st.selectbox(
                "Alternate conformations", ["occupancy", "first", "A", "B", "keep"],
                index=0, key="prep_alt",
                help="'occupancy' keeps the best-occupied conformation of each atom, "
                     "which is what the crystallographer would pick.")
            settings["renumber"] = st.checkbox(
                "Renumber residues from 1", value=settings["renumber"],
                key="prep_renum",
                help="Needed for the generated leap script's disulfide bonds to "
                     "land on the right residues. The original numbering is kept "
                     "in the mapping table you can download below.")
        chain_ids = sorted({c["chain"] for c in (finding["chains"] or [])})
        chosen_chains = st.multiselect(
            "Chains to keep (all if empty)", chain_ids, default=[], key="prep_chains")

    h1, h2 = st.columns([1.4, 2.6])
    with h1:
        add_h = st.checkbox("Add hydrogens (reduce)", key="prep_addh",
                            disabled=not prp.reduce_available())
    with h2:
        if prp.reduce_available():
            st.caption("`reduce` places them and picks the flip state of every "
                       "Asn, Gln and His to satisfy hydrogen bonding — the part "
                       "that geometry alone gets wrong.")
        else:
            st.caption("`reduce` was not found; it comes with AmberTools.")

    # ── Run ──────────────────────────────────────────────────────────────────
    if st.button("🧼 Prepare structure", key="prep_go", type="primary"):
        with st.spinner(f"Preparing {target}…"):
            record, err = prepare_structure(
                target, profile, model=model,
                chains=chosen_chains or None, add_h=add_h,
                **{k: v for k, v in settings.items()
                   if k in ("keep_waters", "keep_ions", "keep_ligands",
                            "keep_additives", "mse_to_met", "cys_to_cyx",
                            "altloc", "renumber", "hydrogens")})
        if err:
            st.session_state.prepare_msg = err
        else:
            label = f"{target}_prep"
            reg = register_structure(label, record["path"], source="local")
            if entry["sid"] != reg["sid"]:
                entry["visible"] = False
            st.session_state.prepare_msg = (
                f"Prepared {target} and loaded it as {label}; {target} itself is "
                f"hidden so the two do not overlap.")
        st.rerun()

    if st.session_state.prepare_msg:
        st.info(st.session_state.prepare_msg)

    record = st.session_state.prepared.get(target)
    if not record:
        # Preparing makes the cleaned copy the active structure, so coming back
        # to this tab usually lands on the copy rather than the original it was
        # made from. Match on the file so the report and the downloads are
        # still here either way.
        here = Path(entry["path"]).resolve()
        record = next((r for r in st.session_state.prepared.values()
                       if Path(r["path"]).resolve() == here), None)
    if not record:
        return

    # ── What came out ────────────────────────────────────────────────────────
    st.divider()
    st.markdown(f"**Prepared — {Path(record['path']).name}**")
    st.code(prp.report_text(record["report"]), language="text")
    for note in record["report"].get("notes", []):
        st.warning(note)

    engine = "rosetta" if record["profile"] == "rosetta" else "amber"
    st.markdown(f"**Ready for {engine.title()}?**")
    for check in prp.readiness(record["finding"], engine):
        st.markdown(("✅ " if check["ok"] else "⚠️ ") + check["text"])
        if check["detail"]:
            st.caption(check["detail"])

    d1, d2, d3 = st.columns(3)
    stem = Path(record["path"]).stem
    with d1:
        st.download_button("⬇︎ Prepared .pdb", Path(record["path"]).read_bytes(),
                           f"{stem}.pdb", "chemical/x-pdb", key="prep_dl",
                           use_container_width=True)
    with d2:
        if engine == "amber":
            script = prp.tleap_script(record["path"], record["finding"])
            st.download_button("⬇︎ tleap script", script, f"{stem}.leap",
                               "text/plain", key="prep_leap",
                               use_container_width=True,
                               help="loadpdb, the disulfide bond commands, "
                                    "solvation and saveamberparm")
    with d3:
        mapping = record["report"].get("renumber_map") or []
        if mapping:
            text = "chain\toriginal\ticode\tnew\n" + "\n".join(
                f"{c}\t{old}\t{icode}\t{new}" for c, old, icode, new in mapping)
            st.download_button("⬇︎ Numbering map", text, f"{stem}_numbering.tsv",
                               "text/tab-separated-values", key="prep_map",
                               use_container_width=True,
                               help="Original residue numbers against the new ones, "
                                    "so results can be reported in the numbering "
                                    "everyone else uses.")

    if engine == "amber":
        with st.expander("The generated tleap script", expanded=False):
            st.code(prp.tleap_script(record["path"], record["finding"]),
                    language="text")

    st.caption("Next: the **Membrane** tab embeds the prepared structure in a "
               "bilayer — start it from the prepared copy, not the original.")


# ═══════════════════════════════════════════════════════════════════════════════
# Quantum chemistry UI
# ═══════════════════════════════════════════════════════════════════════════════

def _region_centre_ui(entry: dict, key_prefix: str,
                      include_water: bool = False) -> tuple:
    """
    The shared "what is the centre, and how far out" controls.

    Returns (centre codes, [(key, resname, distance)], selected keys).
    """
    candidates = sim.ligand_candidates(entry["path"])
    codes = [c["code"] for c in candidates]
    c1, c2 = st.columns([1.4, 1.6])
    with c1:
        centre = st.selectbox(
            "Centre on", codes or ["— no ligand in this structure —"],
            key=f"{key_prefix}_centre",
            help="The molecule the region is built around. Usually the ligand.")
    with c2:
        radius = st.slider("Include residues within (Å)", 0.0, 12.0, 4.0, 0.5,
                           key=f"{key_prefix}_radius",
                           help="Measured atom to atom. 3–4 Å is the first "
                                "contact shell; beyond about 6 Å a QM region "
                                "grows faster than it gets better.")
    if not codes:
        st.caption("No ligand here to centre on. Prepare a structure that keeps "
                   "its ligand, or pick residues by hand below.")
        return [], [], []

    near = qm.residues_near(entry["path"], center_codes=[centre], radius=radius) \
        if radius > 0 else []
    labels = {}
    for key, resname, distance in near:
        labels[f"{resname} {key[1]}{key[2]} · {distance} Å"] = key
    default = list(labels)
    chosen = st.multiselect(f"{len(near)} residues within {radius} Å — "
                            "untick anything you do not want",
                            list(labels), default=default,
                            key=f"{key_prefix}_residues")
    return [centre], near, [labels[c] for c in chosen]


def quantum_ui() -> None:
    """
    Cut a QM model out of the structure and write the input file.

    The panel is arranged around the two things that decide whether the
    calculation means anything — what is in the region and what its charge is —
    rather than around the level of theory, which is the part everyone
    remembers to check anyway.
    """
    st.markdown("#### 🔬 Quantum mechanics")
    st.caption("Take the ligand, or the ligand and the residues around it, out of "
               "the structure as a cluster model — hydrogens added where bonds "
               "were cut — and write a Gaussian, ORCA or Psi4 input.")

    if not structures():
        st.info("Load and prepare a structure first.")
        return
    name, entry = _simulation_target("qm")
    if not entry:
        return

    finding = prp.inspect(entry["path"])
    if not finding["hydrogens"]:
        st.warning("This structure has no hydrogens. A QM calculation on heavy "
                   "atoms alone is meaningless — go back to **Prepare** and add "
                   "them before cutting a region out of it.")

    st.markdown("**1 · The region**")
    codes, near, chosen = _region_centre_ui(entry, "qm", include_water=True)
    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("Include", ["Side chains only", "Whole residues"],
                        horizontal=True, key="qm_mode",
                        help="Side chains cut at the Cα–Cβ bond are the usual "
                             "cluster model: the backbone is rarely what the "
                             "chemistry is about and it roughly triples the cost.")
    with c2:
        st.caption("Waters are offered in the residue list above when they are "
                   "within the cutoff — a water bridging the ligand and the "
                   "protein is part of the chemistry, and the rest are not.")

    if st.button("✂️ Build the region", key="qm_build", type="primary",
                 disabled=not codes):
        build_qm_region(name, entry, codes, chosen, mode == "Side chains only")
        st.rerun()

    region = st.session_state.qm_region
    if not region or region.get("name") != name:
        return

    st.divider()
    st.markdown("**2 · What came out**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Atoms", len(region["atoms"]))
    m2.metric("Residues", len(region["residues"]))
    m3.metric("Link atoms", len(region["links"]),
              help="Hydrogens standing in for the bonds that were cut.")
    m4.metric("Charge", f"{region['charge']:+d}")
    st.code(qm.region_report(region), language="text")
    for warning in region["warnings"]:
        st.warning(warning)

    v1, v2 = st.columns([1, 3])
    with v1:
        if st.button("👁 Show it", key="qm_show", use_container_width=True):
            path = qm.region_pdb(region, SIMULATIONS_DIR / f"{name}_qm_region.pdb")
            reg = register_structure(f"{name}_QM", path, source="local")
            add_representation("ball+stick", "all", "element", 0.0, reg["sid"])
            st.rerun()
    with v2:
        st.caption("Worth looking at before spending anything on it: a residue "
                   "half in, or a link atom inside a ring, is obvious in three "
                   "dimensions and invisible in a list of coordinates.")

    st.markdown("**3 · The calculation**")
    d1, d2, d3 = st.columns(3)
    with d1:
        charge = st.number_input("Charge", -10, 10, int(region["charge"]),
                                 key="qm_charge",
                                 help="Computed from the residues in the region. "
                                      "The ligand's own charge is not in that sum "
                                      "— add it here.")
        multiplicity = st.number_input("Multiplicity", 1, 11, 1, key="qm_mult")
    with d2:
        method = st.selectbox("Method", list(qm.METHODS), index=1, key="qm_method")
        st.caption(qm.METHODS[method])
    with d3:
        basis = st.selectbox("Basis set", list(qm.BASIS_SETS), key="qm_basis")
        st.caption(qm.BASIS_SETS[basis])

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        job = st.selectbox("Job", list(qm.JOB_TYPES), index=2, key="qm_job")
    with e2:
        solvent = st.selectbox("Solvent", list(qm.SOLVENT_MODELS), key="qm_solvent")
    with e3:
        processors = st.number_input("Cores", 1, 128, 8, key="qm_cpu")
    with e4:
        memory = st.number_input("Memory (GB)", 1, 512, 16, key="qm_mem")
    st.caption(qm.JOB_TYPES[job] + "  " + qm.SOLVENT_MODELS[solvent])
    freeze = st.checkbox("Freeze the link atoms during optimisation", value=True,
                         key="qm_freeze",
                         help="A cluster model optimised with everything free "
                              "relaxes into a shape the protein would never allow, "
                              "because the protein is not there.")

    files = qm_input_files(region, charge, multiplicity, method, basis, job, solvent,
                           processors, memory, freeze)
    tabs = st.tabs(["Gaussian", "ORCA", "Psi4", "xyz"])
    for tab, key in zip(tabs, ("region.gjf", "region.inp", "region.psi4",
                               "region.xyz")):
        with tab:
            st.code(files[key][:4000], language="text")
    st.download_button("⬇︎ All input formats as a .zip", sim.bundle(files),
                       f"{name}_qm.zip", "application/zip", key="qm_zip",
                       use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# QM/MM (ONIOM) UI
# ═══════════════════════════════════════════════════════════════════════════════

def oniom_ui() -> None:
    """
    Build an ONIOM QM/MM input from a structure that already has a topology.

    The dependency on the Amber tab is the point rather than an inconvenience:
    Gaussian's MM layer needs an atom type and a partial charge for every atom
    in it, and the only honest source of those is a force field that has
    actually been applied to this system, ligand parameters and all.
    """
    st.markdown("#### 🧩 QM/MM (ONIOM)")
    st.caption("A quantum region inside a molecular-mechanics protein. The MM "
               "layer's atom types and charges come from the Amber topology built "
               "on the Simulate tab, so the electrostatics are the ones the force "
               "field actually assigns.")

    build = st.session_state.amber_build
    if not (build and build.get("ok")):
        st.info("Build an Amber topology first — **Simulate → Amber**. ONIOM needs "
                "the prmtop for the MM layer's types and charges, and the PDB leap "
                "wrote alongside it.")
        return

    leap_pdb, paired, err = oniom_pairing(build)
    if not leap_pdb:
        st.warning(err)
        return
    st.caption(f"Using `{Path(build['prmtop']).name}` and `{leap_pdb.name}` — "
               f"{build['atoms']:,} atoms.")
    if err:
        st.error(err)
        return

    st.markdown("**1 · The QM layer**")
    st.caption("Residue numbering here is leap's, which renumbers from 1 — the "
               "names still tell you which residues these are.")
    entry = {"path": str(leap_pdb)}
    codes, near, chosen = _region_centre_ui(entry, "on")
    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("Include", ["Side chains only", "Whole residues"],
                        horizontal=True, key="on_mode")
    with c2:
        sphere = st.slider("MM layer radius (Å)", 0.0, 30.0, 15.0, 1.0,
                           key="on_sphere",
                           help="How much of the protein and solvent to keep "
                                "around the QM layer. 0 keeps everything, which "
                                "for a solvated system is tens of thousands of "
                                "atoms and more than Gaussian wants.")

    if st.button("🧩 Assign layers", key="on_build", type="primary",
                 disabled=not codes):
        build_oniom_model(build, paired, codes, chosen, mode == "Side chains only",
                          sphere)
        st.rerun()

    model = st.session_state.oniom_model
    if not model:
        return

    layered, boundary = model["layered"], model["boundary"]
    st.divider()
    st.markdown("**2 · The layers**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("QM atoms", layered["high"])
    m2.metric("MM atoms", layered["low"])
    m3.metric("Left out", layered["dropped"])
    m4.metric("Link atoms", len(boundary))
    st.code(oniom.report(layered, boundary), language="text")

    st.markdown("**3 · The calculation**")
    d1, d2 = st.columns(2)
    with d1:
        method = st.selectbox("ONIOM method", list(oniom.ONIOM_METHODS),
                              key="on_method")
        st.caption(oniom.ONIOM_METHODS[method])
    with d2:
        embedding = st.selectbox("Embedding", list(oniom.EMBEDDING), key="on_embed")
        st.caption(oniom.EMBEDDING[embedding][1])

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        job = st.selectbox("Job", ["opt", "sp", "opt freq"], key="on_job")
    with e2:
        charge_high = st.number_input(
            "QM charge", -10, 10, int(round(layered["charge_high"])), key="on_chg")
    with e3:
        mult_high = st.number_input("QM multiplicity", 1, 11, 1, key="on_mult")
    with e4:
        processors = st.number_input("Cores", 1, 128, 8, key="on_cpu")
    freeze_mm = st.checkbox("Freeze the MM layer", value=True, key="on_freeze",
                            help="Almost always right for a first calculation: the "
                                 "QM region relaxes inside a protein held where the "
                                 "crystallographer put it, and the optimisation "
                                 "finishes this decade.")

    files = oniom_input_files(model, method, embedding, job, charge_high, mult_high,
                              processors, freeze_mm)
    text = files["oniom.gjf"]

    with st.expander("The input file (first 200 lines)", expanded=False):
        st.code("\n".join(text.splitlines()[:200]), language="text")
    st.caption(f"{len(text.splitlines()):,} lines — geometry, layers, link atoms "
               "and the connectivity taken from the topology's own bond list.")
    st.download_button("⬇︎ ONIOM input", sim.bundle(files),
                       f"{build.get('name', 'system')}_oniom.zip",
                       "application/zip", key="on_zip", use_container_width=True)
    st.caption("PDB2ONIOM and the WebMO API do this too; neither is available here "
               "(WebMO needs an account), so the input is written natively — which "
               "also means every line of it can be read and checked.")


# ═══════════════════════════════════════════════════════════════════════════════
# Simulation setup UI
# ═══════════════════════════════════════════════════════════════════════════════

def _simulation_target(key_prefix: str):
    """
    The structure to set a calculation up from, preferring a prepared one.

    Defaulting to whatever is active would usually mean the raw crystal
    structure, and quietly building a topology from an unprepared file --
    twenty NMR states, alternate conformations, glycerol and all -- is the
    failure this whole tab exists to prevent.

    Args:
        key_prefix: Distinct per calling panel, and not optional. Streamlit
                    registers every widget key once per script run, and every
                    tab renders in that run whether or not it is the one on
                    screen -- so a shared helper with a hard-coded key raises
                    a duplicate-key error the moment a second panel calls it.
    """
    names = [x["pdb_id"] for x in structures()]
    if not names:
        return None, None
    default = default_simulation_name()
    choice = st.selectbox("Structure", names, index=names.index(default),
                          key=f"{key_prefix}_target",
                          help="Set this up from a prepared structure, not a raw "
                               "download — the Prepare tab is the step before this one.")
    entry = find_structure(choice)
    if not choice.upper().endswith(PREPARED_SUFFIXES):
        st.caption("⚠️ This looks like an unprepared structure. Run it through the "
                   "Prepare tab first: alternate conformations and extra NMR states "
                   "become clashes and nonsense here, not error messages.")
    return choice, entry


def _ligand_parameter_ui(name: str, entry: dict) -> list:
    """
    Parameterise every ligand in the structure. Returns [(code, mol2, frcmod)].

    The net charge is asked for and never guessed. antechamber accepts any
    number it is given and builds a molecule with that many electrons, so a
    carboxylate entered as neutral produces parameters for a species that does
    not exist, and nothing downstream notices.
    """
    candidates = sim.ligand_candidates(entry["path"])
    if not candidates:
        st.caption("No ligands or cofactors here — nothing needs parameters.")
        return []

    if not sim.rdkit_available():
        st.warning(
            "RDKit is not installed in this environment, so ligands are "
            "protonated with `reduce` instead. reduce places hydrogens from "
            "idealised geometry and can leave a molecule chemically incomplete "
            "— on benzamidine it adds seven of the eight, and antechamber then "
            "parameterises a species that does not exist. Install it with "
            "`pip install rdkit` and the bond orders come from the PDB chemical "
            "dictionary instead.")

    params = []
    for lig in candidates:
        code = lig["code"]
        key = (name, code)
        stored = st.session_state.ligand_params.get(key)
        info = sim.chem_component(code) or {}

        with st.container(border=True):
            head = f"**{code}** — {srep.pretty_chemical(lig['name']) or 'unknown'}"
            if lig["copies"] > 1:
                head += f" · {lig['copies']} copies"
            st.markdown(head)
            bits = [f"{lig['atoms']} atoms in the structure ({lig['formula']})"]
            if info.get("formula"):
                bits.append(f"the dictionary says {info['formula']}")
            if info.get("charge") is not None:
                bits.append(f"formal charge {info['charge']}")
            st.caption(" · ".join(bits))

            c1, c2, c3 = st.columns([1, 1, 2])
            with c1:
                charge = st.number_input("Net charge", -6, 6,
                                         int((stored or {}).get("charge",
                                                                info.get("charge") or 0)),
                                         key=f"chg_{name}_{code}")
            with c2:
                method = st.selectbox("Charges", ["bcc", "gas"], key=f"cm_{name}_{code}",
                                      help="bcc is AM1-BCC, the standard for GAFF. "
                                           "gas is Gasteiger — instant, and much "
                                           "cruder; useful only to check a setup runs.")
            with c3:
                if st.button(f"Parameterise {code}", key=f"par_{name}_{code}",
                             use_container_width=True,
                             disabled=not sim.tools_available()["antechamber"]):
                    with st.spinner(f"antechamber on {code} — AM1-BCC takes "
                                    f"seconds to minutes…"):
                        parameterize_ligand(name, entry, code, charge, method)
                    st.rerun()

            if stored:
                if stored.get("error"):
                    st.error(stored["error"])
                else:
                    st.success(f"{code} parameterised — {Path(stored['mol2']).name} "
                               f"and {Path(stored['frcmod']).name}")
                    note = (stored.get("log") or "").splitlines()
                    if note and "hydrogens were added" in note[0]:
                        st.caption(note[0] + " Check that this is the protonation "
                                   "state you meant: the dictionary's state is the "
                                   "deposited one, not necessarily the one at your pH.")
                    if stored["guessed"]:
                        with st.expander(f"{len(stored['guessed'])} parameters were "
                                         "guessed by parmchk2", expanded=False):
                            st.caption("parmchk2 had no data for these and "
                                       "substituted the closest thing it could find. "
                                       "Normal for an unusual ligand, and a reason to "
                                       "look at the geometry after minimisation.")
                            st.code("\n".join(stored["guessed"][:20]), language="text")
                    params.append((code, stored["mol2"], stored["frcmod"]))
    return params


def amber_ui() -> None:
    """
    Build an Amber topology, and the inputs to run it.

    Everything on this tab actually runs: antechamber and parmchk2 for the
    ligand parameters, tleap for the topology. What comes out is a directory
    you can submit, not a description of one -- which matters because the
    steps that go wrong in an Amber setup go wrong silently, and the only way
    to know the disulfides were made and the box came out neutral is to build
    it and look.
    """
    st.markdown("#### ⚛️ Amber")
    tools = sim.tools_available()
    if not tools["tleap"]:
        st.warning("tleap was not found, so a topology cannot be built here.")
        st.caption(mem.backend_report())
        st.caption("AmberTools provides all of this: "
                   "`conda create -n ambertools -c conda-forge ambertools`.")
        return
    missing = [k for k, v in tools.items() if not v]
    if missing:
        st.caption("Not found: " + ", ".join(missing)
                   + " — ligand parameterisation needs antechamber and parmchk2.")

    if not structures():
        st.info("Load and prepare a structure first.")
        return
    name, entry = _simulation_target("amb")
    if not entry:
        return

    # ── Ligands ──────────────────────────────────────────────────────────────
    st.markdown("**1 · Ligand parameters**")
    st.caption("No protein force field contains a drug, a cofactor or a modified "
               "nucleotide. GAFF2 plus AM1-BCC charges is the usual answer, and "
               "this runs it for you.")
    params = _ligand_parameter_ui(name, entry)

    # ── System ───────────────────────────────────────────────────────────────
    st.markdown("**2 · Force field, box and ions**")
    c1, c2, c3 = st.columns(3)
    with c1:
        ff = st.selectbox("Protein force field", list(sim.PROTEIN_FFS),
                          key="amb_ff")
        st.caption(sim.PROTEIN_FFS[ff]["note"])
    with c2:
        recommended = sim.PROTEIN_FFS[ff]["water"]
        waters_list = list(sim.WATER_MODELS)
        water = st.selectbox("Water model", waters_list,
                             index=waters_list.index(recommended), key="amb_water")
        if water != recommended:
            st.caption(f"⚠️ {ff} was parameterised against {recommended}. Pairing it "
                       f"with {water} is a choice worth being able to defend.")
        else:
            st.caption(sim.WATER_MODELS[water])
    with c3:
        shape = st.selectbox("Box", list(sim.BOX_SHAPES), key="amb_shape")
        st.caption(sim.BOX_SHAPES[shape][1])

    d1, d2, d3 = st.columns(3)
    with d1:
        buffer_a = st.number_input("Buffer (Å)", 8.0, 25.0, 12.0, 0.5,
                                   key="amb_buffer",
                                   help="Clearance between the solute and the box "
                                        "edge. Below about 10 Å the protein starts "
                                        "seeing its own periodic image.")
    with d2:
        salt = st.number_input("Salt (M)", 0.0, 1.0, 0.15, 0.01, key="amb_salt")
    with d3:
        pair = st.selectbox("Ions", list(sim.ION_PAIRS), key="amb_ions")
        cation, anion, ion_note = sim.ION_PAIRS[pair]
        st.caption(ion_note)

    source_pdb = entry["path"]
    charge = sim.estimate_charge(source_pdb)
    est_waters = sim.estimate_waters(source_pdb, buffer_a, shape)
    bulk = sim.ion_counts(est_waters, salt, cation, anion, charge)
    st.caption(f"Estimated: about {est_waters:,} waters, solute charge {charge:+d} "
               f"(so {abs(charge)} {anion if charge > 0 else cation} counter-ions), "
               f"plus {bulk.get(cation, 0)} {cation} / {bulk.get(anion, 0)} {anion} "
               f"of bulk salt. tleap's real numbers appear after the build.")

    # ── Build ────────────────────────────────────────────────────────────────
    st.markdown("**3 · Build the topology**")
    if st.button("⚙️ Run tleap", key="amb_build", type="primary",
                 disabled=not tools["tleap"]):
        with st.spinner("tleap is building the system…"):
            build_amber_system(name, entry, params, ff, water, shape, buffer_a,
                               salt, pair)
        st.rerun()

    build = st.session_state.amber_build
    if build and build.get("name") == name:
        if build["ok"]:
            st.success(f"Built {Path(build['prmtop']).name} — "
                       f"{build['atoms']:,} atoms, {build['residues']:,} residues, "
                       f"{build['waters']:,} waters, net charge "
                       f"{build['charge']:+.3f}, {build['disulfides']} disulfide(s), "
                       f"periodic box: {'yes' if build['box'] else 'no'}.")
            if abs(build["charge"]) > 0.01:
                st.warning(f"The system is not neutral ({build['charge']:+.3f}). "
                           "Ewald summation will add a uniform background charge to "
                           "compensate, which is a physical artefact you do not want "
                           "— check the ion counts and the ligand's charge.")
            if build["ions"]:
                st.caption("Ions: " + ", ".join(f"{n} × {c}"
                                                for c, n in build["ions"].items()))
        else:
            st.error("tleap did not produce a topology.")
        if build["errors"]:
            with st.expander(f"{len(build['errors'])} error line(s) from leap",
                             expanded=not build["ok"]):
                st.code("\n".join(build["errors"][:20]), language="text")
        with st.expander("The leap script and its log", expanded=False):
            st.code(build.get("script", ""), language="text")
            st.code(build["log"][-4000:], language="text")

    # ── MD inputs ────────────────────────────────────────────────────────────
    st.markdown("**4 · Run inputs**")
    is_membrane = bool(mem.membrane_planes(source_pdb))
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        temperature = st.number_input("Temperature (K)", 100.0, 400.0, 300.0, 5.0,
                                      key="amb_temp")
    with e2:
        pressure = st.number_input("Pressure (bar)", 0.5, 5.0, 1.0, 0.1,
                                   key="amb_press")
    with e3:
        ns = st.number_input("Production (ns)", 1.0, 10000.0, 100.0, 10.0,
                             key="amb_ns")
    with e4:
        engine = st.selectbox("Engine", ["pmemd.cuda", "pmemd.MPI", "sander"],
                              key="amb_engine")
    if is_membrane:
        st.caption("This structure has membrane planes, so the equilibration and "
                   "production inputs use semi-isotropic pressure coupling with the "
                   "surface tension set to zero — coupling a bilayer isotropically "
                   "squeezes it.")

    files = amber_run_files(entry, build, params, temperature, pressure, ns, engine)

    with st.expander("Preview the production input", expanded=False):
        st.code(files["05_prod.in"], language="text")
    st.download_button(
        "⬇︎ Everything as a .zip", sim.bundle(files),
        f"{name}_amber.zip", "application/zip", key="amb_zip",
        use_container_width=True,
        help="Topology, coordinates, ligand parameters, the five run inputs and "
             "a script that runs them in order.")
    if not (build and build.get("ok")):
        st.caption("The archive has the run inputs but no topology yet — build one "
                   "above and download again.")


def gromacs_ui() -> None:
    """
    GROMACS run-parameter files, and an honest account of the topology problem.

    The .mdp files are the easy half and are generated properly. Getting a
    topology into GROMACS is the hard half, and this app cannot do it: the two
    converters are Python libraries that are not installed here, and one of
    them is broken by the same NumPy 2 problem that breaks pdb4amber. Saying
    so, with the commands, is more use than a button that fails.
    """
    st.markdown("#### 🧲 GROMACS")
    if not structures():
        st.info("Load and prepare a structure first.")
        return
    name, entry = _simulation_target("gmx")
    if not entry:
        return

    is_membrane = bool(mem.membrane_planes(entry["path"]))
    c1, c2, c3 = st.columns(3)
    with c1:
        temperature = st.number_input("Temperature (K)", 100.0, 400.0, 300.0, 5.0,
                                      key="gmx_temp")
    with c2:
        pressure = st.number_input("Pressure (bar)", 0.5, 5.0, 1.0, 0.1,
                                   key="gmx_press")
    with c3:
        ns = st.number_input("Production (ns)", 1.0, 10000.0, 100.0, 10.0,
                             key="gmx_ns")
    if is_membrane:
        st.caption("Membrane planes found, so the pressure coupling is "
                   "semi-isotropic — a bilayer coupled isotropically is squeezed "
                   "in the plane it is supposed to stay flat in.")

    files = gromacs_run_files(entry, temperature, pressure, ns)

    st.markdown("**Getting a topology**")
    st.code(sim.GROMACS_CONVERSION_NOTE, language="text")
    with st.expander("Preview md.mdp", expanded=False):
        st.code(files["md.mdp"], language="text")
    st.download_button("⬇︎ mdp files as a .zip", sim.bundle(files),
                       f"{name}_gromacs.zip", "application/zip", key="gmx_zip",
                       use_container_width=True)


def rosetta_ui() -> None:
    """
    Rosetta job files for ligand docking.

    Generated, not run: Rosetta is not installed in this environment, and a
    tab that pretends otherwise would be worse than one that says so. The
    files themselves are complete and commented, and the ligand parameters
    start from the same mol2 the Amber tab produced.
    """
    st.markdown("#### 🎲 Rosetta")
    st.caption("Rosetta is not installed here, so these are written out rather "
               "than run — a complete set of job files with the commands to "
               "execute them.")
    if not structures():
        st.info("Load and prepare a structure first.")
        return
    name, entry = _simulation_target("ros")
    if not entry:
        return

    prepared = st.session_state.prepared.get(name.replace("_PREP", ""))
    if not prepared or prepared.get("profile") != "rosetta":
        st.caption("⚠️ Prepare this with the **Rosetta** profile first: Rosetta "
                   "rebuilds hydrogens itself, and a mixture of deposited and "
                   "rebuilt hydrogens is the usual cause of duplicate-atom errors.")

    candidates = sim.ligand_candidates(entry["path"])
    codes = [c["code"] for c in candidates] or ["LIG"]
    c1, c2, c3 = st.columns(3)
    with c1:
        code = st.selectbox("Ligand", codes, key="ros_lig")
    with c2:
        chain = st.text_input("Ligand chain", value="X", max_chars=1, key="ros_chain")
    with c3:
        nstruct = st.number_input("Structures", 10, 10000, 100, 10, key="ros_n",
                                  help="Docking output is a distribution. A hundred "
                                       "is a redocking sanity check; a real search "
                                       "into an apo site wants thousands.")

    files = rosetta_job_files(name, entry, code, chain, nstruct)
    if f"{code}.mol2" in files:
        st.caption(f"The mol2 from the Amber tab is included — molfile_to_params.py "
                   f"can read it directly.")

    with st.expander("Preview dock.xml", expanded=False):
        st.code(files["dock.xml"], language="xml")
    with st.expander("Preview dock.options", expanded=False):
        st.code(files["dock.options"], language="text")
    st.download_button("⬇︎ Rosetta job files as a .zip", sim.bundle(files),
                       f"{name}_rosetta.zip", "application/zip", key="ros_zip",
                       use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Membrane UI
# ═══════════════════════════════════════════════════════════════════════════════

def _composition_picker() -> tuple:
    """
    The lipid composition controls. Returns (lower, upper, label).

    Presets first, custom underneath, because the question "what is in my
    membrane" has a defensible stock answer almost every time and a bespoke
    one rarely.
    """
    labels = [p["label"] for p in mem.PRESETS] + ["Custom…"]
    choice = st.selectbox("Composition", labels, key="mem_preset")

    if choice != "Custom…":
        preset = mem.PRESETS[labels.index(choice)]
        st.caption(preset["note"])
        st.caption("Composition: " + mem.describe_composition(preset["lower"],
                                                              preset["upper"]))
        return preset["lower"], preset["upper"], preset["label"]

    catalog = mem.lipid_catalog()
    names = {l["code"]: l["name"] for l in catalog}
    codes = sorted(names)
    if not codes:
        st.caption("The lipid list could not be read from packmol-memgen.")
        return [("POPC", 1)], None, "POPC"

    def leaflet(side: str, default: list, key: str):
        picked = st.multiselect(
            f"{side} leaflet lipids", codes, default=default, key=key,
            format_func=lambda c: f"{c} — {names.get(c, '')[:52]}")
        spec = []
        if picked:
            cols = st.columns(min(len(picked), 4))
            for i, code in enumerate(picked):
                with cols[i % len(cols)]:
                    spec.append((code, st.number_input(
                        f"{code} parts", min_value=1, max_value=100, value=1,
                        step=1, key=f"{key}_{code}")))
        return spec

    lower = leaflet("Lower (cytoplasmic)", ["POPC"], "mem_lower")
    asymmetric = st.checkbox("Different upper leaflet", key="mem_asym",
                             help="Real plasma membranes are asymmetric — "
                                  "phosphatidylserine inside, sphingomyelin outside.")
    upper = leaflet("Upper (extracellular)", ["POPC"], "mem_upper") if asymmetric else None
    if not lower:
        st.caption("Pick at least one lipid for the lower leaflet.")
        return [("POPC", 1)], None, "POPC"
    return lower, upper, "custom composition"


def _membrane_backend_ok() -> bool:
    """Explain the backend, and say whether a build is possible at all."""
    if mem.available():
        return True
    st.warning("PACKMOL-Memgen was not found, so lipids cannot be packed here.")
    st.caption(mem.backend_report())
    st.caption("It ships with AmberTools: `conda create -n ambertools -c conda-forge "
               "ambertools`. This app finds it automatically in a conda environment, "
               "or set PACKMOL_MEMGEN to its path. Orientation alone needs only "
               "MEMEMBED (also from AmberTools) or an entry in OPM.")
    return False


def membrane_ui() -> None:
    """
    Put a membrane protein in a bilayer: orient it, then pack lipids around it.

    The panel is deliberately two steps, because they cost three orders of
    magnitude apart. Orienting takes seconds and answers most of what people
    open this for -- where the membrane sits, whether the protein really spans
    it, which surface is buried. Packing a bilayer is a background job of
    minutes to hours, and is only worth starting once the orientation looks
    right, which is why nothing here packs anything until the orientation has
    been done and shown.
    """
    st.markdown("#### 🧪 Membrane")
    st.caption("Orient a transmembrane protein in the bilayer, then pack a lipid "
               "membrane of your chosen composition around it — the PACKMOL-Memgen "
               "route, driven from here.")

    if not structures():
        st.info("Load a structure first.")
        return

    names = [x["pdb_id"] for x in structures()]
    active = st.session_state.active_sid
    index = next((i for i, x in enumerate(structures()) if x["sid"] == active), 0)
    target = st.selectbox("Structure", names, index=index, key="mem_target")
    entry = find_structure(target)
    record = st.session_state.oriented.get(target)
    if not record and mem.is_oriented(entry["path"]):
        # A structure that already carries bilayer planes — an OPM download, or
        # the oriented copy this panel made a moment ago, which appears in this
        # dropdown under its own name — needs no orientation step at all.
        record = {"path": entry["path"], "source": "the file itself",
                  "info": {"planes": mem.membrane_planes(entry["path"])}}
        st.session_state.oriented[target] = record

    # ── Step 1: orientation ──────────────────────────────────────────────────
    st.markdown("**1 · Orientation in the bilayer**")
    opm = mem.opm_lookup(target)
    if opm:
        st.caption(f"OPM has this entry as *{opm['name']}*"
                   + (f", hydrophobic thickness {opm['thickness']} ± "
                      f"{opm.get('thickness_error', '?')} Å" if opm.get("thickness") else "")
                   + ". That is a curated, published orientation — prefer it.")
    elif mem.is_oriented(entry["path"]):
        st.caption("This file already carries membrane planes, so it is oriented.")
    else:
        st.caption(f"{target} is not in OPM, so the orientation has to be computed "
                   "with MEMEMBED — a knowledge-based fit, not an experimental "
                   "result. Check it before building on it.")

    o1, o2, o3 = st.columns([1.4, 1.2, 1.4])
    with o1:
        source = st.selectbox("Orientation from", ["auto", "opm", "memembed"],
                              key="mem_source",
                              help="auto uses OPM when the entry is in it and "
                                   "MEMEMBED otherwise.")
    with o2:
        n_ter = st.selectbox("N-terminus", ["in", "out"], key="mem_nter",
                             help="Which side of the membrane residue 1 starts on. "
                                  "Only used by MEMEMBED, and it flips the protein "
                                  "if you get it wrong.")
    with o3:
        barrel = st.checkbox("Beta barrel", key="mem_barrel",
                             help="For porins and other outer-membrane barrels, "
                                  "which MEMEMBED fits with a different model.")

    if st.button("🧭 Orient in membrane", key="mem_orient", type="primary"):
        with st.spinner(f"Orienting {target} — MEMEMBED takes a few seconds to a "
                        f"few minutes…"):
            record, err = orient_structure(target, source, n_ter, barrel)
        if err:
            st.session_state.membrane_msg = err
        else:
            label = _load_oriented(entry, record)
            st.session_state.membrane_msg = (
                f"Oriented {target} using {record['source']} and loaded it as "
                f"{label}; {target} itself is hidden so the two poses do not "
                f"overlap. The grey slab is the bilayer.")
            st.rerun()

    if record:
        info = record.get("info") or {}
        planes = info.get("planes")
        bits = [f"Oriented by **{record['source']}**"]
        if planes:
            bits.append(f"planes at z = {planes[0]:.1f} and {planes[1]:.1f} Å "
                        f"(thickness {planes[1] - planes[0]:.1f} Å)")
        if info.get("energy"):
            bits.append(f"MEMEMBED energy {info['energy']}")
        st.success(" · ".join(bits))
        if info.get("models", 0) > 1:
            st.caption(f"The file held {info['models']} models; only the first was "
                       "used — a bilayer cannot be packed around an ensemble.")

    if st.session_state.membrane_msg:
        st.info(st.session_state.membrane_msg)

    st.divider()

    # ── Step 2: composition and build ────────────────────────────────────────
    st.markdown("**2 · Lipid composition**")
    if not _membrane_backend_ok():
        return

    lower, upper, comp_label = _composition_picker()

    with st.expander("Box, salt and output options", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            saltcon = st.number_input("Salt (M)", 0.0, 1.0, 0.15, 0.05,
                                      key="mem_salt",
                                      help="0 turns salt off. Counter-ions to "
                                           "neutralise the system are added either way.")
            cation = st.selectbox("Cation", ["K+", "Na+"], key="mem_cation")
        with c2:
            water = st.number_input("Water layer (Å)", 5.0, 60.0, 17.5, 2.5,
                                    key="mem_water",
                                    help="Thickness of water above and below the "
                                         "membrane. Too thin and the protein sees "
                                         "its own periodic image.")
            dist = st.number_input("Box padding (Å)", 5.0, 40.0, 15.0, 1.0,
                                   key="mem_dist")
        with c3:
            patch = st.number_input("Patch size x/y (Å, 0 = auto)", 0.0, 300.0, 0.0,
                                    10.0, key="mem_patch",
                                    help="Fix the membrane patch width instead of "
                                         "sizing it from the protein.")
            charmm = st.checkbox("CHARMM naming", key="mem_charmm",
                                 help="Write CHARMM lipid names instead of Amber's. "
                                      "Only a subset of lipids supports this.")
        keepligs = st.checkbox("Keep ligands and cofactors", value=True,
                               key="mem_keepligs",
                               help="Carry hetero atoms through the build. Off "
                                    "means a bound drug or cofactor is discarded.")
        parametrize = st.checkbox("Also run tleap to make Amber topology",
                                  key="mem_param",
                                  help="Produces .prmtop/.inpcrd for simulation. "
                                       "Adds time and can fail on unusual ligands — "
                                       "check the log if it does.")

    lipids, ratios = mem.composition_args(lower, upper)
    st.caption(f"PACKMOL-Memgen arguments: `-l {lipids} -r {ratios}`")

    if mem.parmed_broken():
        st.warning("ParmEd cannot be imported in the AmberTools environment, so the "
                   "step that finds lipid tails threaded through aromatic rings will "
                   "be skipped — the build still finishes, but check the system by "
                   "eye before simulating it. Fix with "
                   "`conda run -n ambertools pip install -U parmed`.")

    job = st.session_state.membrane_job
    running = bool(job and job.get("status") == "running")

    b1, b2 = st.columns([1.6, 1])
    with b1:
        if st.button("🧱 Build membrane system", key="mem_build", type="primary",
                     disabled=running, use_container_width=True):
            if not record:
                st.session_state.membrane_msg = (
                    "Orient the protein first — packing lipids around an "
                    "arbitrarily rotated protein produces a membrane through "
                    "its side.")
                st.rerun()
            stamp = time.strftime("%Y%m%d-%H%M%S")
            job = mem.start_build(
                record["path"], MEMBRANES_DIR / f"{target}_{stamp}", lipids, ratios,
                label=target, preoriented=True, keep_ligands=keepligs,
                salt=saltcon > 0, salt_concentration=saltcon, salt_cation=cation,
                water_thickness=water, boundary_distance=dist, patch_xy=patch,
                charmm_output=charmm, parametrize=parametrize)
            st.session_state.membrane_job = job
            st.session_state.membrane_msg = (
                f"Started packing {comp_label} around {target}."
                if job["status"] == "running" else job["error"])
            st.rerun()
    with b2:
        st.caption("Minutes to hours. It runs in the background — you can keep "
                   "working, and it survives page reruns.")

    # ── Step 3: the running or finished job ──────────────────────────────────
    if not job:
        return

    st.divider()
    mem.poll(job)
    st.markdown(f"**3 · Build — {job['label']}**")
    minutes = job.get("elapsed", 0) / 60

    if job["status"] == "running":
        progress = job.get("progress")
        if progress is not None:
            st.progress(progress, text=f"{job['stage']} · {minutes:.1f} min elapsed")
        else:
            st.caption(f"{job['stage']} · {minutes:.1f} min elapsed")
        r1, r2, r3 = st.columns([1, 1, 2])
        with r1:
            if st.button("↻ Refresh", key="mem_refresh", use_container_width=True):
                st.rerun()
        with r2:
            if st.button("✕ Cancel", key="mem_cancel", use_container_width=True):
                mem.cancel(job)
                st.rerun()
        with r3:
            if st.checkbox("Auto-refresh every 5 s", key="mem_auto",
                           help="Re-runs the page while the build is going. Turn it "
                                "off if the viewer feels sluggish."):
                time.sleep(5)
                st.rerun()
    elif job["status"] == "failed":
        st.error(f"The build failed after {minutes:.1f} minutes: {job['error']}")
    elif job["status"] == "cancelled":
        st.warning("The build was cancelled.")
    else:
        summary = job.get("summary") or mem.system_summary(job["output"])
        st.success(f"Finished in {minutes:.1f} minutes.")
        st.write(mem.summary_text(summary))
        if summary.get("lipids"):
            st.markdown(_md_table(
                ["Component", "Count"],
                [[f"{c} (head group)", n] for c, n in summary["lipids"].items()]
                + [[c, n] for c, n in summary["sterols"].items()]
                + [["water", f"{summary['waters']:,}"]]
                + [[c, n] for c, n in summary["ions"].items()]))
            st.caption("Amber's Lipid21 splits every phospholipid into a head group "
                       "and two acyl tails, so lipids are counted by their phosphorus "
                       "atom rather than by residue — the residue count would be "
                       "three times too high.")

        l1, l2, l3 = st.columns(3)
        with l1:
            if st.button("👁 Load into viewer", key="mem_load",
                         use_container_width=True,
                         help="Loads a copy with the water removed — the full system "
                              "is mostly water and too heavy for the browser."):
                view_path, dropped = mem.viewer_copy(job["output"])
                size_mb = Path(view_path).stat().st_size / 1e6
                # A local file is embedded in the viewer's HTML as text, so its
                # size is paid on every rerun of the page. Past roughly fifteen
                # megabytes that stops being a slow viewer and starts being a
                # browser tab that does not come back.
                if size_mb > 15:
                    st.session_state.membrane_msg = (
                        f"The packed system is {size_mb:.0f} MB even without its "
                        f"water — too large to embed in the browser. It is on disk "
                        f"at {view_path}; open that in PyMOL or VMD instead.")
                else:
                    reg = register_structure(f"{job['label']}_membrane", view_path,
                                             source="local")
                    _membrane_layers(reg["sid"], planes=False)
                    st.session_state.membrane_msg = (
                        f"Loaded the packed system ({size_mb:.1f} MB) without its "
                        f"{dropped:,} water atoms.")
                st.rerun()
        with l2:
            try:
                st.download_button("⬇︎ System .pdb", Path(job["output"]).read_bytes(),
                                   f"{job['label']}_membrane.pdb", "chemical/x-pdb",
                                   key="mem_dl", use_container_width=True)
            except Exception:
                st.caption("The output file could not be read.")
        with l3:
            st.caption(f"On disk: `{job['output']}`")

    with st.expander("Build log and command", expanded=False):
        st.code(job["cmd"], language="bash")
        st.code(mem.log_tail(job, 30) or "(no output yet)", language="text")


# ═══════════════════════════════════════════════════════════════════════════════
# Protein finder UI
# ═══════════════════════════════════════════════════════════════════════════════

def _protein_caption(prof: dict) -> str:
    """The identity line under the protein's name."""
    bits = [prof["accession"]]
    if prof["gene"]:
        bits.append(f"gene {prof['gene']}")
    bits.append(prof["organism"])
    bits.append(f"{prof['length']} aa")
    if prof["mass"]:
        bits.append(f"{prof['mass'] / 1000:.0f} kDa")
    bits.append("Swiss-Prot" if prof["reviewed"] else "unreviewed (TrEMBL)")
    return " · ".join(bits)


def _load_protein_structure(pdb_id: str, replace: bool) -> None:
    """Load a chosen entry from the protein table and refresh the page."""
    msg = tool_replace_scene(pdb_id) if replace else tool_add_structure(pdb_id)
    st.session_state.superpose_msg = None
    st.toast(msg)
    st.rerun()


def protein_finder_ui() -> None:
    """
    Search a protein by name, then choose which of its structures to open.

    The layer above the viewer. Everywhere else in this app you start from a
    PDB accession, which assumes the choice has already been made; this panel
    is where it gets made. A human protein typically has dozens of depositions
    that differ in what part of the sequence they contain, by which technique,
    at what resolution and with what bound — and those differences, not the
    accession codes, are what someone is actually choosing between. So the
    table leads with coverage and method, groups the entries by which region
    of the protein they solve, and says plainly when a structure is too large
    for the PDB file format this app reads.
    """
    st.markdown("#### 🔎 Find a protein")
    st.caption("Search UniProt by name, gene symbol or accession — then pick the "
               "structure you want from everything deposited for it.")

    c1, c2, c3 = st.columns([3, 1.3, 1])
    with c1:
        name = st.text_input(
            "Protein", value=st.session_state.protein_query, key="prot_query_in",
            placeholder="e.g. insulin receptor, EGFR, TP53, P06213",
            label_visibility="collapsed")
    with c2:
        species = st.selectbox("Organism", ["human", "mouse", "rat", "yeast",
                                            "E. coli", "any"], index=0,
                               key="prot_species", label_visibility="collapsed")
    with c3:
        go = st.button("Search", key="prot_go", type="primary",
                       use_container_width=True)

    if go:
        organism = "" if species == "any" else species
        with st.spinner(f"Looking up {name or '…'} in UniProt…"):
            hits, err = _cached_protein_search(name.strip(), organism, True,
                                               pacc.SCHEMA_VERSION)
        if err:
            st.session_state.protein_msg = err
        elif not hits:
            st.session_state.protein_msg = (
                f"No UniProt entry matches '{name}'"
                + (f" in {species}." if organism else ".")
                + " Try the gene symbol, or set the organism to *any*.")
        else:
            st.session_state.protein_msg = None
            st.session_state.protein_query = name.strip()
            st.session_state.protein_hits = hits
            with st.spinner(f"Collecting structures for {hits[0]['accession']}…"):
                prof, perr = _cached_protein_profile(hits[0]["accession"],
                                                     pacc.SCHEMA_VERSION)
            st.session_state.protein_profile = prof
            st.session_state.protein_msg = perr
            if prof:
                set_focus(prof)

    if st.session_state.protein_msg:
        st.warning(st.session_state.protein_msg)

    hits = st.session_state.protein_hits
    if not hits:
        return

    # ── Which entry? ─────────────────────────────────────────────────────────
    # A name almost always matches a family, and the member people mean is not
    # always the one UniProt ranks first, so the alternatives stay one click
    # away rather than being decided silently.
    if len(hits) > 1:
        labels = [f"{h['accession']} — {h['protein_name']}"
                  + (f" ({h['gene']})" if h["gene"] else "")
                  + f" · {h['n_structures']} structures" for h in hits]
        current = st.session_state.protein_profile
        index = next((i for i, h in enumerate(hits)
                      if current and h["accession"] == current["accession"]), 0)
        chosen = st.selectbox(f"{len(hits)} UniProt entries match — which one?",
                              labels, index=index, key="prot_pick")
        acc = hits[labels.index(chosen)]["accession"]
        if not current or current["accession"] != acc:
            with st.spinner(f"Collecting structures for {acc}…"):
                prof, perr = _cached_protein_profile(acc, pacc.SCHEMA_VERSION)
            st.session_state.protein_profile = prof
            st.session_state.protein_msg = perr
            if prof:
                set_focus(prof)
            st.rerun()

    prof = st.session_state.protein_profile
    if not prof:
        return

    # ── Identity ─────────────────────────────────────────────────────────────
    st.markdown(f"### {prof['protein_name']}")
    st.caption(_protein_caption(prof))
    if prof["alt_names"]:
        st.caption("Also called: " + ", ".join(prof["alt_names"][:5]))

    t = prof["totals"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Structures", t["structures"])
    m2.metric("X-ray", t["xray"])
    m3.metric("Cryo-EM", t["em"])
    m4.metric("NMR", t["nmr"])
    m5.metric("Sequence covered", f"{t['sequence_covered_pct']:.0f}%",
              help="Share of the canonical UniProt sequence that appears in at "
                   "least one deposited structure.")

    if not prof["structures"]:
        st.info(f"{prof['protein_name']} has no experimental structure in the PDB. "
                "A predicted model from AlphaFold DB may exist — this app loads "
                "experimental PDB entries only.")
        _protein_exports(prof)
        return

    st.info(pacc.as_brief(prof))
    if prof["note"]:
        st.caption(f"⚠️ {prof['note']}")

    # ── What part of the protein is solved ───────────────────────────────────
    with st.expander(f"Coverage — {len(prof['regions'])} region(s) of the sequence "
                     f"have structures", expanded=False):
        region_rows = pacc.region_table_rows(prof)
        st.markdown(_md_table(pacc.REGION_HEADERS, region_rows[:12]))
        if len(region_rows) > 12:
            st.caption(f"{len(region_rows) - 12} further regions, each with only a "
                       "handful of structures, are left out of this table — they are "
                       "still in the Region filter and the CSV.")
        st.caption("Structures are grouped when they cover substantially the same "
                   "stretch of sequence, so a domain construct and a full-length "
                   "deposition stay in different rows — that distinction is usually "
                   "the real choice.")
        gaps = t["uncovered_spans"]
        if gaps:
            st.caption("No structure covers: " +
                       ", ".join(f"{a}–{b}" for a, b in gaps[:8]) +
                       (" …" if len(gaps) > 8 else ""))
        if prof["domains"]:
            st.markdown("**Domains (UniProt)**")
            st.markdown(_md_table(["Domain", "Residues"],
                                  [[d["name"], f"{d['start']}–{d['end']}"]
                                   for d in prof["domains"]]))

    if prof["function"]:
        with st.expander("What this protein does (UniProt)", expanded=False):
            st.write(prof["function"])
            if prof["subunit"]:
                st.markdown("**Assembly**")
                st.write(prof["subunit"])
            if prof["isoforms"]:
                st.markdown("**Isoforms** — residue numbering in a structure follows "
                            "whichever isoform the construct came from")
                st.markdown(_md_table(
                    ["Isoform", "UniProt id", "Canonical"],
                    [[i["name"], i["id"], "✓" if i["canonical"] else ""]
                     for i in prof["isoforms"]]))

    # ── Filters ──────────────────────────────────────────────────────────────
    st.markdown("**Structures**")
    f1, f2, f3, f4 = st.columns([1.3, 1.5, 1.4, 1.4])
    with f1:
        methods = ["All"] + sorted(t["methods"])
        method = st.selectbox("Method", methods, key="prot_method")
    with f2:
        resolutions = [r["resolution"] for r in prof["structures"]
                       if r["resolution"] is not None]
        worst = max(resolutions) if resolutions else 10.0
        max_res = st.slider("Resolution at least (Å)", 1.0, float(max(2.0, worst)),
                            float(max(2.0, worst)), 0.1, key="prot_res",
                            help="Structures with no resolution (NMR) drop out as "
                                 "soon as this is tightened.")
    with f3:
        region_labels = ["Whole protein"] + [
            f"{r['label'][:28]} ({r['start']}–{r['end']})" for r in prof["regions"]]
        region_pick = st.selectbox("Region", region_labels, key="prot_region")
    with f4:
        order = st.selectbox("Best means", ["balanced", "coverage", "resolution"],
                             key="prot_order",
                             help="balanced: loadable, then more of the protein, "
                                  "then sharper. coverage: the most complete. "
                                  "resolution: the sharpest.")
    g1, g2, g3 = st.columns(3)
    with g1:
        ligands_only = st.checkbox("With a ligand bound", key="prot_lig",
                                   help="Ligands and cofactors only — crystallisation "
                                        "additives such as glycerol or sulfate do not "
                                        "count as a bound ligand.")
    with g2:
        wt_only = st.checkbox("Wild-type only", key="prot_wt",
                              help="Drop constructs carrying engineered mutations.")
    with g3:
        loadable_only = st.checkbox("Loadable here only", value=True, key="prot_loadable",
                                    help="Hide entries deposited as mmCIF only — too "
                                         "large for the PDB file format this app reads.")

    region = None
    if region_pick != "Whole protein":
        r = prof["regions"][region_labels.index(region_pick) - 1]
        region = (r["start"], r["end"])

    rows = pacc.filter_structures(
        prof["structures"],
        method="" if method == "All" else method,
        max_resolution=None if not resolutions or max_res >= max(2.0, worst) else max_res,
        ligands_only=ligands_only, wild_type_only=wt_only,
        region=region, loadable_only=loadable_only)
    ranked = pacc.rank_structures(rows, order)

    if not ranked:
        st.caption("No structure matches these filters.")
        _protein_exports(prof)
        return

    show_all = st.checkbox(f"Show all {len(ranked)}", key="prot_all",
                           value=len(ranked) <= 15)
    shown = ranked if show_all else ranked[:15]
    st.markdown(_md_table(pacc.STRUCTURE_HEADERS, pacc.structure_table_rows(shown)))
    st.caption(f"{len(ranked)} of {t['structures']} structures shown, best first. "
               "**Coverage** is the share of the canonical UniProt sequence the entry "
               "contains; **Mutations** counts engineered point mutations in the "
               "construct. A ⚠ marks an entry with no PDB-format file.")

    # ── Open one ─────────────────────────────────────────────────────────────
    st.markdown("**Open a structure**")
    o1, o2, o3 = st.columns([2.5, 1.2, 1.2])
    with o1:
        options = [f"{r['pdb_id']} — {r['method']}"
                   + (f", {r['resolution']:.2f} Å" if r["resolution"] is not None else "")
                   + f", {r['coverage_pct']:.0f}% coverage" for r in ranked]
        pick = st.selectbox("Structure", options, index=0, key="prot_open",
                            label_visibility="collapsed")
    chosen = ranked[options.index(pick)]
    with o2:
        if st.button("➕ Add", key="prot_add", use_container_width=True,
                     disabled=not chosen["pdb_format"],
                     help="Load it alongside whatever is already in the scene"):
            _load_protein_structure(chosen["pdb_id"], replace=False)
    with o3:
        if st.button("↻ Replace", key="prot_replace", use_container_width=True,
                     disabled=not chosen["pdb_format"],
                     help="Load it as the only structure in the scene"):
            _load_protein_structure(chosen["pdb_id"], replace=True)

    if not chosen["pdb_format"]:
        st.caption(f"{chosen['pdb_id']} has {chosen['atom_count'] or '?'} atoms and is "
                   "deposited as mmCIF only — the PDB file format cannot hold it, and "
                   "every reader in this app parses PDB records. Pick another entry, "
                   "or open a single chain of it from RCSB by hand.")
    else:
        detail = [f"**{chosen['pdb_id']}**"]
        if chosen["title"]:
            detail.append(chosen["title"])
        st.caption(" — ".join(detail))
        extra = []
        if chosen["partners"]:
            extra.append("in complex with " + ", ".join(chosen["partners"][:3]))
        lig = pacc.notable_ligands(chosen)
        if lig:
            extra.append("bound: " + ", ".join(f"{l['code']} ({l['name']})"
                                               for l in lig[:3]))
        if chosen["mutations"]:
            extra.append(f"{chosen['mutations']} engineered mutation(s)")
        if (chosen["models"] or 1) > 1:
            extra.append(f"{chosen['models']}-model ensemble")
        if chosen["r_free"] is not None:
            extra.append(f"R-free {chosen['r_free']}")
        if extra:
            st.caption(" · ".join(extra))

    _protein_exports(prof)


def _protein_exports(prof: dict) -> None:
    """CSV / FASTA / text downloads for the protein's structure table."""
    st.divider()
    e1, e2, e3 = st.columns(3)
    stem = prof["accession"]
    with e1:
        st.download_button("⬇︎ Structures CSV", pacc.as_csv(prof),
                           f"{stem}_structures.csv", "text/csv", key="prot_csv",
                           use_container_width=True,
                           help="One row per PDB entry — opens in Excel or pandas")
    with e2:
        st.download_button("⬇︎ Sequence FASTA", pacc.as_fasta(prof),
                           f"{stem}.fasta", "text/plain", key="prot_fasta",
                           use_container_width=True,
                           help="The canonical UniProt sequence")
    with e3:
        st.download_button("⬇︎ Report", pacc.as_text(prof), f"{stem}_report.txt",
                           "text/plain", key="prot_txt", use_container_width=True,
                           help="The whole profile as plain text")


# ═══════════════════════════════════════════════════════════════════════════════
# S11: 👍 / 👎 on a reply saves (request, tool trace) as a few-shot candidate
# ═══════════════════════════════════════════════════════════════════════════════
# Appended to FEEDBACK_DIR/rag_candidates.jsonl, one line per click (a changed
# rating is a new line; the latest per id wins). Nothing here touches
# rag_examples.json — evals/curate_examples.py reviews, dedups and merges.

FEEDBACK_DIR = Path(os.environ.get("PARORA_FEEDBACK_DIR", Path(__file__).parent / "feedback"))
FEEDBACK_FILE = FEEDBACK_DIR / "rag_candidates.jsonl"


def _feedback_record(typed: str) -> dict:
    """What a thumbs click on the reply just produced needs: the request as
    run_agent saw it (a clarified request carries its chosen meaning), the
    calls in order, and the scene they ran against. Results are trimmed to
    their first line — the curate script reads names, args and ok, not data."""
    calls = [{"tool": e["tool"], "args": e.get("args", {}), "status": e.get("status"),
              "ok": e.get("ok"), "recovery": (e.get("recovery") or {}).get("step"),
              "result": str(e.get("result", "")).split("\n", 1)[0][:200]}
             for e in st.session_state.get("agent_trace", [])]
    return {"id": uuid.uuid4().hex[:12], "typed": typed,
            "request": st.session_state.get("current_request") or typed,
            "trace": calls, "structures": [x["pdb_id"] for x in structures()],
            "model": MODEL, "request_no": st.session_state.get("request_no", 0)}


def _save_feedback(msg: dict) -> None:
    """on_change of a reply's st.feedback widget: 1 = 👍, 0 = 👎, None = cleared."""
    fb = msg.get("fb")
    if not fb:
        return
    rating = st.session_state.get(f"fb_{fb['id']}")
    row = {**fb, "rating": {1: "up", 0: "down"}.get(rating, "cleared"),
           "reply": str(msg.get("content", ""))[:2000],
           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        _log(f"👍 Feedback {row['rating']} saved for “{fb['typed'][:60]}”")
    except OSError as e:
        _log(f"Feedback not saved: {e}", logging.WARNING)


# ═══════════════════════════════════════════════════════════════════════════════
# S13: background jobs in the chat column
# ═══════════════════════════════════════════════════════════════════════════════

JOB_FOLLOWUP_MARK = "[job finished]"


def _job_followup(job: dict, watch: dict) -> dict:
    """The request sent on the user's behalf when a watched job ends."""
    if job["status"] == "done":
        ask = (f"{JOB_FOLLOWUP_MARK} {job['id']} has finished. Do not start another "
               f"simulation: call analyze_trajectory with job_id {job['id']} and answer my "
               f"earlier request from its results: “{watch['request']}”")
        label = f"⏱ {job['id']} finished — analysing the trajectory"
    else:
        ask = (f"{JOB_FOLLOWUP_MARK} {job['id']} ended as {job['status']}. Do not start "
               f"another simulation: call job_status with job_id {job['id']} and tell me "
               f"what happened.")
        label = f"⏱ {job['id']} {job['status']}"
    return {"prompt": ask, "label": label}


@st.fragment(run_every=5)
def _jobs_poll_ui() -> None:
    """Live job lines; a watched job that ends queues its follow-up request."""
    watch = st.session_state.get("job_watch") or {}
    shown = [j for j in jobs.list_jobs()
             if j["status"] in ("queued", "running") or j["id"] in watch][-4:]
    for j in shown:
        prog = j.get("progress") or {}
        if j["status"] in ("queued", "running"):
            st.progress(min(max(float(prog.get("fraction") or 0.0), 0.0), 1.0),
                        text=md_run.describe(j))
        else:
            st.caption("⏱ " + md_run.describe(j))
    if st.session_state.get("clarify") or st.session_state.get("job_followup"):
        return                              # a pending question is answered first
    for j in shown:
        w = watch.get(j["id"])
        if w and not w["notified"] and j["status"] in jobs.FINAL:
            w["notified"] = True
            md_run.record_rate(j)
            if j["status"] == "cancelled":
                continue
            if w["analyze"] or j["status"] != "done":
                st.session_state.job_followup = _job_followup(j, w)
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# UI Layout
# ═══════════════════════════════════════════════════════════════════════════════

left, right = st.columns([1, 3])   # 25% chat/controls | 75% 3D viewer

with left:
    st.subheader("💬 Agent Chat")

    # Scrollable chat history container
    chat_container = st.container(height=420)
    with chat_container:
        for _mi, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # S21: the run's live panel, kept under the reply it produced,
                # so what the agent did can be read after the fact.
                if _act_title := activity_title(msg.get("activity")):
                    with st.expander(_act_title, expanded=False):
                        st.markdown(render_html(msg["activity"], live=False),
                                    unsafe_allow_html=True)
                # A reply that wrote files only ever said where they are on
                # disk — no use from another machine, and the equivalent
                # toolbar panel has always had a download button.
                for _fi, (_fp, _ft) in enumerate(msg.get("files") or []):
                    try:
                        _bytes = Path(_fp).read_bytes()
                    except OSError:
                        continue
                    st.download_button(f"⬇︎ {Path(_fp).name}", _bytes,
                                       Path(_fp).name, key=f"dl_{_mi}_{_fi}",
                                       help=f"Written by {_ft}",
                                       use_container_width=True)
                if msg.get("fb"):
                    st.feedback("thumbs", key=f"fb_{msg['fb']['id']}",
                                on_change=_save_feedback, args=(msg,))

    # ── Working context ──────────────────────────────────────────────────────
    # The agent applies an unqualified request to whatever protein is pinned
    # here, so it has to be visible before the message is sent rather than
    # inferred afterwards from the reply. Switching subject is this button, not
    # a turn of phrase the model has to guess at.
    _f = st.session_state.focus
    if _f:
        _who = _f["protein_name"] + (f" ({_f['gene']})" if _f["gene"] else "")
        _loaded = [k for k in _f["entries"] if find_structure(k)]
        _c1, _c2 = st.columns([3, 1.2])
        with _c1:
            st.caption(f"🎯 Working on **{_who}** · `{_f['accession']}` · "
                       + (", ".join(f"`{k}`" for k in _loaded) if _loaded
                          else "no structure loaded yet"))
        with _c2:
            if st.button("New search", key="focus_clear", use_container_width=True,
                         help="Forget this protein. Requests stop applying to it and "
                              "the next protein you name starts a fresh lookup."):
                clear_focus()
                st.rerun()

    # A question the agent asked last turn: each choice as a button, so the
    # user can answer with a click. Typing a reply works just as well — see
    # resolve_clarification().
    _clicked = None
    _pending = st.session_state.get("clarify")
    if _pending:
        st.caption("❔ Pick one, or type your own answer:")
        for _i, _o in enumerate(_pending["options"], 1):
            if st.button(f"{_i}. {_o['label']}", key=f"clarify_opt_{_i}",
                         use_container_width=True):
                _clicked = _o["label"]

    _jobs_poll_ui()

    # The Load panel has an uploader too; this is the same thing for someone
    # working only in the chat, who otherwise has no way to get a file off
    # their own machine into the scene (load_local takes a server path).
    with st.expander("📎 Upload a structure", expanded=False):
        _up = st.file_uploader("A .pdb / .cif file from this computer",
                               type=["pdb", "ent", "cif"], key="chat_upload",
                               label_visibility="collapsed")
        if _up is not None and st.session_state.get("_chat_upload_done") != _up.name:
            _res = register_uploaded_structure(_up.name, _up.getvalue())
            st.session_state._chat_upload_done = _up.name
            st.session_state.messages.append(
                {"role": "user", "content": f"📎 Uploaded {_up.name}"})
            st.session_state.messages.append(
                {"role": "assistant", "content": _res.summary})
            project_autosave_if_changed("upload")
            st.rerun()

    _typed = st.chat_input("e.g. Load pdb id, color chain A red.") or _clicked
    # S13: a finished job's follow-up runs like a typed request.
    _auto = None if _typed else st.session_state.pop("job_followup", None)
    if prompt := (_typed or (_auto or {}).get("prompt")):
        st.session_state.messages.append(
            {"role": "user", "content": _auto["label"] if _auto else prompt})
        # st.status() renders and updates live during run_agent() — unlike
        # st.spinner, it can carry a running trace of what the agent loop is
        # doing (thinking / running a tool / composing a reply), so the
        # screen-lock during a slow multi-turn request isn't a blank wait.
        with st.status("🤖 Working on it…", expanded=True) as status:
            reply = run_agent(prompt, status=status)
            st.session_state.messages.append({"role": "assistant", "content": reply,
                                              "fb": _feedback_record(prompt),
                                              "files": request_files(
                                                  st.session_state.get("request_no")),
                                              "activity": st.session_state.get(
                                                  "last_activity")})
            status.update(label="✅ Done", state="complete", expanded=False)
        st.rerun()

    with st.expander("🔍 Agent Debug Logs", expanded=False):
        # S22: the id to look this session up by afterwards (evals/turns.py).
        st.caption(f"Session `{session_id()}` — "
                   f"`python evals/turns.py --session {session_id()}`")
        for log in st.session_state.debug_logs[-30:]:   # Show only the most recent 30 entries
            st.write(log)
        if not st.session_state.debug_logs:
            st.write("No logs yet")

    # Compact state summary below the chat
    if structures():
        st.divider()
        if len(structures()) == 1:
            st.markdown(f"**Structure:** `{st.session_state.pdb_id}`")
        else:
            st.markdown("**Structures:** " + ", ".join(
                (f"`{x['pdb_id']}`*" if x["sid"] == st.session_state.active_sid
                 else f"`{x['pdb_id']}`") for x in structures()) +
                " — *\\* active*")
            for x in structures():
                if x["fit"]:
                    st.caption(f"↳ {x['pdb_id']} on {x.get('fit_reference', '?')}: {x['fit']}")
        if st.session_state.selections:
            st.markdown("**Named Selections:**")
            for name, expr in st.session_state.selections.items():
                short = expr[:40] + "..." if len(expr) > 40 else expr
                st.markdown(f"- `{name}`: {short}")
        st.markdown(f"**Representations:** {len(st.session_state.representations)}")

    # S9: undo the last request that changed the scene, and when to ask first.
    _stack = st.session_state.undo_stack
    _b1, _b2 = st.columns(2)
    with _b1:
        if st.button("↶ Undo", key="undo_btn", use_container_width=True,
                     disabled=not _stack,
                     help=(f"Undo “{_stack[-1]['label']}” — files it wrote go to "
                           f"{UNDO_TRASH}/" if _stack else "Nothing to undo")):
            _res = tool_undo_last()
            st.session_state.pop("_undo_base", None)
            st.session_state.messages.append({"role": "user", "content": "↶ Undo"})
            st.session_state.messages.append({"role": "assistant", "content": _res.summary})
            project_autosave_if_changed()
            st.rerun()
    with _b2:
        clear_clicked = st.button("🆕 Clear scene", type="secondary",
                                  use_container_width=True,
                                  help="Unload everything and start a new project — the "
                                       "current one stays saved. To keep working in this "
                                       "project with an empty viewer, use 📁 Project → "
                                       "Clear viewer.")
    st.selectbox(
        "Ask before", ["auto", "always", "never"], key="confirm_before",
        format_func={"auto": "Writes I did not ask for",
                     "always": "Every write and scene wipe",
                     "never": "Never (undo only)"}.get,
        help="When the agent stops for a Yes / No before acting. Scene changes can "
             "always be undone; 'auto' also asks before writing a file the request "
             "did not name, or one asked about as a question.")
    # S17: the session is saved as a project after every request; reopen one
    # here or by prompt ("continue my KRAS analysis"), and export its report.
    with st.expander("📁 Project", expanded=False):
        _proj = st.session_state.get("project")
        st.caption(f"**{_proj['name']}** — saved after every request" if _proj else
                   "Not saved yet — a project starts with the first result.")
        _ps = list_projects()
        if _ps:
            _pnames = {m["slug"]: f"{m['name']} · {m.get('updated', '')[:10]}" for m in _ps}
            _pick = st.selectbox("Saved projects", list(_pnames), format_func=_pnames.get,
                                 key="proj_pick")
            if st.button("Open", key="proj_open", use_container_width=True,
                         disabled=bool(_proj and _pick == _proj["slug"])):
                _res = open_project(_pick)
                st.session_state.messages.append({"role": "assistant", "content": _res.summary})
                st.session_state.pop("proj_report", None)
                project_autosave()
                st.rerun()
        if st.button("Export report", key="proj_export", use_container_width=True,
                     disabled=not (_proj or structures()),
                     help="Markdown (+ HTML/PDF when pandoc is installed): every request, "
                          "tool call, output and figure, and the steps that made each number."):
            st.session_state.proj_report = export_report_result("")
        if st.button("Replay steps", key="proj_replay", use_container_width=True,
                     disabled=not _proj,
                     help="Run this project's tool calls again in a separate session and "
                          "check each gives the same numbers. Your scene is not touched; "
                          "steps that write files or start jobs are not re-run."):
            with st.spinner("Replaying the project's steps…"):
                _res = replay_project()
            st.session_state.messages.append({"role": "assistant", "content": _res.summary})
            st.rerun()
        if st.button("Clear viewer, keep project", key="proj_clear_view",
                     use_container_width=True, disabled=not structures(),
                     help="Unload every structure but stay in this project: results, chat "
                          "and history are kept. ↶ Undo brings the scene back."):
            _push_undo("Clear viewer", _scene_snapshot(), [])
            _res = tool_clear_scene()
            st.session_state.messages.append({"role": "assistant", "content": _res.summary})
            st.rerun()
        _rep = st.session_state.get("proj_report")
        if _rep is not None:
            st.caption(_rep.summary)
            for _k, _mime in (("md", "text/markdown"), ("pdf", "application/pdf"),
                              ("html", "text/html")):
                _path = _rep.data.get(_k) if _rep.ok else None
                if _path and Path(_path).is_file():
                    st.download_button(f"⬇ {Path(_path).name}", Path(_path).read_bytes(),
                                       file_name=f"{_slugify(_rep.data['name'])}_{Path(_path).name}",
                                       mime=_mime, key=f"proj_dl_{_k}",
                                       use_container_width=True)
    if clear_clicked:
        # S17: save (and log) the current project first — a panel change since
        # the last request would be lost otherwise; the reset starts a new one.
        project_autosave_if_changed()
        st.session_state["_autosave_sig"] = st.session_state["_autosave_keys"] = None
        # Reset all session state keys to their defaults, except the setting
        for k, v in defaults.items():
            if k != "confirm_before":
                st.session_state[k] = copy.deepcopy(v)
        st.rerun()


# ── Toolbar: menu-bar mirror of the Load/Prepare/Style/Analyze/Simulate tabs ──
# Docked above the viewer rather than replacing the tabs below, so this can be
# sanity-checked side by side with the proven controls before the tabs go
# away. Streamlit has no native hover menu, so each top-level item is a
# click-to-open st.popover listing its sub-panels; picking one opens
# _toolbar_dialog as a modal, and closing it drops back to a script rerun that
# rebuilds the viewer from whatever the dialog just changed — the same
# session-state path the tabs already use, so the reflection in the view is
# automatic.
# Old Load/Prepare/Style/Analyze/Simulate tab strip below the viewer, kept
# only as a disabled sanity-check fallback now that the toolbar above the
# viewer covers the same panels. Flip to True to bring it back.
SHOW_LEGACY_TABS = False

TOOLBAR_DISPATCH = {
    ("Load", "Loaded"):               ("Load — Loaded structures", structure_manager_ui),
    ("Load", "Find by protein name"): ("Load — Find by protein name", protein_finder_ui),
    ("Prepare", None):                ("Prepare", prepare_ui),
    ("Style", "Representations"):     ("Style — Representations", representation_manager_ui),
    ("Style", "Labels"):              ("Style — Labels", label_ui),
    ("Style", "Ray-traced figure"):   ("Style — Ray-traced figure", render_ui),
    ("Analyze", "Measure"):           ("Analyze — Measure", measurement_ui),
    ("Analyze", "Interactions"):      ("Analyze — Interactions", interactions_ui),
    ("Analyze", "Highlight"):         ("Analyze — Highlight", highlight_ui),
    ("Analyze", "Summary"):           ("Analyze — Summary", structure_summary_ui),
    ("Analyze", "Sequence"):          ("Analyze — Sequence", sequence_browser_ui),
    ("Simulate", "MD · Amber"):       ("Simulate — MD — Amber", amber_ui),
    ("Simulate", "MD · GROMACS"):     ("Simulate — MD — GROMACS", gromacs_ui),
    ("Simulate", "MD · Rosetta"):     ("Simulate — MD — Rosetta", rosetta_ui),
    ("Simulate", "QM"):               ("Simulate — QM", quantum_ui),
    ("Simulate", "QM/MM"):            ("Simulate — QM/MM", oniom_ui),
    ("Simulate", "Membrane"):         ("Simulate — Membrane", membrane_ui),
}


def _forget_toolbar_dialog() -> None:
    st.session_state.toolbar_open = None


@st.dialog("PARORA", width="large", on_dismiss=_forget_toolbar_dialog)
def _toolbar_dialog() -> None:
    """
    The popup for whichever toolbar sub-option was just clicked.

    `on_dismiss` matters here: the dialog's own "x", Escape and click-outside
    all close it on the frontend only — by default nothing clears
    `toolbar_open` server-side, so the *next* rerun for any reason at all
    (even an unrelated button elsewhere on the page, like the light/dark
    toggle) sees it still set and pops the same dialog back up.
    """
    title, render_fn = TOOLBAR_DISPATCH[st.session_state.toolbar_open]
    st.subheader(title)
    render_fn()
    st.divider()
    if st.button("Close", key="toolbar_dialog_close"):
        _forget_toolbar_dialog()
        st.rerun()


def _tab_panel(pane: tuple, render_fn) -> None:
    """
    Render a tab's body, unless the toolbar dialog for that same pane is open.

    Both entry points call the identical `*_ui()` function, and Streamlit
    requires every widget key to be unique for the whole script run — calling
    a panel's function twice in one run (once here, once inside the open
    dialog) throws StreamlitDuplicateElementKey on its first hardcoded key.
    Skipping the tab's copy while its dialog twin is open keeps both entry
    points working without touching the widget keys inside every `*_ui()`.
    """
    if st.session_state.toolbar_open == pane:
        st.caption("Open in the toolbar dialog above.")
    else:
        render_fn()


with right:
    st.subheader("Interactive 3D Viewer")
    if structures():
        st.caption("**Load** a structure or find one by protein name, "
                   "**Prepare** it for calculation, **Style** the picture; "
                   "**Analyze** measures distances, interactions, composition "
                   "and sequence; **Simulate** sets up **MD** (Amber, GROMACS, "
                   "Rosetta), **QM**, **QM/MM** and the **Membrane** a "
                   "membrane protein needs first. The button at the right of "
                   "the viewer's own toolbar switches the background.")

    if structures():
        # The Load/Prepare/Style/Analyze/Simulate menu now lives inside the
        # viewer itself (build_ngl_html()'s #toolbar); it emits a "toolbar_open"
        # event that handle_viewer_event() folds into toolbar_open below, so
        # this dialog is the only piece of the old outer toolbar left here.
        if st.session_state.toolbar_open:
            _toolbar_dialog()

        # Reserve the viewer's slot now, but fill it at the end of this run:
        # the panels below mutate the structure registry and the representation
        # stack, and the viewer must be built from their post-edit state, not
        # the stale values this run started with.
        viewer_slot = st.container()

        # Every control sits in one always-visible tab row directly under the
        # viewer. They used to be a stack of collapsed expanders, which meant
        # that below a 700px viewer there was nothing on screen but headings —
        # a feature nobody scrolls to and expands is a feature that does not
        # exist.
        if SHOW_LEGACY_TABS:
            st.divider()
            # Five short labels, not eight with emoji. Streamlit scrolls a tab strip
            # that overflows its column, behind arrows small enough to miss — which
            # is exactly how "Interactions" and "Highlight" end up invisible on a
            # 75%-width column. Everything is one click deep at most.
            # Three groups rather than one long row: the things you do to a
            # structure (load it, clean it, style it), the things you measure on
            # it, and the calculations you set up from it. Every kind of
            # calculation -- molecular dynamics, quantum, QM/MM, and the membrane
            # a membrane protein needs before any of them -- lives under Simulate,
            # so the top row stays short enough to read at a glance instead of
            # scrolling behind arrows.
            panels = st.tabs(["Load", "Prepare", "Style", "Analyze", "Simulate"])
            with panels[0]:
                loaded_tab, finder_tab = st.tabs(["Loaded", "Find by protein name"])
                with loaded_tab:
                    _tab_panel(("Load", "Loaded"), structure_manager_ui)
                with finder_tab:
                    _tab_panel(("Load", "Find by protein name"), protein_finder_ui)
            with panels[1]:
                _tab_panel(("Prepare", None), prepare_ui)
            with panels[2]:
                style_tab, label_tab, render_tab = st.tabs(
                    ["Representations", "Labels", "Ray-traced figure"])
                with style_tab:
                    _tab_panel(("Style", "Representations"), representation_manager_ui)
                with label_tab:
                    _tab_panel(("Style", "Labels"), label_ui)
                with render_tab:
                    _tab_panel(("Style", "Ray-traced figure"), render_ui)
            with panels[3]:
                measure_tab, inter_tab, highlight_tab, summary_tab, sequence_tab = st.tabs(
                    ["Measure", "Interactions", "Highlight", "Summary", "Sequence"])
                with measure_tab:
                    _tab_panel(("Analyze", "Measure"), measurement_ui)
                with inter_tab:
                    _tab_panel(("Analyze", "Interactions"), interactions_ui)
                with highlight_tab:
                    _tab_panel(("Analyze", "Highlight"), highlight_ui)
                with summary_tab:
                    _tab_panel(("Analyze", "Summary"), structure_summary_ui)
                with sequence_tab:
                    _tab_panel(("Analyze", "Sequence"), sequence_browser_ui)
            with panels[4]:
                md_tab, qm_tab, qmmm_tab, membrane_tab = st.tabs(
                    ["MD", "QM", "QM/MM", "Membrane"])
                with md_tab:
                    amber_tab, gromacs_tab, rosetta_tab = st.tabs(
                        ["Amber", "GROMACS", "Rosetta"])
                    with amber_tab:
                        _tab_panel(("Simulate", "MD · Amber"), amber_ui)
                    with gromacs_tab:
                        _tab_panel(("Simulate", "MD · GROMACS"), gromacs_ui)
                    with rosetta_tab:
                        _tab_panel(("Simulate", "MD · Rosetta"), rosetta_ui)
                with qm_tab:
                    _tab_panel(("Simulate", "QM"), quantum_ui)
                with qmmm_tab:
                    _tab_panel(("Simulate", "QM/MM"), oniom_ui)
                with membrane_tab:
                    _tab_panel(("Simulate", "Membrane"), membrane_ui)

        with viewer_slot:
            # Mounted as a declared component so the toolbar's pen and style
            # menus can post changes back; falls back to the old one-way iframe
            # if the component directory is missing, in which case the in-viewer
            # editors stay inert and the side panels still do everything.
            if _viewer_component is not None:
                event = _viewer_component(html=build_ngl_html(), height=700,
                                          key="ngl_viewer", default=None)
                if handle_viewer_event(event):
                    st.rerun()
            else:
                st.components.v1.html(build_ngl_html().replace(NGL_JS, NGL_CDN),
                                      height=700, scrolling=False)
    else:
        st.info("Load a structure to begin. Try: **\"Load the insulin receptor\"**, "
                "**\"Fetch 3pp0\"**, or **\"What structures are there for EGFR?\"** — "
                "or use the panels below.")
        empty_load, empty_find = st.tabs(["Load a structure", "Find by protein name"])
        with empty_load:
            structure_manager_ui()
        with empty_find:
            protein_finder_ui()

    if not MDA_AVAILABLE:
        st.warning("MDAnalysis not installed — B-factor/proximity selections disabled. Run: `pip install MDAnalysis`")

# S17: toolbar panels change the scene without going through run_agent, so
# save at the end of every run when anything differs from the last save.
# A panel that calls st.rerun() stops this run early; the next run saves it.
project_autosave_if_changed()
