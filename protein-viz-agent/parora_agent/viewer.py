# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Scene -> NGL payload and the NGL.js HTML (build_ngl_html).

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.loop import *  # noqa: F401,F403

# NGL.js is shipped in viewer_component/ so the viewer needs no CDN. The name
# is relative: Streamlit serves it beside the component's page, server.py from
# a route of its own. A bare st.components.v1.html iframe has nothing to
# resolve it against, so that fallback swaps in NGL_CDN.
NGL_JS = "ngl-2.5.0.js"
NGL_CDN = "https://unpkg.com/ngl@2.5.0/dist/ngl.js"
# Where the vendored copy lives. A checkout without it (or a Dockerfile that
# lost the COPY line) would serve a relative src that 404s and draw an empty
# viewer, so ngl_src() names the CDN in that case instead — the fallback is
# only ever taken when the local file is genuinely absent.
NGL_LOCAL = Path(__file__).resolve().parent.parent / "viewer_component" / NGL_JS


def ngl_src() -> str:
    """The `src` build_ngl_html() puts on NGL's script tag.

    The vendored file name, which the viewer's host page resolves against its
    own URL (Streamlit serves the component directory; server.py has a route),
    unless that file is missing — then the CDN, which needs the network.
    """
    return NGL_JS if NGL_LOCAL.exists() else NGL_CDN


# ═══════════════════════════════════════════════════════════════════════════════
# NGL.js HTML renderer
# ═══════════════════════════════════════════════════════════════════════════════

def _viewer_payload() -> dict:
    """
    Describe the whole scene for the viewer as plain JSON-serialisable data.

    Building a data structure and handing it to one JS loop, rather than
    concatenating a block of JavaScript per structure, is what keeps the viewer
    code readable now that any number of structures can be open at once.

    Each structure carries `data`, the text of its file on the server's disk
    (the browser cannot read that path itself), so the viewer needs no network
    and draws the same coordinates the tools analysed. Only a PDB entry whose
    file is missing or empty falls back to `url`, streamed from RCSB; any other
    unreadable file has neither.
    """
    bg = state.background
    reps = state.representations
    payload = []

    for s in structures():
        rep_list = []
        for rep in reps:
            if not rep.get("visible", True):        # layer hidden via the eye toggle
                continue
            if not rep_applies_to(rep, s["sid"]):   # layer scoped to another structure
                continue
            color = rep.get("color", "element")
            if color == BY_STRUCTURE:
                color = s["color"]
            # On white, a rainbow protein cartoon washes out; chain colouring reads better.
            elif (bg == "white" and color in ("spectrum", "residueindex")
                    and rep.get("selection") == "protein"):
                color = "chainname"
            rep_list.append({
                "type": rep["type"],
                "sele": rep["selection"],
                "color": color,
                "opacity": round(1.0 - float(rep.get("transparency", 0.0)), 3),
            })

        # "Active only" hides the rest of the scene without forgetting that
        # they were shown, so turning it off puts everything back as it was.
        shown = bool(s["visible"]) and not (
            state.active_only and s["sid"] != state.active_sid)

        entry = {
            "sid": s["sid"], "label": s["pdb_id"], "color": s["color"],
            "visible": shown, "matrix": s.get("matrix"),
            "reps": rep_list, "url": None, "data": None,
            # Measured distances are drawn by NGL's distance representation,
            # which resolves each end of a pair itself — so the viewer shows the
            # same geometry the measurement was taken from, not a copy of the
            # number that could drift out of step with it.
        }
        try:
            entry["data"] = Path(s["path"]).read_text(errors="replace") or None
        except Exception:
            pass
        if entry["data"] is None and s["source"] == "rcsb":
            entry["url"] = f"https://files.rcsb.org/download/{s['pdb_id']}.pdb"
        payload.append(entry)

    return {
        "bg": bg,
        "structures": payload,
        "lines": _dashed_lines(),
        "labels": _label_points(),
        # Vocabularies for the in-viewer style menu, so the toolbar offers
        # exactly the names the Representations panel does.
        "repTypes": NGL_REP_TYPES,
        "colorSchemes": [[k, v] for k, v in NGL_COLOR_SCHEMES.items()],
        "selPresets": [[k, v] for k, v in SELECTION_PRESETS.items()],
        "labelColors": [[k, v] for k, v in LABEL_COLORS.items()],
        "activeOnly": bool(state.active_only),
        # A zoom target is a selection resolved against the active structure,
        # so the camera has to be aimed at that component, not whichever
        # happens to be first in the list.
        "activeSid": state.active_sid or "",
        "camTarget": state.camera_target or "",
        "snapName": "_".join(x["pdb_id"] for x in structures()) + "_view.png",
        # The camera is remembered per *set* of structures: restoring a
        # single-structure viewpoint onto a superposed pair would drop the user
        # somewhere arbitrary in the new scene.
        "camKey": "ngl_cam_" + "_".join(s["pdb_id"] for s in structures()),
    }


def _hex_to_rgb(value: str):
    """'#FFD34D' → [1.0, 0.83, 0.30], the 0–1 triple NGL's Shape API wants."""
    v = value.lstrip("#")
    return [int(v[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


MEASUREMENT_COLOR = "#FFFFFF"


def _dashed_lines() -> list:
    """
    Every interaction and measurement as a dashed line in world coordinates.

    Drawn through NGL's Shape API rather than its distance representation: a
    distance representation renders a solid line, and dashes are the universal
    convention for a non-covalent contact — a solid stick between two residues
    reads as a bond that is not there. Shape takes dashedCylinder directly.

    Endpoints are resolved here, in Python, from the atom indices recorded when
    the interaction was found, with the structure's superposition transform
    applied. That keeps the drawing and the reported number derived from the
    same coordinates.
    """
    lines = []

    def endpoint(record, colour, label, kind):
        entry = find_structure(record["sid"])
        if not entry or "a_index" not in record:
            return
        try:
            atoms = _atoms_of(entry, in_common_frame=True)
            a = atoms["xyz"][record["a_index"]]
            b = atoms["xyz"][record["b_index"]]
        except (IndexError, KeyError, OSError):
            return
        lines.append({
            "a": [round(float(v), 3) for v in a],
            "b": [round(float(v), 3) for v in b],
            "color": _hex_to_rgb(colour),
            "label": label,
            "type": kind,
        })

    for record in state.interactions:
        endpoint(record, ixn.TYPE_COLORS.get(record["type"], "#CCCCCC"),
                 f"{record.get('distance', 0):.2f} Å", record["type"])

    for record in state.measurements:
        endpoint(record, MEASUREMENT_COLOR,
                 f"{record.get('closest', 0):.2f} Å", "measurement")

    return lines


def _label_points():
    """
    Each pinned label as a point in the shared coordinate space.

    The anchor is recomputed here rather than stored on the annotation, so a
    label stays on its region after a superposition moves the structure, and a
    label whose target no longer resolves (the residues were stripped by a
    preparation step, say) quietly drops out instead of floating in space.
    """
    out = []
    for a in state.annotations:
        entry = find_structure(a["sid"])
        if not entry:
            continue
        try:
            indices, _, err = _resolve_label_target(entry, a["target"])
            if err or not indices:
                continue
            atoms = _atoms_of(entry, in_common_frame=True)
            out.append({
                "id":    a["id"],
                "xyz":   _label_anchor(atoms, indices, a.get("offset", 0.0)),
                "text":  a["text"],
                "color": _hex_to_rgb(a["color"]),
                "hex":   a["color"],
                "where": a["desc"] or a["target"],
                "size":  float(a.get("size", 4.0)),
            })
        except (IndexError, KeyError, OSError, ValueError):
            continue
    return out





def build_ngl_html() -> str:
    """
    Generate the full HTML/JS snippet that renders the current scene in NGL.js.

    Every loaded structure is drawn in one shared coordinate space, each with
    the representation layers scoped to it, and each with its superposition
    transform applied through NGL's Component.setTransform. Applying the fit as
    a transform rather than rewriting coordinates is what lets a superposition
    be undone or recomputed without reloading anything.

    Camera orientation is saved to and restored from localStorage so the
    viewpoint survives Streamlit reruns.

    The block also carries its own navigation layer, because NGL's stock
    controls assume a three-button mouse: an overlay toolbar (rotate/move mode,
    zoom, fit, reset, spin, help), remapped mouse bindings so Shift+left-drag
    pans, keyboard navigation with the arrow keys, and double-click to zoom
    into a residue. The chosen drag mode is remembered in localStorage.

    Returns:
        HTML string to pass to st.components.v1.html(), or "" if nothing is
        loaded.
    """
    if not structures():
        return ""

    cfg = _viewer_payload()
    bg = cfg["bg"]
    bg_label = "☀️ Light" if bg == "black" else "\U0001f319 Dark"
    # "</" inside a <script> would end the block early, whatever the JSON says.
    cfg_json = json.dumps(cfg).replace("</", "<\\/")

    legend_rows = "".join(
        f'<button class="leg" data-sid="{s["sid"]}" title="Show or hide {s["pdb_id"]}">'
        f'<span class="dot" style="background:{s["color"]}"></span>{s["pdb_id"]}</button>'
        for s in structures()
    ) if len(structures()) > 1 else ""

    shown_types = {x["type"] for x in state.interactions}
    key_rows = [(label, color) for kind, label, color in ixn.INTERACTION_TYPES
                if kind in shown_types]
    if state.measurements:
        key_rows.append(("Measured", MEASUREMENT_COLOR))
    ixn_key = "".join(f'<span style="color:{color}"><i></i>{label}</span>'
                      for label, color in key_rows)

    # The HTML is built from a plain template with __TOKEN__ placeholders rather
    # than an f-string: the JS/CSS below is full of braces, and doubling every
    # one of them makes the block unreadable and easy to break.
    tpl = r"""
    <div id="wrap" tabindex="0" style="position:relative;width:100%;height:680px;
         border:1px solid #555;border-radius:8px;overflow:hidden;background:__BG__;outline:none;">
      <div id="toolbar">
        <div class="tbgrp">
          <button data-act="tb-load">Load</button>
          <div class="tbdrop" data-top="Load" hidden>
            <button data-act="tb-pick" data-top="Load" data-sub="Loaded">Loaded</button>
            <button data-act="tb-pick" data-top="Load" data-sub="Find by protein name">Find by protein name</button>
          </div>
        </div>
        <div class="tbgrp">
          <button data-act="tb-pick" data-top="Prepare">Prepare</button>
        </div>
        <div class="tbgrp">
          <button data-act="tb-style">Style</button>
          <div class="tbdrop" data-top="Style" hidden>
            <button data-act="tb-pick" data-top="Style" data-sub="Representations">Representations</button>
            <button data-act="tb-pick" data-top="Style" data-sub="Labels">Labels</button>
            <button data-act="tb-pick" data-top="Style" data-sub="Ray-traced figure">Ray-traced figure</button>
          </div>
        </div>
        <div class="tbgrp">
          <button data-act="tb-analyze">Analyze</button>
          <div class="tbdrop" data-top="Analyze" hidden>
            <button data-act="tb-pick" data-top="Analyze" data-sub="Measure">Measure</button>
            <button data-act="tb-pick" data-top="Analyze" data-sub="Interactions">Interactions</button>
            <button data-act="tb-pick" data-top="Analyze" data-sub="Highlight">Highlight</button>
            <button data-act="tb-pick" data-top="Analyze" data-sub="Summary">Summary</button>
            <button data-act="tb-pick" data-top="Analyze" data-sub="Sequence">Sequence</button>
          </div>
        </div>
        <div class="tbgrp">
          <button data-act="tb-simulate">Simulate</button>
          <div class="tbdrop" data-top="Simulate" hidden>
            <button data-act="tb-pick" data-top="Simulate" data-sub="MD &middot; Amber">MD &middot; Amber</button>
            <button data-act="tb-pick" data-top="Simulate" data-sub="MD &middot; GROMACS">MD &middot; GROMACS</button>
            <button data-act="tb-pick" data-top="Simulate" data-sub="MD &middot; Rosetta">MD &middot; Rosetta</button>
            <button data-act="tb-pick" data-top="Simulate" data-sub="QM">QM</button>
            <button data-act="tb-pick" data-top="Simulate" data-sub="QM/MM">QM/MM</button>
            <button data-act="tb-pick" data-top="Simulate" data-sub="Membrane">Membrane</button>
          </div>
        </div>
        <div class="tbgrp tbgrp-right">
          <button data-act="tb-bg" title="Switch the viewer background">__BG_LABEL__</button>
        </div>
      </div>
      <div id="viewport" style="width:100%;height:100%;"></div>

      <!-- Navigation toolbar: overlays the canvas so the structure can be moved
           without a three-button mouse. -->
      <div id="nav">
        <div class="grp">
          <button data-act="rotate" class="mode on" title="Left-drag spins the structure (R)">&#8635; Rotate</button>
          <button data-act="pan"    class="mode"    title="Left-drag slides the structure around (M)">&#10021; Move</button>
        </div>
        <div class="grp">
          <button data-act="zin"  title="Zoom in (+)">&#43;</button>
          <button data-act="zout" title="Zoom out (&#8722;)">&#8722;</button>
        </div>
        <div class="grp">
          <button data-act="fit"   title="Fit everything in view (F)">&#9974; Fit</button>
          <button data-act="reset" title="Forget the saved viewpoint and start over">&#8634; Reset</button>
          <button data-act="spin"  title="Toggle auto-spin (S)">&#9862; Spin</button>
        </div>
        <div class="grp">
          <button data-act="pen"   title="Label mode: click the structure to write on it (L)">&#9998; Label</button>
          <button data-act="style" title="Change how the active structure is drawn (Y)">&#127912; Style</button>
        </div>
        <div class="grp">
          <button data-act="solo"  title="Draw only the active structure (O)">&#9678; Active only</button>
        </div>
        <div class="grp">
          <button data-act="snap" title="Save exactly this view as a PNG (P)">&#128247; PNG</button>
          <button data-act="help" title="Show all mouse and keyboard controls">?</button>
        </div>
      </div>

      <!-- Label mode. Placing one is a click on the structure; the list below
           is how an existing label gets renamed or removed without leaving
           the picture. -->
      <div id="penbox" hidden>
        <div class="hd">&#9998; Label mode
          <button class="x" data-act="pen-close" title="Leave label mode">&times;</button></div>
        <div class="tip">Click anywhere on the structure to label that residue.</div>
        <div class="row">
          <label>Colour</label><select id="pen-color"></select>
          <label>Push out</label><input id="pen-offset" type="number" value="0" min="0" max="120" step="5">
        </div>
        <div id="pen-list"></div>
      </div>

      <!-- Style menu. Applies to the active structure by default, which is
           what "active only" is for: seeing the change on one structure
           without the others in the way. -->
      <div id="stylebox" hidden>
        <div class="hd">&#127912; Style
          <button class="x" data-act="style-close" title="Close">&times;</button></div>
        <div class="row"><label>Apply to</label><select id="st-scope">
          <option value="active">active structure</option>
          <option value="all">every structure</option></select></div>
        <div class="row"><label>Part</label><select id="st-sele"></select></div>
        <div class="row"><label>Draw as</label><select id="st-type"></select></div>
        <div class="row"><label>Colour</label><select id="st-color"></select></div>
        <div class="row"><label>Transparency</label>
          <input id="st-alpha" type="range" min="0" max="1" step="0.05" value="0">
          <span id="st-alpha-v">0.00</span></div>
        <div class="row"><button class="btn" data-act="style-apply">Apply</button></div>
      </div>

      <!-- One chip per structure; clicking one shows or hides it. Empty when
           only a single structure is loaded. -->
      <div id="legend">__LEGEND__</div>

      <!-- Colour key for detected interactions; empty when none are drawn. -->
      <div id="ixnkey">__IXNKEY__</div>

      <div id="hint">Drag&nbsp;= rotate &nbsp;·&nbsp; <b>Shift</b>+drag or right-drag&nbsp;= move &nbsp;·&nbsp;
           scroll&nbsp;= zoom &nbsp;·&nbsp; <b>L</b>&nbsp;= label &nbsp;·&nbsp; <b>Y</b>&nbsp;= style &nbsp;·&nbsp;
           <b>O</b>&nbsp;= active only</div>

      <!-- Snapshot overlay. The image is shown, not only downloaded: an
           embedded iframe may not be permitted to start a download, and a
           visible image can always be saved with right-click. -->
      <div id="snapbox" style="display:none;">
        <div class="row">
          <b>Snapshot</b>
          <span style="flex:1"></span>
          <a id="snaplink" class="btn" download>&#11015; Download</a>
          <button class="btn" data-act="snap-close">Close</button>
        </div>
        <img id="snapimg" alt="">
        <div id="snapnote"></div>
      </div>

      <div id="helpbox" style="display:none;">
        <b>Mouse</b>
        <table>
          <tr><td>Left drag</td><td>rotate &mdash; or slide, in <i>Move</i> mode</td></tr>
          <tr><td>Shift&nbsp;/&nbsp;Ctrl + left drag</td><td>move (pan)</td></tr>
          <tr><td>Right drag &middot; middle drag</td><td>move (pan)</td></tr>
          <tr><td>Ctrl + Shift + left drag</td><td>zoom</td></tr>
          <tr><td>Scroll wheel / two&#8209;finger</td><td>zoom</td></tr>
          <tr><td>Shift + scroll</td><td>depth of field / focus slab</td></tr>
          <tr><td>Click an atom</td><td>centre the camera on it</td></tr>
          <tr><td>Double-click an atom</td><td>zoom right in on that residue</td></tr>
          <tr><td>Double-click the background</td><td>fit everything back in view</td></tr>
          <tr><td>Hover</td><td>identify the atom / residue</td></tr>
          <tr><td>Right-click two atoms</td><td>measure the distance between them</td></tr>
        </table>
        <b>Keyboard</b> <span class="dim">&mdash; with the pointer over the viewer</span>
        <table>
          <tr><td>Arrow keys</td><td>move the structure</td></tr>
          <tr><td>Shift + arrows</td><td>rotate</td></tr>
          <tr><td>+ &nbsp;/&nbsp; &#8722;</td><td>zoom in / out</td></tr>
          <tr><td>R &nbsp;/&nbsp; M</td><td>rotate mode / move mode</td></tr>
          <tr><td>P</td><td>save this view as a PNG</td></tr>
          <tr><td>F &nbsp;/&nbsp; S</td><td>fit the <i>active</i> structure / auto-spin</td></tr>
          <tr><td>L</td><td>label mode &mdash; click the structure to write on it</td></tr>
          <tr><td>Y</td><td>style menu for the active structure</td></tr>
          <tr><td>O</td><td>draw only the active structure</td></tr>
          <tr><td>1 &hellip; 9</td><td>make that structure active</td></tr>
          <tr><td>Shift + 1 &hellip; 9</td><td>show or hide that structure</td></tr>
        </table>
        <b>Several structures at once</b>
        <table>
          <tr><td>Click a chip</td><td>make that structure the active one</td></tr>
          <tr><td>Click its coloured dot</td><td>show or hide it, without a reload</td></tr>
          <tr><td><i>Active only</i></td><td>hide everything but the active structure</td></tr>
          <tr><td><i>Fit</i> &nbsp;/&nbsp; <i>Reset</i></td><td>frame the active one / frame everything</td></tr>
        </table>
        <button data-act="help" class="close">Close</button>
      </div>
    </div>

    <style>
      #toolbar{position:absolute;top:0;left:0;width:100%;height:34px;z-index:12;
               display:flex;align-items:center;gap:4px;padding:0 8px;box-sizing:border-box;
               background:#650032;border-bottom:2px solid #BE9F2F;
               font:12px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
      #toolbar button{background:transparent;border:1px solid rgba(255,255,255,.22);
               border-radius:5px;color:#e8e8ea;padding:4px 10px;cursor:pointer;font:inherit;}
      #toolbar button:hover{background:rgba(255,255,255,.18);}
      .tbgrp{position:relative;}
      .tbgrp-right{margin-left:auto;}
      .tbdrop{position:absolute;top:100%;left:0;z-index:13;display:flex;flex-direction:column;
              min-width:190px;background:rgba(20,20,24,.94);border:1px solid #BE9F2F;
              border-radius:6px;padding:4px;box-shadow:0 6px 18px rgba(0,0,0,.4);}
      .tbdrop[hidden]{display:none;}
      .tbdrop button{background:transparent;border:0;color:#e8e8ea;text-align:left;
              padding:6px 8px;border-radius:4px;cursor:pointer;font:inherit;white-space:nowrap;}
      .tbdrop button:hover{background:rgba(255,255,255,.15);}
      #nav{position:absolute;top:42px;left:8px;display:flex;gap:8px;flex-wrap:wrap;
           font:12px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;z-index:10;}
      #nav .grp{display:flex;background:rgba(20,20,24,.72);border:1px solid rgba(255,255,255,.16);
                border-radius:7px;overflow:hidden;}
      #nav button{background:transparent;border:0;border-right:1px solid rgba(255,255,255,.12);
                  color:#e8e8ea;padding:6px 10px;cursor:pointer;font:inherit;white-space:nowrap;}
      #nav .grp button:last-child{border-right:0;}
      #nav button:hover{background:rgba(255,255,255,.18);}
      #nav button.on{background:#650032;color:#fff;}
      #penbox,#stylebox{position:absolute;top:78px;left:8px;z-index:20;width:264px;
              background:rgba(20,20,24,.94);border:1px solid rgba(255,255,255,.2);
              border-radius:8px;color:#e8e8ea;padding:8px 10px 10px;
              font:12px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
              box-shadow:0 6px 22px rgba(0,0,0,.45);}
      #stylebox{left:auto;right:8px;top:44px;}
      #penbox[hidden],#stylebox[hidden]{display:none;}
      #penbox .hd,#stylebox .hd{font-weight:600;margin-bottom:6px;display:flex;
              align-items:center;justify-content:space-between;}
      #penbox .x,#stylebox .x{background:transparent;border:0;color:#bbb;cursor:pointer;
              font-size:15px;line-height:1;padding:0 2px;}
      #penbox .tip{color:#aab;margin-bottom:7px;}
      #penbox .row,#stylebox .row{display:flex;align-items:center;gap:6px;margin-bottom:6px;}
      #penbox label,#stylebox label{flex:0 0 76px;color:#aab;}
      #penbox select,#penbox input,#stylebox select,#stylebox input{flex:1;min-width:0;
              background:#15151a;color:#e8e8ea;border:1px solid rgba(255,255,255,.22);
              border-radius:5px;padding:3px 5px;font:inherit;}
      #stylebox #st-alpha-v{flex:0 0 34px;text-align:right;color:#aab;}
      .btn{background:#650032;border:0;color:#fff;border-radius:5px;padding:5px 12px;
              cursor:pointer;font:inherit;}
      #pen-list{max-height:150px;overflow:auto;margin-top:4px;}
      #pen-list .lbl{display:flex;align-items:center;gap:6px;padding:3px 0;
              border-top:1px solid rgba(255,255,255,.1);}
      #pen-list .lbl b{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;
              white-space:nowrap;font-weight:600;}
      #pen-list .lbl small{color:#8a8a97;flex:0 0 auto;max-width:88px;overflow:hidden;
              text-overflow:ellipsis;white-space:nowrap;}
      #pen-list .lbl button{background:transparent;border:0;color:#bbb;cursor:pointer;padding:0 3px;}
      #pen-list .lbl button:hover{color:#fff;}
      #wrap.penning #viewport{cursor:crosshair;}
      #legend .leg.active{outline:2px solid #BE9F2F;outline-offset:-2px;}
      #legend{position:absolute;top:42px;right:8px;z-index:10;display:flex;flex-direction:column;
              gap:4px;align-items:flex-end;
              font:12px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
      #legend .leg{display:flex;align-items:center;gap:7px;cursor:pointer;font:inherit;
                   background:rgba(20,20,24,.72);border:1px solid rgba(255,255,255,.16);
                   border-radius:7px;color:#e8e8ea;padding:6px 10px;}
      #legend .leg:hover{background:rgba(255,255,255,.18);}
      #legend .leg.off{opacity:.4;text-decoration:line-through;}
      #legend .dot{width:10px;height:10px;border-radius:50%;display:inline-block;
                   box-shadow:0 0 0 1px rgba(255,255,255,.35);}
      #ixnkey{position:absolute;bottom:8px;right:8px;z-index:10;display:flex;
              flex-direction:column;gap:3px;align-items:flex-end;
              font:11px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
      #ixnkey span{display:flex;align-items:center;gap:6px;color:#e8e8ea;
                   background:rgba(20,20,24,.66);padding:3px 8px;border-radius:5px;}
      #ixnkey i{width:14px;height:0;border-top:2px dashed currentColor;display:block;}
      #snapbox{position:absolute;inset:12px;z-index:30;overflow:auto;
               background:rgba(16,16,20,.97);border:1px solid rgba(255,255,255,.2);
               border-radius:8px;padding:10px 12px;color:#e8e8ea;
               font:12px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
      #snapbox .row{display:flex;align-items:center;gap:8px;margin-bottom:8px;}
      #snapbox .btn{background:#650032;border:0;color:#fff;padding:5px 12px;
                    border-radius:5px;cursor:pointer;font:inherit;text-decoration:none;}
      #snapbox img{max-width:100%;border-radius:6px;
                   background:repeating-conic-gradient(#2a2a30 0% 25%,#1c1c22 0% 50%)
                              50%/16px 16px;}
      #snapnote{margin-top:8px;color:#b9bcc4;}
      #hint{position:absolute;bottom:8px;left:10px;z-index:10;pointer-events:none;
            font:11px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#e8e8ea;
            background:rgba(20,20,24,.6);padding:4px 8px;border-radius:5px;
            opacity:.85;transition:opacity .6s;}
      #hint.fade{opacity:0;}
      #helpbox{position:absolute;top:80px;left:8px;z-index:20;max-width:440px;
               background:rgba(20,20,24,.94);border:1px solid rgba(255,255,255,.18);
               border-radius:8px;padding:12px 14px;color:#e8e8ea;
               font:12px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
      #helpbox table{border-collapse:collapse;margin:6px 0 12px;}
      #helpbox td{padding:2px 14px 2px 0;vertical-align:top;}
      #helpbox td:first-child{color:#9fd0ff;white-space:nowrap;}
      #helpbox .dim{color:#9a9aa2;font-weight:normal;}
      #helpbox .close{background:#650032;border:0;color:#fff;padding:5px 12px;
                      border-radius:5px;cursor:pointer;font:inherit;}
    </style>

    <script src="__NGL_JS__"></script>
    <script>
    (function(){
        var CFG      = __CFG__;
        var CAM_KEY  = CFG.camKey;
        var MODE_KEY = "ngl_dragmode";
        var wrap = document.getElementById("wrap");

        function saveCam(stage) {
            try {
                var o = stage.viewerControls.getOrientation();
                localStorage.setItem(CAM_KEY, JSON.stringify(Array.from(o.elements)));
            } catch(e) {}
        }

        function restoreCam(stage) {
            try {
                var raw = localStorage.getItem(CAM_KEY);
                if (!raw) return false;
                var arr = JSON.parse(raw);
                var o = stage.viewerControls.getOrientation();
                o.elements.set(new Float32Array(arr));
                stage.viewerControls.orient(o);
                return true;
            } catch(e) { return false; }
        }

        var stage = new NGL.Stage("viewport", {backgroundColor: CFG.bg});
        var comps = {};          // sid -> loaded NGL component
        var spinning = false;
        var snapUrl = null;      // object URL of the most recent snapshot

        // ── Mouse bindings ───────────────────────────────────────────────────
        // NGL's stock preset only pans on right/middle-drag and puts zoom on
        // Shift+drag, which is unusable on a trackpad or one-button mouse.
        // Shift-drag is remapped to pan (the convention in most viewers) and
        // zoom moves to Ctrl+Shift; the scroll wheel already zooms.
        var MA = NGL.MouseActions, MC = stage.mouseControls;
        ["drag-left", "drag-right", "drag-middle",
         "drag-shift-left", "drag-ctrl-left", "drag-ctrl-shift-left"
        ].forEach(function(t){ MC.remove(t); });
        MC.add("drag-right",           MA.panDrag);
        MC.add("drag-middle",          MA.panDrag);
        MC.add("drag-shift-left",      MA.panDrag);
        MC.add("drag-ctrl-left",       MA.panDrag);
        MC.add("drag-ctrl-shift-left", MA.zoomDrag);

        function setMode(mode) {
            MC.remove("drag-left");
            MC.add("drag-left", mode === "pan" ? MA.panDrag : MA.rotateDrag);
            wrap.querySelectorAll("#nav .mode").forEach(function(b){
                b.classList.toggle("on", b.dataset.act === mode);
            });
            try { localStorage.setItem(MODE_KEY, mode); } catch(e) {}
        }
        var savedMode = "rotate";
        try { savedMode = localStorage.getItem(MODE_KEY) || "rotate"; } catch(e) {}
        setMode(savedMode === "pan" ? "pan" : "rotate");

        // ── Per-structure visibility ─────────────────────────────────────────
        // Toggled from the legend chips or the number keys. This is local to
        // the page on purpose: comparing two superposed structures means
        // flicking one on and off repeatedly, and a Streamlit rerun per click
        // would reload the scene every time.
        function toggleStructure(sid) {
            var comp = comps[sid];
            if (!comp) return;
            var on = !comp.visible;
            comp.setVisibility(on);
            var chip = wrap.querySelector('.leg[data-sid="' + sid + '"]');
            if (chip) chip.classList.toggle("off", !on);
        }
        wrap.addEventListener("click", function(e){
            var chip = e.target.closest(".leg");
            if (!chip) return;
            e.preventDefault();
            // The coloured dot keeps the old local show/hide — flicking a
            // structure on and off to compare it has to stay instant. The rest
            // of the chip makes that structure the active one, which is a real
            // state change and so does go back to Python.
            if (e.target.classList.contains("dot")) { toggleStructure(chip.dataset.sid); }
            else if (chip.dataset.sid !== CFG.activeSid) {
                emit({kind: "set_active", sid: chip.dataset.sid});
            }
        });

        // ── Bridge to Python ─────────────────────────────────────────────────
        // window.paroraEmit is installed by viewer_component/index.html. When
        // the viewer is mounted the old one-way way it is absent, and the
        // in-viewer editors simply do nothing rather than failing loudly.
        function emit(o){
            if (window.paroraEmit) { window.paroraEmit(o); }
            else { console.warn("PARORA viewer: no bridge; use the side panels."); }
        }

        // ── In-viewer Load/Prepare/Style/Analyze/Simulate toolbar ─────────────
        // Mirrors the Streamlit-native toolbar above the viewer: a top-level
        // click opens its sub-panel dropdown, and picking a sub-item emits the
        // same (top, sub) pair that toolbar_open holds, so handle_viewer_event
        // routes it through the identical TOOLBAR_DISPATCH/_toolbar_dialog path
        // — one dialog, reachable from either toolbar.
        function closeTbDrops(){
            wrap.querySelectorAll(".tbdrop").forEach(function(d){ d.hidden = true; });
        }
        function toggleTbDrop(top){
            var drop = wrap.querySelector('.tbdrop[data-top="' + top + '"]');
            if (!drop) return;
            var opening = drop.hidden;
            closeTbDrops();
            drop.hidden = !opening;
        }

        function sidOfComponent(c){
            for (var k in comps) { if (comps[k] === c) return k; }
            return CFG.activeSid || "";
        }

        function fillSelect(el, pairs, selected){
            if (!el) return;
            el.innerHTML = "";
            pairs.forEach(function(p){
                var o = document.createElement("option");
                o.value = p[1]; o.textContent = p[0];
                if (p[1] === selected) o.selected = true;
                el.appendChild(o);
            });
        }

        // ── A text box floating at the click, instead of window.prompt, which
        //    a sandboxed component iframe is allowed to suppress. ────────────
        function askAt(px, py, initial, cb){
            var old = wrap.querySelector(".askbox");
            if (old) old.remove();
            var box = document.createElement("input");
            box.className = "askbox";
            box.value = initial || "";
            box.placeholder = "label text, Enter to place";
            box.style.cssText = "position:absolute;z-index:40;left:" +
                Math.max(4, Math.min(px, wrap.clientWidth - 190)) + "px;top:" +
                Math.max(4, Math.min(py, wrap.clientHeight - 34)) + "px;width:180px;" +
                "background:#15151a;color:#e8e8ea;border:1px solid #BE9F2F;border-radius:5px;" +
                "padding:5px 7px;font:12px -apple-system,BlinkMacSystemFont,sans-serif;";
            wrap.appendChild(box);
            box.focus(); box.select();
            box.addEventListener("keydown", function(ev){
                ev.stopPropagation();
                if (ev.key === "Enter") { var v = box.value.trim(); box.remove(); if (v) cb(v); }
                else if (ev.key === "Escape") { box.remove(); }
            });
            box.addEventListener("blur", function(){ setTimeout(function(){ box.remove(); }, 120); });
        }

        // ── Label mode ───────────────────────────────────────────────────────
        var penning = false;

        function renderPenList(){
            var host = document.getElementById("pen-list");
            if (!host) return;
            host.innerHTML = "";
            (CFG.labels || []).forEach(function(l){
                var row = document.createElement("div");
                row.className = "lbl";
                row.innerHTML =
                    '<span class="dot" style="background:' + (l.hex || "#FFD24A") + '"></span>' +
                    '<b></b><small></small>' +
                    '<button data-edit="1" title="Rename">&#9998;</button>' +
                    '<button data-del="1" title="Remove">&times;</button>';
                row.querySelector("b").textContent = l.text;
                row.querySelector("small").textContent = l.where || "";
                row.querySelector('[data-edit]').addEventListener("click", function(){
                    askAt(20, 90, l.text, function(v){
                        emit({kind: "edit_label", id: l.id, text: v});
                    });
                });
                row.querySelector('[data-del]').addEventListener("click", function(){
                    emit({kind: "delete_label", id: l.id});
                });
                host.appendChild(row);
            });
            if (!(CFG.labels || []).length) {
                host.innerHTML = '<div class="tip" style="padding-top:5px">No labels yet.</div>';
            }
        }

        function setPen(on){
            penning = on;
            wrap.classList.toggle("penning", on);
            var box = document.getElementById("penbox");
            if (box) box.hidden = !on;
            var b = wrap.querySelector('button[data-act="pen"]');
            if (b) b.classList.toggle("on", on);
            if (on) { setStyleBox(false); renderPenList(); }
        }

        // A click on the structure while in label mode writes on the residue
        // that was hit, in the same chain/residue spelling the rest of the app
        // uses, so the label survives a rerun as a real annotation rather than
        // as a floating point in space.
        stage.signals.clicked.add(function(pp){
            if (!penning) return;
            var atom = pp && (pp.atom || pp.closestBondAtom);
            if (!atom) return;
            var target = (atom.chainname ? atom.chainname + "/" : "") + atom.resno;
            var sid = sidOfComponent(pp.component);
            var m = pp.canvasPosition || {x: 40, y: 60};
            askAt(m.x + 12, m.y + 12, "", function(text){
                emit({kind: "add_label", sid: sid, target: target, text: text,
                      color: (document.getElementById("pen-color") || {}).value || "yellow",
                      offset: parseFloat((document.getElementById("pen-offset") || {}).value || 0)});
            });
        });

        // ── Style menu ───────────────────────────────────────────────────────
        function setStyleBox(on){
            var box = document.getElementById("stylebox");
            if (box) box.hidden = !on;
            var b = wrap.querySelector('button[data-act="style"]');
            if (b) b.classList.toggle("on", on);
            if (on) setPen(false);
        }

        (function initMenus(){
            fillSelect(document.getElementById("st-type"),
                       (CFG.repTypes || []).map(function(t){ return [t, t]; }), "cartoon");
            fillSelect(document.getElementById("st-color"), CFG.colorSchemes || [], "residueindex");
            fillSelect(document.getElementById("st-sele"), CFG.selPresets || [], "all");
            fillSelect(document.getElementById("pen-color"),
                       (CFG.labelColors || []).map(function(c){ return [c[0], c[0]]; }), "yellow");
            var a = document.getElementById("st-alpha"), av = document.getElementById("st-alpha-v");
            if (a && av) a.addEventListener("input", function(){ av.textContent = (+a.value).toFixed(2); });
            var solo = wrap.querySelector('button[data-act="solo"]');
            if (solo) solo.classList.toggle("on", !!CFG.activeOnly);
            var chip = wrap.querySelector('.leg[data-sid="' + CFG.activeSid + '"]');
            if (chip) chip.classList.add("active");
        })();

        // ── Double-click: zoom into the residue under the cursor, or, on empty
        //    background, fit the whole scene back in view. (Single-click
        //    re-centring and the hover tooltip are NGL defaults.)
        stage.mouseObserver.signals.doubleClicked.add(function(x, y){
            var pp = null;
            try { pp = stage.pickingControls.pick(x, y); } catch(e) {}
            var atom = pp ? (pp.atom || pp.closestBondAtom) : null;
            if (atom && pp.component) {
                var chain = atom.chainname ? (":" + atom.chainname) : "";
                pp.component.autoView(atom.resno + chain, 500);
            } else {
                stage.autoView(500);
            }
            setTimeout(function(){ saveCam(stage); }, 700);
        });

        // ── Toolbar ──────────────────────────────────────────────────────────
        var actions = {
            rotate: function(){ setMode("rotate"); },
            pan:    function(){ setMode("pan"); },
            zin:    function(){ stage.viewerControls.zoom(0.15); },
            zout:   function(){ stage.viewerControls.zoom(-0.15); },
            // Fit frames the *active* structure. With several loaded, fitting
            // the whole scene is what kept dragging a half-off-screen partner
            // back into the picture while the user was working on one of them.
            // Reset still frames everything.
            fit:    function(){
                        var c = comps[CFG.activeSid];
                        if (c && c.visible) { c.autoView(400); } else { stage.autoView(400); }
                    },
            reset:  function(){
                        try { localStorage.removeItem(CAM_KEY); } catch(e) {}
                        stage.autoView(400);
                    },
            spin:   function(){
                        spinning = !spinning;
                        stage.setSpin(spinning);
                        var b = wrap.querySelector('button[data-act="spin"]');
                        if (b) b.classList.toggle("on", spinning);
                    },
            pen:    function(){ setPen(!penning); },
            "pen-close": function(){ setPen(false); },
            style:  function(){ setStyleBox(document.getElementById("stylebox").hidden); },
            "style-close": function(){ setStyleBox(false); },
            "style-apply": function(){
                        emit({kind: "set_style",
                              sid: CFG.activeSid,
                              scope: document.getElementById("st-scope").value,
                              selection: document.getElementById("st-sele").value,
                              rep_type: document.getElementById("st-type").value,
                              color: document.getElementById("st-color").value,
                              transparency: parseFloat(document.getElementById("st-alpha").value)});
                    },
            solo:   function(){ emit({kind: "active_only", value: !CFG.activeOnly}); },
            help:   function(){
                        var h = document.getElementById("helpbox");
                        h.style.display = (h.style.display === "none") ? "block" : "none";
                    },
            // Exported by NGL itself, from the same renderer and the same
            // camera that drew the viewport. This is the only export that is
            // guaranteed to match what is on screen — the PyMOL path re-builds
            // the scene in a different program and cannot be identical.
            snap:   function(){
                        var box  = document.getElementById("snapbox");
                        var img  = document.getElementById("snapimg");
                        var link = document.getElementById("snaplink");
                        var note = document.getElementById("snapnote");
                        box.style.display = "block";
                        img.removeAttribute("src");
                        link.removeAttribute("href");
                        note.textContent = "Rendering…";
                        stage.makeImage({factor: 3, antialias: true,
                                         trim: false, transparent: false})
                            .then(function(blob){
                                if (snapUrl) { URL.revokeObjectURL(snapUrl); }
                                snapUrl = URL.createObjectURL(blob);
                                img.src = snapUrl;
                                link.href = snapUrl;
                                link.download = CFG.snapName;
                                note.textContent =
                                    "Exactly what the viewer shows, at 3× the on-screen "
                                    + "resolution. Click Download — or, if your browser "
                                    + "blocks that here, right-click the image and "
                                    + "choose Save image as…";
                            })
                            .catch(function(e){
                                note.textContent = "Could not render the image: " + e;
                            });
                    },
            "snap-close": function(){
                        document.getElementById("snapbox").style.display = "none";
                    },
            "tb-load":     function(){ toggleTbDrop("Load"); },
            "tb-style":    function(){ toggleTbDrop("Style"); },
            "tb-analyze":  function(){ toggleTbDrop("Analyze"); },
            "tb-simulate": function(){ toggleTbDrop("Simulate"); },
            "tb-pick":     function(btn){
                        closeTbDrops();
                        emit({kind: "toolbar_open", top: btn.dataset.top,
                              sub: btn.dataset.sub || null});
                    },
            "tb-bg":       function(){ emit({kind: "toggle_bg"}); }
        };
        wrap.addEventListener("click", function(e){
            var btn = e.target.closest("[data-act]");
            if (!btn || btn.tagName === "A") return;
            e.preventDefault();
            e.stopPropagation();
            actions[btn.dataset.act](btn);
            if (["zin", "zout", "fit", "reset"].indexOf(btn.dataset.act) >= 0) {
                setTimeout(function(){ saveCam(stage); }, 600);
            }
        }, true);

        // ── Keyboard navigation ──────────────────────────────────────────────
        // Bound on the iframe document, with focus grabbed when the pointer
        // enters the viewer, so the arrows work without hunting for focus.
        var PAN_STEP = 30, ROT_STEP = 15;
        wrap.addEventListener("mouseenter", function(){
            try { window.focus(); wrap.focus({preventScroll: true}); } catch(e) {}
        });
        document.addEventListener("keydown", function(e){
            var tc = stage.trackballControls, handled = true, k = e.key;
            if      (k === "ArrowLeft")  { e.shiftKey ? tc.rotate(-ROT_STEP, 0) : tc.pan(-PAN_STEP, 0); }
            else if (k === "ArrowRight") { e.shiftKey ? tc.rotate( ROT_STEP, 0) : tc.pan( PAN_STEP, 0); }
            else if (k === "ArrowUp")    { e.shiftKey ? tc.rotate(0, -ROT_STEP) : tc.pan(0, -PAN_STEP); }
            else if (k === "ArrowDown")  { e.shiftKey ? tc.rotate(0,  ROT_STEP) : tc.pan(0,  PAN_STEP); }
            else if (k === "+" || k === "=") { stage.viewerControls.zoom(0.15); }
            else if (k === "-" || k === "_") { stage.viewerControls.zoom(-0.15); }
            else if (k === "r" || k === "R") { setMode("rotate"); }
            else if (k === "m" || k === "M") { setMode("pan"); }
            else if (k === "f" || k === "F") { actions.fit(); }
            else if (k === "s" || k === "S") { actions.spin(); }
            else if (k === "p" || k === "P") { actions.snap(); }
            else if (k === "l" || k === "L") { actions.pen(); }
            else if (k === "y" || k === "Y") { actions.style(); }
            else if (k === "o" || k === "O") { actions.solo(); }
            else if (k >= "1" && k <= "9" && CFG.structures[+k - 1]) {
                // Shift+n hides or shows; plain n makes that structure active.
                var pick = CFG.structures[+k - 1].sid;
                if (e.shiftKey) { toggleStructure(pick); }
                else if (pick !== CFG.activeSid) { emit({kind: "set_active", sid: pick}); }
            }
            else { handled = false; }
            if (handled) { e.preventDefault(); saveCam(stage); }
        });

        // ── Load every structure into one shared coordinate space ────────────
        function load(s) {
            var src = s.data !== null
                ? new Blob([s.data], {type: "text/plain"})
                : s.url;
            if (!src) return Promise.resolve(null);
            return stage.loadFile(src, {ext: "pdb", name: s.label}).then(function(comp){
                comps[s.sid] = comp;
                // A superposition is applied as the component's transform, so
                // the file on disk keeps its deposited coordinates and the fit
                // can be undone by simply not setting one.
                if (s.matrix) {
                    comp.setTransform(new NGL.Matrix4().fromArray(s.matrix));
                }
                s.reps.forEach(function(r){
                    comp.addRepresentation(r.type,
                        {sele: r.sele, color: r.color, opacity: r.opacity});
                });
                comp.setVisibility(s.visible);
                return comp;
            }).catch(function(e){
                console.error("NGL load error for " + s.label + ":", e);
                return null;
            });
        }

        // ── Interactions and measurements, as dashed lines ───────────────────
        // One Shape for the whole scene. dashedCylinder chops each cylinder
        // into segments, which is what makes a contact read as a contact
        // rather than as a covalent bond.
        function drawLines() {
            if (!CFG.lines || !CFG.lines.length) return;
            var shape = new NGL.Shape("interactions", {
                dashedCylinder: true,
                radialSegments: 8,
                openEnded: true,
                labelParams: {attachment: "middle-center", fontSize: 32,
                              backgroundColor: "black", backgroundOpacity: 0.55,
                              borderColor: "black", borderWidth: 0.25}
            });
            var withLabels = CFG.lines.length <= 40;
            CFG.lines.forEach(function(l){
                var radius = (l.type === "measurement") ? 0.09 : 0.06;
                shape.addCylinder(l.a, l.b, l.color, radius);
                if (withLabels && l.label) {
                    shape.addText(
                        [(l.a[0] + l.b[0]) / 2,
                         (l.a[1] + l.b[1]) / 2,
                         (l.a[2] + l.b[2]) / 2],
                        l.color, 1.3, l.label);
                }
            });
            var comp = stage.addComponentFromObject(shape);
            comp.addRepresentation("buffer");
        }

        // ── Pinned text labels ───────────────────────────────────────────────
        // A separate Shape from the measurement lines: these want a larger
        // font and no dashed-cylinder settings, and labelParams is per-shape.
        function drawLabels() {
            if (!CFG.labels || !CFG.labels.length) return;
            var shape = new NGL.Shape("annotations", {
                labelParams: {attachment: "middle-center", fontSize: 52,
                              backgroundColor: "black", backgroundOpacity: 0.6,
                              borderColor: "black", borderWidth: 0.3,
                              fixedSize: false}
            });
            CFG.labels.forEach(function(l){
                shape.addText(l.xyz, l.color, l.size, l.text);
            });
            stage.addComponentFromObject(shape).addRepresentation("buffer");
        }

        Promise.all(CFG.structures.map(load)).then(function(){
            drawLines();
            drawLabels();
            if (CFG.camTarget) {
                var target = comps[CFG.activeSid] ||
                             (CFG.structures[0] && comps[CFG.structures[0].sid]);
                if (target) { target.autoView(CFG.camTarget, 500); }
                else { stage.autoView(); }
            } else if (!restoreCam(stage)) {
                stage.autoView();
            }
            // Persist the camera on interaction so Streamlit reruns come back
            // to the same viewpoint.
            var el = stage.viewer.renderer.domElement;
            el.addEventListener("mouseup",  function(){ saveCam(stage); });
            el.addEventListener("wheel",    function(){ saveCam(stage); }, {passive: true});
            el.addEventListener("touchend", function(){ saveCam(stage); });
            setTimeout(function(){
                document.getElementById("hint").classList.add("fade");
            }, 12000);
        });

        window.addEventListener("resize", function(){ stage.handleResize(); });
    })();
    </script>
    """

    return (tpl
            .replace("__BG__",     bg)
            .replace("__BG_LABEL__", bg_label)
            .replace("__LEGEND__", legend_rows)
            .replace("__IXNKEY__", ixn_key)
            .replace("__NGL_JS__", ngl_src())
            .replace("__CFG__",    cfg_json))



def apply_viewer_event(event: dict) -> bool:
    """
    Apply one edit made inside the NGL viewer (S16: shared by every front end).

    The viewer's pens post these: add/edit/delete a label, pick the active
    structure, show only it, hide one structure, restyle a selection, flip
    the background. Opening a toolbar panel ("toolbar_open") is the front
    end's business and is not handled here. app.py also de-duplicates
    Streamlit's replayed component values before calling this.

    Returns:
        True when the scene changed and the viewer should be redrawn.
    """
    if not isinstance(event, dict):
        return False
    kind = event.get("kind", "")
    entry = find_structure(event.get("sid", "")) or active_structure()

    if kind == "add_label":
        state.label_msg = tool_add_label(
            event.get("text", ""), event.get("target", ""),
            entry["pdb_id"] if entry else "",
            event.get("color", "yellow"), float(event.get("offset", 0) or 0))
        return True

    if kind == "edit_label":
        for a in state.annotations:
            if a["id"] == event.get("id"):
                text = (event.get("text") or "").strip()
                if text:
                    a["text"] = text
                if event.get("color"):
                    a["color"] = LABEL_COLORS.get(event["color"], a["color"])
                return True
        return False

    if kind == "delete_label":
        before = len(state.annotations)
        state.annotations = [
            a for a in state.annotations if a["id"] != event.get("id")]
        return len(state.annotations) != before

    if kind == "set_active":
        target = find_structure(event.get("sid", ""))
        if target and target["sid"] != state.active_sid:
            state.active_sid = target["sid"]
            _sync_active()
            return True
        return False

    if kind == "active_only":
        want = bool(event.get("value"))
        if want != state.active_only:
            state.active_only = want
            return True
        return False

    if kind == "toggle_structure":
        target = find_structure(event.get("sid", ""))
        if target:
            target["visible"] = not target.get("visible", True)
            return True
        return False

    if kind == "set_style":
        if not entry:
            return False
        sele = resolve_selection(event.get("selection", "all") or "all")
        rep_type = event.get("rep_type", "cartoon")
        if rep_type not in NGL_REP_TYPES:
            rep_type = "cartoon"
        scope = entry["sid"] if event.get("scope", "active") == "active" else "*"
        # Replace any layer of the same type on the same selection and scope,
        # so repeatedly nudging a slider does not stack up duplicate layers.
        # A layer that applies to everything is spelled None, "" or "*"
        # depending on where it came from; rep_applies_to treats all three the
        # same, so matching here has to as well.
        def _same_scope(rep):
            a = rep.get("sid") or "*"
            return (a if a != "" else "*") == scope
        state.representations = [
            r for r in state.representations
            if not (r["type"] == rep_type and r["selection"] == sele and _same_scope(r))
        ]
        state.representations.append({
            "id": uuid.uuid4().hex[:8],
            "type": rep_type,
            "selection": sele,
            "color": event.get("color", "residueindex"),
            "transparency": max(0.0, min(1.0, float(event.get("transparency", 0) or 0))),
            "visible": True,
            "sid": scope,
        })
        return True

    if kind == "toggle_bg":
        state.background = (
            "white" if state.background == "black" else "black")
        return True

    return False


__all__ = [n for n in list(globals()) if not n.startswith("__")]
