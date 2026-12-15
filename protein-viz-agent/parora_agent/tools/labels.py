# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Text labels, PyMOL rendering, NGL->MDAnalysis selection approximation.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.analysis import *  # noqa: F401,F403


# ── Annotations: text labels pinned to a region ──────────────────────────────
# A figure of a membrane protein is much easier to read with "TM" written
# across the bundle and "extracellular" above it than with a colour key alone.
# NGL can already draw text — it is how a measured distance gets its number —
# so an annotation is just a string, a structure, and a rule for working out
# where in space to put it.
#
# The anchor is recomputed from the target every time the viewer is rebuilt
# rather than frozen at creation, so a label follows its region through a
# superposition instead of being left behind at the old coordinates.

LABEL_COLORS = {
    "yellow": "#FFD24A", "white": "#FFFFFF", "cyan": "#5BE5E5",
    "orange": "#FF9F43", "green": "#59C36A", "magenta": "#F06BA8",
    "red": "#E4595B", "blue": "#4C9BE8", "black": "#101010",
}
DEFAULT_LABEL_COLOR = "#FFD24A"

# Targets that mean "a slab of the structure relative to the bilayer". They
# only resolve for a structure carrying membrane planes — an oriented or built
# system — because without them there is no sense in which a residue is inside.
MEMBRANE_TARGETS = {
    "transmembrane": "tm", "tm": "tm", "membrane": "tm", "bilayer": "tm",
    "tm domain": "tm", "transmembrane domain": "tm", "tm region": "tm",
    "extracellular": "out", "outside": "out", "periplasmic": "out",
    "lumenal": "out", "luminal": "out", "exoplasmic": "out",
    "intracellular": "in", "inside": "in", "cytoplasmic": "in",
    "cytosolic": "in",
}


def _structure_planes(entry: dict):
    """The bilayer plane z values for a loaded structure, or None."""
    try:
        return mem.membrane_planes(entry["path"])
    except Exception:
        return None


def _resolve_label_target(entry: dict, target: str):
    """
    Work out which atoms a label is about.

    Understands, in order: the membrane slabs above, a residue range
    ("100-250", "A/100-250"), a whole chain ("chain A"), and finally anything
    measure.parse_spec understands — "ARG12", "A/12", a ligand code. That last
    fallback is what keeps the vocabulary the same as the measurement tools',
    so a residue is named the same way here as anywhere else in the app.

    Returns:
        (indices, description, error).
    """
    atoms = _atoms_of(entry)
    n = len(atoms["resseq"])
    t = (target or "").strip()
    tl = t.lower()

    # ── Membrane slabs ──────────────────────────────────────────────────────
    slab = MEMBRANE_TARGETS.get(tl)
    if slab:
        planes = _structure_planes(entry)
        if not planes:
            return [], "", (
                f"{entry['pdb_id']} carries no bilayer planes, so '{t}' has no "
                "meaning for it. Orient it first (Membrane → orient), or label a "
                "residue range instead.")
        lo, hi = planes
        z = atoms["xyz"][:, 2]
        if slab == "tm":
            keep = [i for i in range(n) if lo <= z[i] <= hi
                    and atoms["resname"][i] != mem.DUMMY_RESNAME]
            desc = f"the transmembrane slab, z {lo:.1f} to {hi:.1f} Å"
        elif slab == "out":
            keep = [i for i in range(n) if z[i] > hi
                    and atoms["resname"][i] != mem.DUMMY_RESNAME]
            desc = f"everything above the bilayer, z > {hi:.1f} Å"
        else:
            keep = [i for i in range(n) if z[i] < lo
                    and atoms["resname"][i] != mem.DUMMY_RESNAME]
            desc = f"everything below the bilayer, z < {lo:.1f} Å"
        if not keep:
            return [], "", f"No atom of {entry['pdb_id']} lies in {desc}."
        return keep, desc, ""

    # ── Residue range, optionally chain-qualified ───────────────────────────
    m = re.fullmatch(r"(?:residues?\s+)?(?:([A-Za-z0-9])[/:])?(\d+)\s*[-–]\s*(\d+)",
                     t, re.IGNORECASE)
    if m:
        chain, first, last = m.group(1), int(m.group(2)), int(m.group(3))
        if first > last:
            first, last = last, first
        keep = [i for i in range(n)
                if first <= atoms["resseq"][i] <= last
                and (chain is None or atoms["chain"][i].upper() == chain.upper())]
        where = f" of chain {chain.upper()}" if chain else ""
        if not keep:
            return [], "", (f"{entry['pdb_id']} has no residue between {first} and "
                            f"{last}{where}. Its numbering may not start at 1 — "
                            "check the sequence browser.")
        return keep, f"residues {first}-{last}{where}", ""

    # ── Whole chain ─────────────────────────────────────────────────────────
    m = re.fullmatch(r"chain\s+([A-Za-z0-9])", t, re.IGNORECASE)
    if m:
        chain = m.group(1).upper()
        keep = [i for i in range(n) if atoms["chain"][i].upper() == chain]
        if not keep:
            real = sorted({c for c, rn in zip(atoms["chain"], atoms["resname"])
                           if rn != mem.DUMMY_RESNAME})
            return [], "", (f"{entry['pdb_id']} has no chain {chain}. It has: "
                            + ", ".join(real) + ".")
        return keep, f"chain {chain}", ""

    # ── Anything the measurement tools understand ───────────────────────────
    spec = mz.parse_spec(t, resnames_present=atoms["resnames_present"])
    groups, err = mz.resolve(spec, atoms)
    if err or not groups:
        return [], "", (
            f"Could not work out what '{t}' refers to in {entry['pdb_id']}"
            + (f": {err}" if err else ".")
            + " Try a residue range like '100-250', 'chain A', a residue like "
              "'ARG12', or 'transmembrane' for an oriented membrane protein.")
    keep = [i for _, idx in groups for i in idx]
    return keep, ", ".join(lbl for lbl, _ in groups[:4]), ""


def _label_anchor(atoms, indices, offset: float):
    """
    Where to draw the text: the centroid of the region, pushed outwards.

    A label at the bare centroid of a domain sits *inside* it and is hidden by
    the cartoon in front. Offsetting along the horizontal direction away from
    the structure's own centre moves it clear of the bundle, which for a
    membrane protein puts "TM" beside the helices where a figure wants it.

    The bilayer dummy atoms are left out of that centre. They form a wide,
    symmetric box around the protein, and including them drags the reference
    point towards the box centre rather than the molecule's, which sends the
    label off in a direction that has nothing to do with the structure.
    """
    import numpy as np
    pts = atoms["xyz"][indices]
    centre = pts.mean(axis=0)
    if not offset:
        return [round(float(v), 3) for v in centre]
    real = [i for i, rn in enumerate(atoms["resname"]) if rn != mem.DUMMY_RESNAME]
    whole = atoms["xyz"][real].mean(axis=0) if real else atoms["xyz"].mean(axis=0)
    out = np.array([centre[0] - whole[0], centre[1] - whole[1], 0.0])
    norm = float(np.linalg.norm(out))
    if norm < 1e-6:                       # centred on the axis — push along +x
        out, norm = np.array([1.0, 0.0, 0.0]), 1.0
    anchor = centre + out / norm * float(offset)
    return [round(float(v), 3) for v in anchor]


def tool_add_label(text: str, target: str, structure: str = "",
                   color: str = "yellow", offset: float = 0.0) -> ToolResult:
    """
    Pin a text label to a region of a structure so a figure can be read.

    Args:
        text     : What to write, e.g. "TM", "nucleotide-binding domain".
        target   : What to write it on — "transmembrane", "extracellular",
                   "intracellular", a residue range like "100-250" or
                   "A/100-250", "chain A", or a residue such as "ARG12".
        structure: Which loaded structure. Defaults to the active one.
        color    : A colour name from LABEL_COLORS, or a #RRGGBB value.
        offset   : Ångström to push the label outwards from the region's
                   centre, so it clears the structure in front of it.

    Returns:
        Confirmation, or an explanation of what did not resolve.
    """
    entry = find_structure(structure) if structure else active_structure()
    if not entry:
        return _fail("No structure is loaded" + (f" called '{structure}'." if structure
                     else ", so there is nothing to label."))
    if not (text or "").strip():
        return _fail("A label needs some text — say what it should read.")

    indices, desc, err = _resolve_label_target(entry, target)
    if err:
        return _fail(err)

    hexcolor = LABEL_COLORS.get((color or "").strip().lower(), "")
    if not hexcolor:
        c = (color or "").strip()
        hexcolor = c if re.fullmatch(r"#[0-9A-Fa-f]{6}", c) else DEFAULT_LABEL_COLOR

    state.annotations.append({
        "id":     uuid.uuid4().hex[:8],
        "sid":    entry["sid"],
        "text":   text.strip(),
        "target": (target or "").strip(),
        "desc":   desc,
        "color":  hexcolor,
        "size":   4.0,
        "offset": float(offset or 0.0),
    })
    return _ok(f"Labelled {desc} of {entry['pdb_id']} as '{text.strip()}' "
               f"({len(indices)} atoms).",
               {"pdb_id": entry["pdb_id"], "text": text.strip(), "region": desc,
                "atoms": len(indices)})


def tool_clear_labels(text: str = "") -> ToolResult:
    """
    Remove pinned labels.

    Args:
        text: Remove only labels reading this. Empty removes every label.
    """
    before = len(state.annotations)
    if (text or "").strip():
        want = text.strip().lower()
        state.annotations = [
            a for a in state.annotations if a["text"].lower() != want]
    else:
        state.annotations = []
    gone = before - len(state.annotations)
    left = len(state.annotations)
    if not gone:
        if text:
            return _fail(f"No label reading '{text}' is on the scene.", {"labels": left},
                         hints=["list_labels"])
        return _ok("There are no labels to remove.", {"removed": 0, "labels": 0})
    return _ok(f"Removed {gone} label(s).", {"removed": gone, "labels": left})


def tool_list_labels() -> ToolResult:
    """Every label currently pinned to the scene."""
    rows = state.annotations
    if not rows:
        return _ok("No labels are pinned to the scene.", {"labels": []})
    out = [f"{len(rows)} label(s):"]
    for a in rows:
        entry = find_structure(a["sid"])
        out.append(f"  '{a['text']}' on {entry['pdb_id'] if entry else '?'} — "
                   f"{a['desc'] or a['target']}")
    return _ok("\n".join(out), {"labels": [a["text"] for a in rows]})


# ── NGL → MDAnalysis expression approximation ────────────────────────────────

def tool_render_image(quality: str = "draft", width: int = 1200,
                      height: int = 900) -> ToolResult:
    """
    Ray trace the current scene with PyMOL and store the resulting PNG path.

    The active NGL representation stack is handed to PyMOL verbatim; the worker
    translates NGL selections and colour schemes into PyMOL equivalents. This
    is a rendering operation only — it does not alter the interactive viewer.

    Args:
        quality: "draft" (seconds) or "publication" (minutes, higher fidelity).
        width  : Output width in pixels.
        height : Output height in pixels.

    Returns:
        Status string describing the render, or an error message.
    """
    if not PYMOL_AVAILABLE or pymol_render is None:
        return _fail("PyMOL is not available. Set PYMOL_PYTHON to an interpreter "
                     "that can `import pymol2`.", {"unavailable": "pymol"})
    if not state.pdb_id:
        return _fail("No structure loaded — fetch a structure before rendering.")

    # Publication renders are far slower, so they get a correspondingly
    # larger subprocess budget than the interactive default.
    quality = (quality or "draft").lower()
    timeout = 900 if quality in ("publication", "high", "final") else 300

    # The worker renders one structure. When the active one carries a
    # superposition, hand it a copy with the transform baked in so the figure
    # matches the orientation on screen rather than the deposited coordinates.
    active = active_structure()
    pdb_path = state.pdb_path
    if active and active.get("matrix"):
        baked = STRUCTURES_DIR / f"{active['pdb_id']}_superposed.pdb"
        ok_write, _detail = sup.write_transformed(active["path"], active["matrix"], baked)
        if ok_write:
            pdb_path = str(baked)

    reps = [r for r in state.representations
            if rep_applies_to(r, active["sid"] if active else "")]
    reps = [dict(r, color=active["color"]) if r.get("color") == BY_STRUCTURE else r
            for r in reps]

    ok, msg, png = pymol_render.render_scene(
        pdb_path=pdb_path,
        pdb_id=state.pdb_id,
        representations=reps,
        background=state.background,
        camera_target=state.camera_target,
        width=int(width), height=int(height),
        quality=quality,
        out_dir="renders",
        timeout=timeout,
    )
    state.render_path = png if ok else None
    state.render_msg = msg
    if not ok:
        return _fail("Render failed: " + msg)
    return _ok(msg, {"quality": quality, "width": int(width), "height": int(height)},
               files=[png])


def _ngl_to_mda_approx(ngl_sel: str) -> str:
    """
    Best-effort conversion of an NGL selection string to an MDAnalysis selection.

    Handles common keywords, chain syntax (:A), element syntax (_C), and
    serial-list syntax (@1,2,3). Unknown expressions are passed through.

    Args:
        ngl_sel: NGL selection string produced by _expression_to_ngl or the viewer.

    Returns:
        MDAnalysis-compatible selection string.
    """
    m = {
        "protein":  "protein",
        "ligand":   "not protein and not water",
        "organic":  "not protein and not water",
        "water":    "water",
        "hetero":   "not protein and not water",
        "helix":    "secondary_structure H",
        "sheet":    "secondary_structure E",
        "backbone": "backbone",
        "sidechain":"not backbone",
        "all":      "all",
        "none":     "name XXXX",   # empty selection sentinel
    }
    if ngl_sel in m:
        return m[ngl_sel]
    if ngl_sel.startswith(":"):          # chain identifier → MDAnalysis segid
        return f"segid {ngl_sel[1:]}"
    if ngl_sel.startswith("_"):          # element symbol → MDAnalysis element
        return f"element {ngl_sel[1:]}"
    if ngl_sel.startswith("@"):          # serial list → MDAnalysis index (0-based)
        serials = ngl_sel[1:].split(",")
        return "index " + " ".join(str(int(s) - 1) for s in serials[:100])
    m = re.fullmatch(r"(\d+)(?:-(\d+))?(?::([A-Za-z0-9]))?", ngl_sel)
    if m:                                # residue number/range, optional chain
        res = f"resid {m.group(1)}" + (f":{m.group(2)}" if m.group(2) else "")
        return res + (f" and (segid {m.group(3)} or chainID {m.group(3)})" if m.group(3) else "")
    if ngl_sel.startswith("[") and ngl_sel.endswith("]") and "]" not in ngl_sel[1:-1]:
        return f"resname {ngl_sel[1:-1]}"
    if re.fullmatch(r"[A-Z0-9]{2,4}", ngl_sel) and not ngl_sel.isdigit():
        return f"resname {ngl_sel}"      # bare NGL residue name ("HEM")
    # Compound: "HEM and :A", "[ATP] or (10-20:B)" — convert each term and keep
    # the logic. Passed through whole, select_within('HEM and chain A') failed
    # with "Unknown selection token: 'HEM'" (S6 eval).
    tokens = re.findall(r"\(|\)|[^\s()]+", ngl_sel)
    if len(tokens) > 1:
        out = []
        for t in tokens:
            if t in ("(", ")") or t.lower() in ("and", "or", "not"):
                out.append(t.lower())
            else:
                conv = _ngl_to_mda_approx(t)
                out.append(f"({conv})" if " " in conv else conv)
        return " ".join(out)
    return ngl_sel                       # pass-through for unknown expressions


__all__ = [n for n in list(globals()) if not n.startswith("__")]
