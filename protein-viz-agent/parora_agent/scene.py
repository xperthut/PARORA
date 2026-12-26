# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Structure registry, working context (focus), representation vocabulary, MDAnalysis helpers.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.config import *  # noqa: F401,F403


# ═══════════════════════════════════════════════════════════════════════════════
# Structure registry
# ═══════════════════════════════════════════════════════════════════════════════
# Several structures can be open at once so they can be superimposed and compared.
# state.structures is the ordered list of them; each entry is
#
#   sid        stable short id — the handle used by representations, widget
#              keys and the viewer, so renaming or reloading never mixes layers
#   pdb_id     display label (accession, or the file stem for a local file)
#   path       local .pdb path; every structure is on disk, including uploads
#   source     "rcsb" (a PDB entry: the viewer can stream it from RCSB if
#              the file at path is gone) or "local"/"alphafold" (only copy)
#   visible    per-structure show/hide, independent of representation layers
#   color      hex colour identifying this structure in the "By structure" scheme
#   matrix     16 floats, column-major, from a superposition — or None
#   fit        the superposition result line, shown next to the structure
#
# state.pdb_id / pdb_path / universe mirror the *active* structure.
# Every analysis tool reads those, so the whole MDAnalysis side of the app keeps
# working on one structure at a time and only the viewer is multi-structure.

# Distinct hues for telling superposed structures apart at a glance. Ordered so
# the first two — the common case of one structure fitted onto another — are the
# most clearly separated.
STRUCTURE_COLORS = [
    "#4C9BE8", "#F2A93B", "#59C36A", "#E4595B",
    "#B07AD9", "#3FBFB4", "#F06BA8", "#C2B280",
]

# Sentinel colour meaning "whatever colour this structure was assigned".
# Resolved per structure when the viewer HTML is built.
BY_STRUCTURE = "__structure__"


def structures() -> list:
    """The loaded structures, in the order they were added."""
    return state.structures


def find_structure(key: str):
    """
    Look a structure up by sid, PDB id or label, case-insensitively.

    The agent refers to structures the way the user does, while the
    UI and representations refer to them by sid, so both have to resolve.
    """
    if not key:
        return None
    k = str(key).strip().lower()
    for s in structures():
        if k in (s["sid"].lower(), s["pdb_id"].lower()):
            return s
    return None


def active_structure():
    """The structure that analysis tools and the sequence browser operate on."""
    return find_structure(state.active_sid) or (
        structures()[0] if structures() else None)


@rt.cache_data(show_spinner=False)
def _cached_chain_molecules(path: str, mtime: float):
    """srep.chain_molecules, cached on the file's contents."""
    return srep.chain_molecules(path)


def chain_molecules(entry) -> list:
    """Which molecule each chain of a loaded structure is, or [] if unreadable."""
    if not entry or not Path(entry["path"]).exists():
        return []
    p = Path(entry["path"])
    return _cached_chain_molecules(str(p), p.stat().st_mtime)


_WHOLE_SELECTIONS = {"", "*", "all", "protein", "polymer", "backbone", "sidechain",
                     "chains", "not water", "not hetero"}


def chains_drawn(entry) -> set:
    """
    Chains of a structure that some visible layer draws, as far as can be told.

    A layer on 'protein' draws every chain; ':A' or 'chain A' draws one.
    Anything else (a ligand, a residue range) is not counted as drawing a
    chain. Without this the model read "cartoon on 'protein'" and told the
    user the non-HER2 chains of 7MN5 were hidden, when they were on screen.
    """
    if not entry or not entry.get("visible", True):
        return set()
    every = {c["chain"] for c in chain_molecules(entry)}
    drawn = set()
    for rep in state.representations:
        if not rep.get("visible", True) or not rep_applies_to(rep, entry["sid"]):
            continue
        sel = str(rep.get("selection", "")).strip()
        if sel.lower() in _WHOLE_SELECTIONS:
            return every
        drawn |= {c for c in re.findall(r"(?::|\bchain\s+)([A-Za-z0-9])\b", sel)} & every
    return drawn


def chain_map_line(entry, accession: str = "", show_drawn: bool = False) -> str:
    """
    '7MN5 chains: A = erbb-3 (P21860, res 28-630); B = erbb-2 ... ← focus protein'.

    Every chain in the file, not only the one belonging to the protein that was
    searched for: the agent used to answer "which chain is loaded" with "chain
    A" for 7MN5 — which is HER3, not the HER2 the user asked for.
    """
    rows = chain_molecules(entry)
    if not rows:
        return ""
    base = accession.split("-")[0] if accession else ""
    drawn = chains_drawn(entry) if show_drawn else set()
    parts = []
    for r in rows:
        mol = r["molecule"] or "unnamed molecule"
        acc = ", ".join(r["uniprot"])
        bit = (f"{r['chain']} = {mol}" + (f" ({acc})" if acc else "")
               + f", residues {r['first']}-{r['last']} observed")
        if show_drawn:
            bit += ", drawn in the viewer" if r["chain"] in drawn else ", not drawn"
        if base and any(a.split("-")[0] == base for a in r["uniprot"]):
            bit += " ← the working-context protein"
        parts.append(bit)
    return f"{entry['pdb_id']} chains: " + "; ".join(parts)


def _sync_active() -> None:
    """
    Mirror the active structure into the legacy single-structure session keys.

    pdb_id / pdb_path / universe predate multi-structure support and are read
    all over the analysis tools. Keeping them in step here means those tools
    did not have to change.
    """
    s = active_structure()
    state.active_sid = s["sid"] if s else None
    state.pdb_id = s["pdb_id"] if s else None
    state.pdb_path = s["path"] if s else None
    state.universe = None      # force an MDAnalysis reload


def register_structure(pdb_id: str, path: str, source: str = "rcsb",
                       make_active: bool = True) -> dict:
    """
    Add a structure to the registry, or return the existing entry for it.

    Args:
        pdb_id     : Accession or label to show in the UI.
        path       : Local .pdb path.
        source     : "rcsb" for a PDB entry, which the viewer may stream from
                     RCSB by accession if the file at `path` is gone;
                     "local" (or "alphafold") when `path` is the only copy.
        make_active: Point the analysis tools at this structure.

    Returns:
        The registry entry.
    """
    existing = find_structure(pdb_id)
    if existing:
        if make_active:
            state.active_sid = existing["sid"]
            _sync_active()
        return existing

    used = {s["color"] for s in structures()}
    color = next((c for c in STRUCTURE_COLORS if c not in used),
                 STRUCTURE_COLORS[len(structures()) % len(STRUCTURE_COLORS)])
    entry = {
        "sid": "s" + uuid.uuid4().hex[:6],
        "pdb_id": pdb_id.upper(),
        "path": str(path),
        "source": source,
        "visible": True,
        "color": color,
        "matrix": None,
        "fit": None,
    }
    state.structures.append(entry)
    note_focus_structure(entry["pdb_id"])
    if make_active:
        state.active_sid = entry["sid"]
    _sync_active()
    return entry


def drop_structure(key: str) -> bool:
    """Remove a structure and every representation layer scoped to it."""
    s = find_structure(key)
    if not s:
        return False
    sid = s["sid"]
    state.structures = [x for x in structures() if x["sid"] != sid]
    state.representations = [
        r for r in state.representations if r.get("sid") != sid
    ]
    if state.active_sid == sid:
        state.active_sid = None
    _sync_active()
    return True


def reset_structures() -> None:
    """Clear the registry — used when a fetch replaces the whole scene."""
    state.structures = []
    state.active_sid = None


# ═══════════════════════════════════════════════════════════════════════════════
# Working context
# ═══════════════════════════════════════════════════════════════════════════════
# What the conversation is *about*, as distinct from what happens to be loaded.
#
# run_agent() rebuilds its message list from scratch every turn, and carries
# only a few trimmed chat turns (_history_block). Without a focus, an unqualified follow-up — "find
# residues 1-500", "what ligands are there" — carries no trace of the protein
# looked up three messages ago, and the model is free to start the search over
# and land on a different entry. The focus pins that subject: it is set the
# moment a UniProt entry is resolved, carried into the system prompt, shown
# above the chat input, and replaced only when the user names another protein
# or clears it.
#
#   accession / gene / protein_name / organism / length  the UniProt entry
#   query    what the user typed to get here
#   entries  pdb_id → the span of the canonical sequence that entry covers, for
#            every structure of this protein now in the scene. Residue numbers
#            in a deposited file mean nothing without it.


def set_focus(prof: dict) -> None:
    """Make a resolved UniProt entry the subject of the conversation."""
    cur = state.focus
    keep = cur["entries"] if cur and cur["accession"] == prof["accession"] else {}
    state.focus = {
        "accession":    prof["accession"],
        "gene":         prof.get("gene") or "",
        "protein_name": prof.get("protein_name") or prof["accession"],
        "organism":     prof.get("organism") or "",
        "length":       prof.get("length") or 0,
        "query":        state.protein_query,
        "entries":      keep,
    }
    # Adopt anything already in the scene that turns out to be this protein —
    # looking a protein up after loading one of its structures is common.
    for s in structures():
        note_focus_structure(s["pdb_id"])


def clear_focus() -> None:
    """Forget the subject, so the next protein request starts a fresh lookup."""
    state.focus = None
    state.protein_query = ""
    state.protein_hits = []
    state.protein_profile = None
    state.protein_msg = None


def note_focus_structure(pdb_id: str) -> None:
    """
    Record a newly loaded entry against the focus, with the residues it covers.

    Called from register_structure, so every route into the scene lands here —
    the Proteins panel, load_protein, or a bare accession typed into chat.
    Entries that do not belong to the focus protein are ignored, so loading
    something unrelated never rewrites the working context.
    """
    focus = state.focus
    prof = state.protein_profile
    if not focus or not prof or prof["accession"] != focus["accession"]:
        return
    key = pdb_id.upper()
    row = next((r for r in prof["structures"] if r["pdb_id"].upper() == key), None)
    if not row:
        return
    # UniProt's start/end is the span the deposited construct maps to, which
    # can be far wider than what was resolved: 7MN5's HER2 construct maps to
    # 1-1029, but the file only has residues 24-629. Record what is actually
    # in the file for the focus protein's own chains.
    observed = [c for c in chain_molecules(find_structure(key))
                if any(a.split("-")[0] == focus["accession"] for a in c["uniprot"])]
    focus["entries"][key] = {
        "start":    row.get("start"),
        "end":      row.get("end"),
        "coverage": row.get("coverage_pct"),
        "method":   row.get("method") or "",
        "chains":   [c["chain"] for c in observed] or list(row.get("chains") or []),
        "observed": [(c["chain"], c["first"], c["last"]) for c in observed],
    }


def forget_focus_structures() -> None:
    """Drop the loaded-entry list but keep the protein — the scene was replaced."""
    if state.focus:
        state.focus["entries"] = {}


def focus_line() -> str:
    """The working context as one line for the system prompt, or '' if there is none."""
    f = state.focus
    if not f:
        return ""
    who = f["protein_name"] + (f" ({f['gene']})" if f["gene"] else "")
    out = [f"Working context — the protein this conversation is about: {who}, "
           f"UniProt {f['accession']}"
           + (f", {f['organism']}" if f["organism"] else "")
           + (f", canonical sequence {f['length']} aa" if f["length"] else "") + "."]
    loaded = [k for k in f["entries"] if find_structure(k)]
    if loaded:
        parts = []
        for k in loaded:
            e = f["entries"][k]
            span = (f"construct maps to UniProt residues {e['start']}-{e['end']}"
                    if e["start"] and e["end"] else "span unknown")
            obs = e.get("observed") or []
            if obs:
                span += "; " + ", ".join(
                    f"chain {c} has residues {a}-{b} in the file" for c, a, b in obs)
            parts.append(f"{k} ({e['method'] or 'method unknown'}, {span})")
        out.append("Structures of it already in the scene: " + "; ".join(parts) + ".")
    else:
        out.append("No structure of it is loaded yet.")
    return " ".join(out)


# ═══════════════════════════════════════════════════════════════════════════════
# Representation vocabulary
# ═══════════════════════════════════════════════════════════════════════════════
# Every name below was verified against the NGL v2 bundle actually loaded by
# build_ngl_html(). NGL silently ignores an unknown type or colour scheme and
# falls back to a default, so an invalid name fails invisibly — hence the
# curated lists rather than free text.

NGL_REP_TYPES = [
    "cartoon", "surface", "ball+stick", "licorice", "spacefill", "line",
    "backbone", "ribbon", "rope", "tube", "trace", "hyperball", "rocket",
    "base", "point", "helixorient", "axes", "unitcell",
]

# Display label → NGL colour scheme. NGL has no "spectrum" scheme (the name
# appears nowhere in the bundle); the rainbow-by-residue equivalent that
# PyMOL calls spectrum is "residueindex".
NGL_COLOR_SCHEMES = {
    "Rainbow (by residue)": "residueindex",
    "By structure":         BY_STRUCTURE,
    "By element":           "element",
    "By chain (name)":      "chainname",
    "By chain (index)":     "chainindex",
    "By secondary structure": "sstruc",
    "By B-factor":          "bfactor",
    "By residue name":      "resname",
    "By hydrophobicity":    "hydrophobicity",
    "By molecule type":     "moleculetype",
    "By occupancy":         "occupancy",
    "By atom index":        "atomindex",
    "Random":               "random",
    "Red": "red", "Blue": "blue", "Green": "green", "Yellow": "yellow",
    "Orange": "orange", "Magenta": "magenta", "Cyan": "cyan",
    "White": "white", "Grey": "grey", "Salmon": "salmon", "Sky blue": "skyblue",
}

# Display label → NGL selection expression, for the selection dropdown.
SELECTION_PRESETS = {
    "Whole structure":        "all",
    "Protein":                "protein",
    "Ligand / small molecule": "ligand",
    "Nucleic acid":           "nucleic",
    "Water":                  "water",
    "Hetero (non-polymer)":   "hetero",
    "Backbone":               "backbone",
    "Side chains":            "sidechain",
    "Helices":                "helix",
    "Sheets":                 "sheet",
    "Loops / turns":          "turn",
    "Polymer (all chains)":   "polymer",
}

# One-click scenes. Each entry fully replaces the representation stack.
REP_PRESETS = {
    "Cartoon": [
        {"type": "cartoon", "selection": "protein", "color": "residueindex", "transparency": 0.0},
    ],
    "Cartoon + ligand": [
        {"type": "cartoon", "selection": "protein", "color": "residueindex", "transparency": 0.0},
        {"type": "ball+stick", "selection": "ligand", "color": "element", "transparency": 0.0},
    ],
    "Surface": [
        {"type": "surface", "selection": "protein", "color": "hydrophobicity", "transparency": 0.0},
    ],
    "Surface + cartoon": [
        {"type": "cartoon", "selection": "protein", "color": "residueindex", "transparency": 0.0},
        {"type": "surface", "selection": "protein", "color": "grey", "transparency": 0.6},
        {"type": "ball+stick", "selection": "ligand", "color": "element", "transparency": 0.0},
    ],
    "Ball & stick": [
        {"type": "ball+stick", "selection": "all", "color": "element", "transparency": 0.0},
    ],
    "Secondary structure": [
        {"type": "cartoon", "selection": "protein", "color": "sstruc", "transparency": 0.0},
    ],
    "B-factor": [
        {"type": "cartoon", "selection": "protein", "color": "bfactor", "transparency": 0.0},
        {"type": "licorice", "selection": "ligand", "color": "element", "transparency": 0.0},
    ],
    "Chains": [
        {"type": "cartoon", "selection": "polymer", "color": "chainname", "transparency": 0.0},
    ],
}


def _ensure_rep_ids() -> None:
    """
    Give every representation a stable id.

    Streamlit widget keys must not be positional: deleting layer 1 would
    otherwise shift layer 2 into its keys and carry over its stale widget
    values. Ids are assigned lazily so representations created by the agent
    tools (which do not set one) still work.
    """
    for rep in state.representations:
        if "id" not in rep:
            rep["id"] = uuid.uuid4().hex[:8]


def add_representation(rep_type: str, selection: str, color: str,
                       transparency: float = 0.0, sid: str | None = None) -> None:
    """
    Append a representation layer, replacing any existing layer with the same
    type + selection + structure scope.

    Args:
        rep_type    : NGL representation type.
        selection   : NGL selection string.
        color       : NGL colour scheme, colour name, or BY_STRUCTURE.
        transparency: 0.0 (opaque) to 1.0 (invisible).
        sid         : Structure this layer belongs to, or None for every loaded
                      structure. None is the right default: a layer added
                      before a second structure is loaded should keep applying
                      to both, which is what makes a superposed pair render
                      with matching styling and no extra clicks.
    """
    state.representations = [
        r for r in state.representations
        if not (r["type"] == rep_type and r["selection"] == selection
                and r.get("sid") == sid)
    ]
    state.representations.append({
        "id": uuid.uuid4().hex[:8],
        "type": rep_type, "selection": selection,
        "color": color, "transparency": float(transparency),
        "visible": True, "sid": sid,
    })


def rep_applies_to(rep: dict, sid: str) -> bool:
    """True when a representation layer should be drawn on the given structure."""
    scope = rep.get("sid")
    return scope in (None, "", "*", sid)


def _scope_for(ngl_sel: str):
    """
    Structure scope for a layer built from a resolved selection.

    A selection that went through MDAnalysis can come back as an explicit atom
    serial list ("@12,13,14"). Those serials only mean anything in the
    structure they were computed from, so a layer built from one has to be
    pinned to the active structure — drawn on a second structure it would
    highlight whatever atoms happen to hold those numbers there. Vocabulary
    selections ("protein", ":A", "[ATP]") are portable and stay global, so
    "show cartoon" still styles everything in the scene.
    """
    return state.active_sid if "@" in (ngl_sel or "") else None


# ═══════════════════════════════════════════════════════════════════════════════
# MDAnalysis helpers
# ═══════════════════════════════════════════════════════════════════════════════

def get_universe():
    """
    Return the MDAnalysis Universe for the currently loaded structure.

    Lazily constructs the Universe on first call and caches it in session
    state. Returns None if MDAnalysis is unavailable or no file is loaded.
    """
    if not MDA_AVAILABLE or mda is None:
        return None
    path = state.pdb_path
    if not path or not Path(path).exists():
        return None
    if state.universe is None:
        try:
            state.universe = mda.Universe(path)  # type: ignore[union-attr]
        except Exception:
            return None
    return state.universe


def _no_universe(what: str) -> "ToolResult":
    """
    Why get_universe() came back empty: nothing loaded, or MDAnalysis failed.
    Saying "load a structure" with 4HHB on screen sent the model to reload it,
    and hid the failure the S8 recovery ladder routes to the plain parser.
    """
    if not structures():
        return _fail(f"Load a protein structure before {what}.")
    return _fail(f"MDAnalysis unavailable — cannot do this ({what}).",
                 {"unavailable": "mdanalysis"})


def mda_to_ngl_serial(ag) -> str:
    """Convert MDAnalysis AtomGroup → NGL @serial selection string."""
    serials = ag.atoms.ids if hasattr(ag.atoms, "ids") else ag.atoms.indices + 1
    if len(serials) == 0:
        return "none"
    return "@" + ",".join(map(str, serials))


def resolve_selection(sel_name_or_expr: str) -> str:
    """
    Resolve a selection identifier to its NGL selection string.

    If the argument matches a key in the named selections dict, returns the
    stored NGL expression. Otherwise passes the value through unchanged,
    assuming it is already a valid NGL expression.

    Args:
        sel_name_or_expr: Named selection key or raw NGL expression.

    Returns:
        NGL selection string ready for use in addRepresentation / setSelection.
    """
    sels = state.selections
    if sel_name_or_expr in sels:
        return sels[sel_name_or_expr]
    # Translate plain-English phrases. NGL has no "chain" keyword: a raw
    # "chain A" matched nothing, so "protein and not chain A" matched every
    # chain and coloring the rest grey painted chains A and B grey too.
    return _expression_to_ngl(sel_name_or_expr, get_universe())[0]


__all__ = [n for n in list(globals()) if not n.startswith("__")]
