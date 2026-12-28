# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Tool schemas sent to Ollama (TOOLS), TOOL_DISPATCH, argument coercion helpers.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.tools.labels import *  # noqa: F401,F403


# ═══════════════════════════════════════════════════════════════════════════════
# Tool registry for Ollama
# There are 38 tools in total, each with a name, description, and JSON schema for 
# parameters. Some of the tools have no agent such as QM, ONIOM and simulation panels, 
# but they are still included in the registry for completeness.
# tools description can be broaded to include more details about the tool's functionality, 
# usage, and any specific requirements or limitations.
# ═══════════════════════════════════════════════════════════════════════════════

# TOOLS is the formal schema sent to Ollama; TOOL_DISPATCH maps names to callables.
TOOLS = [
    {
        "type": "function", "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a clarifying question with 2-4 concrete choices INSTEAD of "
                "guessing, when the request can reasonably mean different things that "
                "need different tools or give different answers (e.g. 'other chains' = "
                "other chains in the loaded file, or other PDB structures of the "
                "protein?), or names something you cannot identify. Do not use it when "
                "the working context or scene already settles the meaning, or when a "
                "tool can simply look the answer up. Nothing else runs after it: the "
                "user answers first."
            ),
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string", "description": "One short question"},
                "options": {"type": "array", "items": {"type": "string"},
                            "description": "2-4 distinct, concrete readings of the request, each a short phrase"}
            }, "required": ["question", "options"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "recall",
            "description": (
                "Return, in full, results that tools produced for EARLIER requests in "
                "this session — pockets, distances, contacts, interactions, mutation "
                "scores, files written, etc. — with the call that produced each. Use it "
                "when the user refers back ('the pocket you found earlier', 'that "
                "distance', 'the file you saved', 'compare with before') and the "
                "'Remembered results' lines in the Scene block do not give enough "
                "detail. Changes nothing."
            ),
            "parameters": {"type": "object", "properties": {
                "topic": {"type": "string", "description": "What to look up: a fact id such as 'F3', a topic ('pocket', 'distance', 'salt bridge', 'file'), a tool name, a PDB id or a residue. Empty = everything remembered."},
                "limit": {"type": "integer", "description": "How many results to return, newest and best matches first (default 5)"}
            }, "required": ["topic"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "list_more_tools",
            "description": (
                "Only part of the toolbox is listed here. When none of the listed tools "
                "can do what the user asked, call this with a few words describing the "
                "task ('salt bridges', 'membrane', 'render image'): it lists the best "
                "matching tools and makes them callable on the next turn. Changes nothing."
            ),
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "The task in a few words"}
            }, "required": ["query"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "find_protein",
            "description": (
                "Identify a protein by name, gene symbol or UniProt accession and "
                "summarise every PDB structure of it — how many, by which technique, "
                "which parts of the sequence they cover, and the best file to start "
                "from. Use this for 'what structures are there for X', 'how many "
                "structures of X exist', 'what is X', 'is there a cryo-EM structure "
                "of X'. Loads nothing."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Protein name, gene symbol or UniProt accession"},
                "organism": {"type": "string", "description": "Species, e.g. human (default), mouse, or empty for any"}
            }, "required": ["name"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "protein_structures",
            "description": (
                "List the PDB structures of a protein as a table, best first, with "
                "optional filters on technique, resolution and bound ligands. Each row "
                "gives the residues covered, which chain(s) the protein is in that entry, "
                "and the other molecules it is bound to. Use this for 'list the X-ray "
                "structures of X', 'which structures of X have a ligand bound', 'show me "
                "high resolution structures of X', and for questions about the PROTEIN "
                "beyond the loaded file: 'what other structures / chains / entries / "
                "domains / regions exist for this protein', 'other structures of it'. "
                "Loads nothing."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Protein name or accession; empty reuses the last lookup"},
                "method": {"type": "string", "description": "X-ray, NMR or Cryo-EM"},
                "max_resolution": {"type": "number", "description": "Best-or-equal resolution in angstrom; 0 for any"},
                "ligands_only": {"type": "boolean"},
                "limit": {"type": "number"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "protein_function",
            "description": (
                "Report a protein's biological role from UniProt's curated FUNCTION "
                "and SUBUNIT annotation — 'what does X do', 'what is the function of X', "
                "'what does X interact with', 'what is its subunit structure'. This is "
                "biological role, not structure composition (use describe_structure for "
                "ligands/chains/residues) and not structure availability (use "
                "find_protein for what depositions exist). Report exactly what UniProt "
                "says; never invent a function from the protein's name alone. For an "
                "uncharacterized entry it adds family/domain/GO evidence, and — when a "
                "structure of it is loaded — the curated functions of its structural "
                "neighbours, under INFERRED ... (LOW CONFIDENCE) headings; report those "
                "as a guess."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Protein name or accession; empty reuses the last lookup"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "load_protein",
            "description": (
                "Load the best PDB structure of a protein named in words, when the user "
                "gives a protein NAME rather than a 4-character PDB id — 'load the human "
                "insulin receptor', 'show me EGFR', 'open p53'. Picks the file the way "
                "the Proteins panel would and adds it to the scene. Falls back to the "
                "AlphaFold predicted model when no experimental structure exists. For "
                "an actual PDB accession use fetch_structure instead. Like "
                "fetch_structure it draws the structure itself — no show/color/hide after "
                "a plain load."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string"},
                "organism": {"type": "string", "description": "Species; human by default"},
                "prefer": {"type": "string", "description": "balanced (default), coverage or resolution"},
                "method": {"type": "string", "description": "Restrict to X-ray, NMR or Cryo-EM"}
            }, "required": ["name"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "inspect_preparation",
            "description": (
                "Say what is wrong with a structure before it is simulated: how many "
                "NMR models it holds, alternate conformations, crystallisation "
                "additives, missing residues, ligands with no parameters. Use for "
                "'is this ready for simulation', 'how many states does this have', "
                "'what do I need to fix'. Changes nothing."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB id; empty for the active structure"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "prepare_structure",
            "description": (
                "Clean a structure up for simulation and load the cleaned copy: keep "
                "one NMR state and drop the rest, resolve alternate conformations, "
                "remove waters and crystallisation additives, rename disulfide "
                "cysteines, optionally add hydrogens. Use for 'keep only one state', "
                "'remove the other models', 'clean this up', 'prepare it for Amber', "
                "'get it ready for Rosetta', 'add hydrogens'."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB id; empty for the active structure"},
                "profile": {"type": "string", "enum": ["amber", "rosetta", "md_explicit", "clean"],
                            "description": "amber and rosetta strip waters and additives; clean keeps everything but the extra states"},
                "model": {"type": "number", "description": "which NMR state to keep; 0 for the representative one"},
                "add_hydrogens": {"type": "boolean", "description": "also run reduce to protonate it"},
                "keep_waters": {"type": "boolean"},
                "keep_ligands": {"type": "boolean"},
                "keep_ions": {"type": "boolean"},
                "keep_additives": {"type": "boolean",
                                   "description": ("keep crystallisation additives — "
                                                   "glycerol, PEG, sulfate, buffer")},
                "chains": {"type": "string",
                           "description": ("comma-separated chain ids to keep, e.g. "
                                           "'A' or 'A,B'; empty keeps every chain")},
                "altloc": {"type": "string",
                           "description": ("alternate conformations: 'occupancy' "
                                           "(default), 'first', 'keep', or a letter "
                                           "like 'A'")},
                "mse_to_met": {"type": "boolean",
                               "description": "selenomethionine becomes methionine"},
                "cys_to_cyx": {"type": "boolean",
                               "description": "rename disulfide cysteines CYX (Amber)"},
                "renumber": {"type": "boolean",
                             "description": "renumber residues from 1 per chain"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "orient_membrane",
            "description": (
                "Place a membrane protein in the lipid bilayer and show it there, "
                "with the two membrane planes drawn. Use for 'put this in a membrane', "
                "'orient this in the bilayer', 'where does the membrane sit', 'is this "
                "a transmembrane protein'. Takes seconds. Does NOT pack lipids — for "
                "that use build_membrane."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB id; empty for the active structure"},
                "source": {"type": "string", "enum": ["auto", "opm", "memembed"],
                           "description": "auto uses OPM's published orientation when the entry is in it"},
                "n_ter": {"type": "string", "enum": ["in", "out"],
                          "description": "which side of the membrane residue 1 starts on"},
                "barrel": {"type": "boolean", "description": "true for beta-barrel outer-membrane proteins"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "build_membrane",
            "description": (
                "Pack a full lipid bilayer, water and ions around a membrane protein "
                "with PACKMOL-Memgen. Use for 'build a membrane system', 'embed this in "
                "a POPC bilayer', 'put it in a plasma membrane', 'add cholesterol to the "
                "membrane'. The job runs in the background for minutes to hours — this "
                "returns as soon as it has started."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB id; empty for the active structure"},
                "composition": {"type": "string",
                                "enum": ["popc", "popc_chol", "plasma_sym", "plasma_asym",
                                         "raft", "ecoli", "er", "mito", "dppc", "dmpc"],
                                "description": "lipid composition preset"},
                "salt_concentration": {"type": "number", "description": "molar, e.g. 0.15; 0 for none"},
                "lipids": {"type": "string", "description": "explicit lipid string, e.g. POPC:CHL1 or POPE:POPG//POPC (lower//upper)"},
                "ratios": {"type": "string", "description": "matching ratios, e.g. 3:1"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "parameterize_ligand",
            "description": (
                "Make GAFF2 force-field parameters and AM1-BCC charges for a ligand "
                "with antechamber (mol2 + frcmod), needed before setup_amber can build "
                "a system that contains it. Use for 'parameterize the ligand', "
                "'make GAFF parameters for HEM', 'the ligand has charge -1'. Pass "
                "net_charge ONLY if the user stated it; otherwise leave it out."
            ),
            "parameters": {"type": "object", "properties": {
                "ligand": {"type": "string", "description": "3-letter component code, e.g. BEN; empty for the structure's only ligand"},
                "net_charge": {"type": "integer", "description": "net formal charge, only if the user said it"},
                "charge_method": {"type": "string", "enum": ["bcc", "gas"],
                                  "description": "bcc = AM1-BCC (default); gas = Gasteiger, quick test only"},
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "setup_amber",
            "description": (
                "Set up an Amber molecular dynamics run: build the solvated, "
                "neutralised topology with tleap and write the minimisation, heating, "
                "equilibration and production inputs plus run.sh. Use for 'set up an "
                "Amber MD run', 'build an Amber topology', 'run 50 ns of MD in Amber', "
                "'solvate it in a TIP3P box'. Writes files; answers about which force "
                "field or settings to use need no tool."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"},
                "force_field": {"type": "string", "enum": ["ff19SB", "ff14SB", "ff15ipq"]},
                "water_model": {"type": "string", "enum": ["opc", "tip3p", "tip4pew", "spce"],
                                "description": "empty for the force field's own water model"},
                "box_shape": {"type": "string", "enum": ["octahedron", "cubic"]},
                "buffer": {"type": "number", "description": "solute-to-box-edge clearance in Å, default 12"},
                "salt_concentration": {"type": "number", "description": "molar, default 0.15"},
                "ions": {"type": "string", "enum": ["Na+/Cl-", "K+/Cl-"]},
                "temperature": {"type": "number", "description": "kelvin, default 300"},
                "pressure": {"type": "number", "description": "bar, default 1"},
                "nanoseconds": {"type": "number", "description": "production length in ns, default 100"},
                "engine": {"type": "string", "enum": ["pmemd.cuda", "pmemd.MPI", "sander"]}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "run_simulation",
            "description": (
                "RUN (execute, not just set up) an energy minimisation or a short MD "
                "simulation here, as a background job with OpenMM: builds the Amber "
                "system if needed, minimises, heats, equilibrates and runs production. "
                "Use for 'minimize this', 'run a short MD', 'simulate it for 100 ps', "
                "'does the ligand stay in the pocket during MD', 'relax the structure'. "
                "Returns a job id at once; the results come later (analyze_trajectory). "
                "For input files to run elsewhere use setup_amber instead."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"},
                "protocol": {"type": "string", "enum": ["md", "minimize"],
                             "description": "'minimize' = energy minimisation only; 'md' = minimise + heat + equilibrate + production"},
                "picoseconds": {"type": "number", "description": "production length in ps, default 100, max 10000 (1 ns = 1000 ps)"},
                "temperature": {"type": "number", "description": "kelvin, default 300"},
                "pressure": {"type": "number", "description": "bar, default 1"},
                "force_field": {"type": "string", "enum": ["ff19SB", "ff14SB", "ff15ipq"]},
                "water_model": {"type": "string", "enum": ["opc", "tip3p", "tip4pew", "spce"]},
                "salt_concentration": {"type": "number", "description": "molar, default 0.15"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "job_status",
            "description": (
                "State of background simulation jobs: queued / running (stage, percent, "
                "time left) / done / failed. Use for 'is the simulation done', 'job "
                "status', 'how long is left', 'what jobs are running'."
            ),
            "parameters": {"type": "object", "properties": {
                "job_id": {"type": "string", "description": "e.g. job003; empty for all recent jobs"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "cancel_job",
            "description": "Stop a queued or running simulation job ('cancel the simulation', 'kill job002'). Its files are kept.",
            "parameters": {"type": "object", "properties": {
                "job_id": {"type": "string", "description": "e.g. job003; empty for the newest job"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "analyze_trajectory",
            "description": (
                "Analyse a FINISHED simulation job's trajectory: backbone RMSD, per-residue "
                "RMSF (flexibility during MD), and for each ligand whether it stayed in "
                "its pocket (ligand RMSD, pocket contacts kept) and its H-bond occupancy. "
                "Use for 'analyse the trajectory', 'did the ligand stay bound', 'RMSD of "
                "the MD', 'which residues moved most in the simulation', 'results of the job'."
            ),
            "parameters": {"type": "object", "properties": {
                "job_id": {"type": "string", "description": "e.g. job003; empty for the newest finished job"},
                "ligand": {"type": "string", "description": "3-letter ligand code; empty for every parameterised ligand"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "setup_gromacs",
            "description": (
                "Write GROMACS run-parameter files (em.mdp, nvt.mdp, npt.mdp, md.mdp) "
                "for an MD run of the structure. Use for 'set up a 100 ns GROMACS run', "
                "'give me GROMACS mdp files at 310 K'. Does not build a GROMACS "
                "topology; the README it writes says how."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"},
                "temperature": {"type": "number", "description": "kelvin, default 300"},
                "pressure": {"type": "number", "description": "bar, default 1"},
                "nanoseconds": {"type": "number", "description": "production length in ns, default 100"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "setup_rosetta_docking",
            "description": (
                "Write RosettaLigand docking job files (dock.xml, options, params "
                "command, README) for a ligand in the structure. Use for 'set up "
                "Rosetta docking', 'redock the ligand with Rosetta', 'generate 500 "
                "docking poses'. Rosetta is not installed, so the job is written, "
                "not run."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"},
                "ligand": {"type": "string", "description": "3-letter component code; empty for the only ligand"},
                "ligand_chain": {"type": "string", "description": "chain letter for the ligand, default X"},
                "nstruct": {"type": "integer", "description": "number of output poses, default 100"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "setup_qm",
            "description": (
                "Cut a quantum-mechanics cluster model around a ligand (plus residues "
                "within a radius, link hydrogens capping cut bonds) and write "
                "Gaussian, ORCA, Psi4 and xyz inputs. Use for 'set up a DFT "
                "calculation on the active site', 'QM region within 5 Å of the "
                "ligand', 'write a Gaussian input for the ligand'. Pass charge only "
                "if the user stated it."
            ),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "structure; empty for the prepared copy or the active one"},
                "center": {"type": "string", "description": "3-letter ligand code to centre on; empty for the only ligand"},
                "chain": {"type": "string", "description": "chain of the ligand copy, when the ligand occurs more than once; 'all' for every copy"},
                "radius": {"type": "number", "description": "include residues within this many Å, default 4; 0 = ligand alone"},
                "side_chains_only": {"type": "boolean", "description": "cut residues at CA-CB (default true)"},
                "charge": {"type": "integer", "description": "total charge, only if the user said it"},
                "multiplicity": {"type": "integer", "description": "spin multiplicity, default 1"},
                "method": {"type": "string", "enum": ["B3LYP", "B3LYP-D3", "M06-2X", "wB97XD", "PBE0", "HF", "MP2"]},
                "basis": {"type": "string", "enum": ["6-31G(d)", "6-311+G(d,p)", "def2-SVP", "def2-TZVP", "cc-pVDZ", "cc-pVTZ"]},
                "job": {"type": "string", "enum": ["sp", "opt", "opt freq", "freq"]},
                "solvent": {"type": "string", "enum": ["none", "water", "protein-like"]},
                "cores": {"type": "integer"},
                "memory_gb": {"type": "integer"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "setup_oniom",
            "description": (
                "Write a Gaussian ONIOM (QM/MM) input: the ligand and nearby residues "
                "as the QM layer, the rest of the Amber system as MM. Needs an Amber "
                "topology from setup_amber first. Use for 'set up QM/MM', 'ONIOM "
                "calculation on the binding site'."
            ),
            "parameters": {"type": "object", "properties": {
                "center": {"type": "string", "description": "3-letter ligand code for the QM layer; empty for the only ligand"},
                "radius": {"type": "number", "description": "QM layer: residues within this many Å, default 4"},
                "side_chains_only": {"type": "boolean"},
                "mm_radius": {"type": "number", "description": "MM layer radius in Å, default 15; 0 keeps everything"},
                "method": {"type": "string", "enum": ["B3LYP/6-31G(d):Amber", "wB97XD/6-31G(d):Amber",
                                                      "M06-2X/6-31G(d):Amber", "B3LYP/6-311+G(d,p):Amber",
                                                      "PM6:Amber"]},
                "embedding": {"type": "string", "enum": ["electronic", "mechanical"]},
                "job": {"type": "string", "enum": ["opt", "sp", "opt freq"]},
                "charge": {"type": "integer", "description": "QM-layer charge, only if the user said it"},
                "multiplicity": {"type": "integer"},
                "cores": {"type": "integer"}
            }, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "membrane_status",
            "description": (
                "Report how the running membrane build is getting on, or describe the "
                "finished system. Use for 'is the membrane done', 'how is the build "
                "going', 'what is in the membrane system'."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function", "function": {
            "name": "fetch_structure",
            "description": ("Download a PDB structure from RCSB by ID and save it locally. Always call this "
                            "to load a structure before any other operation. The first structure loaded "
                            "is drawn right away as a rainbow cartoon: a plain 'load X' needs no "
                            "show, color or hide call after it."),
            "parameters": {"type": "object", "properties": {
                "pdb_id": {"type": "string"}}, "required": ["pdb_id"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "load_local",
            "description": "Load a PDB structure from a local file path",
            "parameters": {"type": "object", "properties": {
                "filepath": {"type": "string"}}, "required": ["filepath"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "select",
            "description": (
                "Create a named selection. Supported expressions: "
                "protein, ligand, organic, solvent, hetero, backbone, sidechain, "
                "chain A, resn ATP, symbol C, ss H (helix), ss S (sheet), ss L (loop), "
                "non-standard residues, b > 50 (B-factor filter)"
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Short name for this selection, e.g. atp_res"},
                "expression": {"type": "string"}
            }, "required": ["name", "expression"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "select_within",
            "description": "Select all residues within a given radius (Å) of a named selection",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string"},
                "radius": {"type": "number"},
                "target_selection": {"type": "string", "description": "A previously created selection name or NGL expression"}
            }, "required": ["name", "radius", "target_selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "select_by_bfactor",
            "description": "Select atoms by B-factor value",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string"},
                "operator": {"type": "string", "enum": [">", "<"]},
                "threshold": {"type": "number"}
            }, "required": ["name", "operator", "threshold"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "show",
            "description": "Add a visual representation for a selection",
            "parameters": {"type": "object", "properties": {
                "rep_type": {"type": "string", "enum": NGL_REP_TYPES},
                "selection": {"type": "string", "description": "A selection name or NGL expression"},
                "color": {"type": "string", "default": "element",
                          "description": ("Colour scheme or plain colour name. Schemes: "
                                          + ", ".join(sorted(set(NGL_COLOR_SCHEMES.values()))))},
                "exclusive": {"type": "boolean", "default": False,
                              "description": ("True when the user said 'only', 'just' or "
                                              "'nothing else' — hides every other "
                                              "representation first, so the viewer shows "
                                              "this selection and nothing else.")}
            }, "required": ["rep_type", "selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "hide",
            "description": "Remove all representations for a given selection",
            "parameters": {"type": "object", "properties": {
                "selection": {"type": "string"}
            }, "required": ["selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "hide_all",
            "description": "Clear all visual representations from the viewer",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function", "function": {
            "name": "undo_last",
            "description": ("Undo the last request that changed the scene: restores the "
                            "structures, representations, colours, selections and labels "
                            "from before it, and discards files it wrote. Use for 'undo', "
                            "'revert that', 'go back', 'put it back the way it was'."),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function", "function": {
            "name": "show_all",
            "description": "Show all atoms with a given representation type",
            "parameters": {"type": "object", "properties": {
                "rep_type": {"type": "string", "enum": ["cartoon", "ball+stick", "surface", "ribbon", "spacefill"], "default": "cartoon"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "color",
            "description": "Apply a color to a selection. Color can be a name (red, green, blue, white) or scheme (element, spectrum, chainname, residueindex, bfactor). For 'chain A red, chain B blue, rest grey' make one call per part, in that order, the last with selection 'rest'.",
            "parameters": {"type": "object", "properties": {
                "color": {"type": "string"},
                "selection": {"type": "string",
                              "description": "e.g. 'chain A', 'chains C-K', 'chains C, D and E', 'ligand', or 'rest' = everything not coloured by an earlier call"}
            }, "required": ["color", "selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "set_transparency",
            "description": "Set transparency (0.0 = opaque, 1.0 = fully transparent) on all representations of a selection",
            "parameters": {"type": "object", "properties": {
                "value": {"type": "number"},
                "selection": {"type": "string"}
            }, "required": ["value", "selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_distance",
            "description": ("Measure the distance between two residues, atoms or "
                            "ligands. Reports the CA-CA separation, the closest "
                            "approach between any two atoms, and centre-to-centre"),
            "parameters": {"type": "object", "properties": {
                "a": {"type": "string",
                      "description": ("First residue, atom or ligand. Write it as "
                                      "'12', 'A/12', 'ARG12', '12.CA', a ligand code "
                                      "like 'BEN', or '1UBQ/A/12' to name a structure")},
                "b": {"type": "string", "description": "Second residue, same syntax"}
            }, "required": ["a", "b"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "add_structure",
            "description": ("Load ANOTHER PDB structure into the same 3D scene, keeping the "
                            "ones already loaded. Use this whenever the user wants to compare, "
                            "superimpose or align two structures"),
            "parameters": {"type": "object", "properties": {
                "pdb_id": {"type": "string", "description": "PDB accession to add, e.g. 1UBQ"}
            }, "required": ["pdb_id"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "remove_structure",
            "description": "Remove one structure from the scene",
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB ID of the structure to remove"}
            }, "required": ["target"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "find_interactions",
            "description": ("Find non-covalent interactions — salt bridges, hydrogen "
                            "bonds, disulfide bonds, pi-stacking, cation-pi and metal "
                            "coordination — and draw them in the viewer. Use for 'what "
                            "are the salt bridges', 'show the hydrogen bonds', 'what "
                            "interactions does the ligand make', 'any disulfides'"),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string",
                           "description": ("Restrict to interactions involving this "
                                           "residue, ligand or chain, e.g. 'BEN', "
                                           "'A/57', 'chain B'. Omit to scan everything")},
                "types": {"type": "string",
                          "description": ("Comma-separated: salt_bridge, hbond, "
                                          "disulfide, pi_stacking, cation_pi, metal, "
                                          "hydrophobic. Omit for all but hydrophobic")},
                "radius": {"type": "number",
                           "description": "Override the distance cutoff in Angstroms"},
                "include_water": {"type": "boolean", "description": "Include waters"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "highlight",
            "description": ("Highlight residues, a ligand, or a region in the viewer "
                            "and zoom to it. Use for 'highlight residue 57', 'show me "
                            "the binding site', 'highlight 100-120', 'highlight the "
                            "interacting residues'"),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string",
                           "description": ("What to highlight: '57', 'A/57', 'BEN', a "
                                           "list '57, 102, 195', a range '57-102', "
                                           "'interactions' for the last scan's residues, "
                                           "or 'pocket 3' for a pocket find_pockets found")},
                "style": {"type": "string", "enum": NGL_REP_TYPES,
                          "description": "ball+stick for residues, surface for a region"},
                "color": {"type": "string", "description": "Colour name or scheme"}
            }, "required": ["target"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "clear_scene",
            "description": ("Unload every structure and start over. ONLY when the user "
                            "explicitly asks to clear, reset or start fresh"),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_angle",
            "description": ("Measure the angle at one residue between two others, "
                            "in degrees"),
            "parameters": {"type": "object", "properties": {
                "a": {"type": "string", "description": "First residue"},
                "b": {"type": "string", "description": "Residue at the vertex"},
                "c": {"type": "string", "description": "Third residue"}
            }, "required": ["a", "b", "c"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_dihedral",
            "description": ("Measure a torsion (dihedral) angle through four residues "
                            "or atoms, in degrees"),
            "parameters": {"type": "object", "properties": {
                "a": {"type": "string", "description": "First point"},
                "b": {"type": "string", "description": "Second point"},
                "c": {"type": "string", "description": "Third point"},
                "d": {"type": "string", "description": "Fourth point"}
            }, "required": ["a", "b", "c", "d"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "find_contacts",
            "description": ("List every residue within a cutoff of a residue or ligand. "
                            "Use for 'what does the ligand bind to', 'what surrounds "
                            "residue 57', 'what is in the binding site'"),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string",
                           "description": "Residue or ligand, e.g. 'BEN', 'A/57', 'HIS57'"},
                "radius": {"type": "number",
                           "description": "Cutoff in Angstroms; 4.0 for direct contacts"},
                "include_water": {"type": "boolean",
                                  "description": "Include water molecules"}
            }, "required": ["target"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "describe_structure",
            "description": ("Report what a structure contains: how many standard amino "
                            "acids, which residues are non-standard (ligands, cofactors, "
                            "ions, modified residues, nucleotides), chains and waters. Use "
                            "this for any question about composition, contents, ligands, "
                            "cofactors or residue counts"),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string",
                           "description": "PDB ID to describe; omit for the active structure"},
                "detail": {"type": "string", "enum": ["brief", "full"],
                           "description": ("'brief' (default) for a short answer; 'full' only "
                                           "when the user asks for full or detailed output")}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "describe_fold",
            "description": (
                "Report a structure's fold/topology — 'what fold is this', 'describe "
                "the topology of chain A', 'is this a beta barrel', 'what is the "
                "secondary structure'. Reports an existing CATH/SCOP classification "
                "when the entry has one (a database lookup, more accurate than any "
                "guess) and a DSSP-computed secondary-structure topology string from "
                "this structure's own coordinates. This is fold/topology, not "
                "composition — use describe_structure for ligands/chains/residues — "
                "and never invent a fold name; report exactly what this tool returns, "
                "including when it says no classification is available."
            ),
            "parameters": {"type": "object", "properties": {
                "chain": {"type": "string",
                          "description": "Restrict to one chain, e.g. 'A'; omit for all chains"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "predict_mutation_effect",
            "description": (
                "Predict the likely effect of a single amino-acid substitution — 'what "
                "would mutating residue 45 to alanine do', 'is H92A tolerated', 'is this "
                "substitution damaging', 'which residues are tolerated at position 30', "
                "'how constrained / how conserved is residue 12'. ESM-2 protein language "
                "model, zero-shot "
                "masked-marginal log-likelihood ratio on the loaded chain's sequence. "
                "Needs a residue number the user gave. Omit mutant to rank all 19 "
                "substitutions. The result is a MODEL PREDICTION: report its score, "
                "band and caveats as given, and never present it as measured or as a "
                "stability (ΔΔG) value."
            ),
            "parameters": {"type": "object", "properties": {
                "residue":  {"type": "string",
                             "description": "Position as the user gave it, e.g. '45', 'A/45', "
                                            "'HIS92', or a mutation like 'H92A'"},
                "mutant":   {"type": "string",
                             "description": "Substituted amino acid, e.g. 'A' or 'alanine'; "
                                            "omit to rank all substitutions"},
                "wildtype": {"type": "string",
                             "description": "Native residue if the user named it, e.g. 'H'"},
                "chain":    {"type": "string",
                             "description": "Chain id if the user named one, e.g. 'B'"},
            }, "required": ["residue"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "find_structural_neighbors",
            "description": (
                "Find known structures this one resembles in 3D — 'what is this similar "
                "to', 'find structural homologs', 'which known folds look like this', "
                "'search Foldseek'. Runs a Foldseek structural search of the loaded "
                "structure's own coordinates and reports each hit's PDB id, TM-score, "
                "and that hit's own CATH/SCOP classification, plus a fold consensus. "
                "Works for AlphaFold models and local files. For 'what fold is this' "
                "use describe_fold first (it falls back to this search on its own). "
                "Report exactly what this tool returns, including 'no confident match'. "
                "Chains with no PDB match also get AlphaFold DB neighbours (similar "
                "proteins, predicted models, no fold name) — report those as similar "
                "proteins, never as a fold. "
                "If it returns NEEDS USER CHOICE, ask the user that question and stop."
            ),
            "parameters": {"type": "object", "properties": {
                "chain": {"type": "string",
                          "description": "Restrict to one chain, e.g. 'A'; omit for all chains"},
                "max_hits": {"type": "integer",
                             "description": "Neighbours per chain, default 5"},
                "where": {"type": "string", "enum": ["auto", "local", "online"],
                          "description": ("'online' ONLY when the user said to search "
                                          "online / upload; otherwise omit")},
                "database": {"type": "string", "enum": ["pdb", "alphafold"],
                             "description": ("'alphafold' ONLY when the user asks to "
                                             "search AlphaFold DB / predicted models / "
                                             "Swiss-Prot; otherwise omit")}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "find_pockets",
            "description": (
                "Find candidate ligand-binding pockets from the structure's own geometry "
                "(fpocket) — 'find the binding pocket', 'find the hidden pocket', 'where "
                "could a drug bind', 'is there a druggable site', 'find cavities'. Works "
                "with NO ligand bound: use this, not find_contacts, when the user asks "
                "where a pocket or binding site is without naming a ligand that is in "
                "the file. Reports each pocket's lining residues, fpocket score, "
                "druggability score and whether the file has something bound there. "
                "Report exactly what it returns; the scores are predictions, not "
                "binding measurements."
            ),
            "parameters": {"type": "object", "properties": {
                "chain": {"type": "string",
                          "description": "Only pockets lined by this chain, e.g. 'A'; omit for all"},
                "max_pockets": {"type": "integer",
                                "description": "Top pockets to show, default 5"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "score_conservation",
            "description": (
                "Score every residue of a chain for evolutionary conservation and colour "
                "the structure by it (MMseqs2 homology search against a local Swiss-Prot "
                "database, Jensen-Shannon divergence) — 'how conserved is this', 'which "
                "residues are conserved', 'conservation', 'is this position under "
                "selection', 'colour by conservation', 'which parts vary between "
                "species', ConSurf-style grades 1-9. Grades rank positions WITHIN the "
                "chain, so report them as relative. Conservation says a position is "
                "constrained, not what it does. After it, 'highlight conserved' or "
                "'highlight variable' shows those residues."
            ),
            "parameters": {"type": "object", "properties": {
                "chain": {"type": "string",
                          "description": "Chain id, e.g. 'A'; omit for the only protein chain"},
                "color": {"type": "boolean",
                          "description": "Colour the chain by grade in the viewer, default true"},
                "max_residues": {"type": "integer",
                                 "description": "Most/least conserved residues to list, default 12"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "dock_ligand",
            "description": (
                "Dock a small molecule into a site of the loaded structure with AutoDock "
                "Vina and show the top pose — 'dock X into this', 'can this drug bind "
                "here', 'dock aspirin', 'redock the ligand', 'docking', 'generate poses'. "
                "Runs the docking for real (receptor preparation, 3D ligand from SMILES, "
                "search, scoring), unlike setup_rosetta_docking which only writes input "
                "files. The ligand may be a SMILES string, a PDB component code (AQ4) or "
                "a name (erlotinib). The site may be 'pocket N' after find_pockets, or a "
                "bound group's code. Report the Vina score as an empirical estimate in "
                "kcal/mol, never as a measured affinity, and report the redock RMSD when "
                "the tool gives one."
            ),
            "parameters": {"type": "object", "properties": {
                "ligand": {"type": "string",
                           "description": "SMILES, PDB component code, or chemical name"},
                "site": {"type": "string",
                         "description": "'pocket 3' (after find_pockets), a bound group's "
                                        "code, or omit for the file's own ligand site"},
                "exhaustiveness": {"type": "integer",
                                   "description": "Vina search effort 1-64, default 16"},
                "poses": {"type": "integer", "description": "Poses to keep, 1-20, default 9"},
                "keep_cofactors": {"type": "boolean",
                                   "description": "Keep cofactors/metals in the receptor, "
                                                  "default true"}
            }, "required": ["ligand"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "predict_structure",
            "description": (
                "Predict a 3D structure from a sequence with ESMFold, locally — 'predict "
                "the structure of this sequence', 'fold this', 'I have a sequence with no "
                "PDB entry', 'model this construct/mutant/designed protein'. Use only "
                "when there is no experimental structure and no AlphaFold DB model: for a "
                "PDB id call fetch_structure, for a named protein call load_protein "
                "(which already falls back to the AlphaFold DB). pLDDT confidence lands "
                "in the B-factor column. Always report it as a prediction."
            ),
            "parameters": {"type": "object", "properties": {
                "sequence": {"type": "string",
                             "description": "Sequence to fold, plain or FASTA, up to 700 residues"},
                "protein": {"type": "string",
                            "description": "Protein name to take the UniProt sequence from, "
                                           "when no sequence is given"},
                "name": {"type": "string", "description": "Label for the model in the viewer"},
                "organism": {"type": "string", "description": "Organism for the lookup"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "compute_ddg",
            "description": (
                "Compute a mutation's ΔΔG in kcal/mol with a real force field (FoldX or "
                "Rosetta cartesian_ddg) on the loaded structure — 'what is the ΔΔG', "
                "'compute the stability change', 'how much does this mutation "
                "destabilize it', 'FoldX', 'Rosetta ddg'. Positive = destabilizing. "
                "Needs one of those licensed engines installed; when it reports "
                "unavailable, use predict_mutation_effect instead and say that its score "
                "is a proxy, not a ΔΔG. Report the direction more confidently than the "
                "number."
            ),
            "parameters": {"type": "object", "properties": {
                "residue": {"type": "string",
                            "description": "Position ('92', 'B/92', 'HIS92') or a whole "
                                           "mutation ('H92A')"},
                "mutant": {"type": "string", "description": "Amino acid to mutate to"},
                "wildtype": {"type": "string",
                             "description": "Residue the user says is there; checked against "
                                            "the file"},
                "chain": {"type": "string", "description": "Chain id, when several carry the "
                                                           "position"},
                "engine": {"type": "string",
                           "description": "'auto' (default), 'foldx' or 'rosetta'"}
            }, "required": ["residue"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "search_literature",
            "description": (
                "Search the published literature (Europe PMC) about a residue, a ligand or "
                "a question on this protein — 'what is known about', 'has anyone studied', "
                "'what do papers say', 'find references/citations/publications', 'is this "
                "residue described as catalytic', 'reported mutations'. Returns titles, "
                "authors, journal, year, PMID/DOI and the abstract sentences that mention "
                "the topic. Every claim taken from here MUST be attributed and cited with "
                "its PMID; never restate a paper's finding as PARORA's own result, and "
                "never cite a paper the tool did not return."
            ),
            "parameters": {"type": "object", "properties": {
                "topic": {"type": "string",
                          "description": "What about it, e.g. 'catalytic mechanism', "
                                         "'drug resistance'"},
                "protein": {"type": "string",
                            "description": "Protein name; omit to use the loaded structure's"},
                "residue": {"type": "string",
                            "description": "Residue to search for, e.g. 'His92', 'B/92'"},
                "ligand": {"type": "string", "description": "Ligand name or PDB component code"},
                "max_results": {"type": "integer", "description": "Papers to return, 1-10"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "run_recipe",
            "description": (
                "Run a saved workflow recipe — a named, fixed list of steps for a common "
                "expert task: binding_site_report (pockets, ligand contacts, interactions, "
                "highlight, figure), md_prep (inspect, prepare, Amber system), "
                "mutation_assessment (ESM-2, ΔΔG, conservation, literature for one "
                "mutation), structure_overview (composition, chains, fold, B-factors, "
                "pockets), interface_report (contacts and salt bridges / H-bonds between "
                "two chains), and the user's own saved recipes ('my standard prep', 'my "
                "usual workflow', 'the routine', 'the protocol'). Returns the steps; then "
                "call each step's tool in order. Call with no name to list the recipes."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string",
                         "description": "Recipe name, e.g. 'binding_site_report'; omit to list"},
                "ligand": {"type": "string",
                           "description": "Ligand component code the recipe is about, e.g. 'HEM'"},
                "mutation": {"type": "string",
                             "description": "Point mutation the user named, e.g. 'H92A' or 'B/H92A'"},
                "chains": {"type": "string",
                           "description": "Two chain ids for an interface, e.g. 'A,B'"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "save_recipe",
            "description": (
                "Save what the PREVIOUS request did (its plan, or the tools it ran) as a "
                "named, reusable workflow recipe — 'remember this as my standard prep', "
                "'save that workflow as kinase_check', 'make this a recipe'. Later the "
                "user runs it by name or phrase with run_recipe. Only when the user asks to "
                "save or remember a workflow."
            ),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string",
                         "description": "Short name, e.g. 'standard_prep'"},
                "phrase": {"type": "string",
                           "description": "The user's own words for it, e.g. 'my standard "
                                          "prep' — saying it later runs the recipe"},
                "description": {"type": "string",
                                "description": "One line on what it does"}
            }, "required": ["name"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "download_foldseek_database",
            "description": (
                "Start downloading the local Foldseek PDB database (~2.2 GB) in the "
                "background. ONLY when the user explicitly asked to download / install "
                "the database — never on your own initiative."
            ),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function", "function": {
            "name": "list_structures",
            "description": ("List the structures currently in the scene, how they are placed, "
                            "and every chain of each file with the molecule it is and the "
                            "residues it has. Only the loaded files — for other structures "
                            "of a protein use protein_structures."),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function", "function": {
            "name": "superpose_structures",
            "description": ("Superimpose one loaded structure onto another so they overlay in "
                            "the same coordinate frame, and report the RMSD. This is what "
                            "'superimpose', 'align', 'overlay' and 'compare structurally' mean"),
            "parameters": {"type": "object", "properties": {
                "mobile": {"type": "string", "description": "PDB ID of the structure to move"},
                "reference": {"type": "string", "description": "PDB ID of the structure that stays fixed"},
                "method": {"type": "string", "enum": ["auto", "resnum", "sequence"],
                           "description": "How to pair residues; 'auto' is almost always right"},
                "mobile_selection": {"type": "string",
                                     "description": "MDAnalysis selection of the mobile atoms to fit, e.g. 'protein and segid A'"},
                "reference_selection": {"type": "string",
                                        "description": "MDAnalysis selection of the reference atoms to fit"}
            }, "required": ["mobile", "reference"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "clear_superposition",
            "description": "Undo a superposition and put structures back at their deposited coordinates",
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "PDB ID, or 'all'"}
            }}
        }
    },
    {
        "type": "function", "function": {
            "name": "zoom",
            "description": "Focus the camera on a selection",
            "parameters": {"type": "object", "properties": {
                "selection": {"type": "string"}
            }, "required": ["selection"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "set_background",
            "description": "Set viewer background color: black, white, grey",
            "parameters": {"type": "object", "properties": {
                "color": {"type": "string"}
            }, "required": ["color"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "save_structure",
            "description": "Save the current structure to a file in the structures/ directory",
            "parameters": {"type": "object", "properties": {
                "filename": {"type": "string", "description": "e.g. my_protein.pdb"}
            }, "required": ["filename"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "remove_solvent",
            "description": "Remove all water molecules from the loaded structure and save",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_mda_distance",
            "description": "Measure the distance between two MDAnalysis atom selections. Use exact MDAnalysis syntax such as 'segid A and resid 50 and name CA'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sel1": {
                        "type": "string",
                        "description": "First MDAnalysis selection"
                    },
                    "sel2": {
                        "type": "string",
                        "description": "Second MDAnalysis selection"
                    }
                },
                "required": ["sel1", "sel2"]
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "summarize_chains",
            "description": ("Summarize the chains of the active loaded structure: which "
                            "molecule each chain is, its UniProt accession, and residue counts. "
                            "Answers 'what chains are in this structure', 'which chain is X'."),
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "list_residues",
            "description": (
                "List residues in the currently loaded protein structure, "
                "optionally restricted to a chain or segment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chain": {
                        "type": "string",
                        "description": "Optional chain or segment identifier, such as A or B.",
                        "default": ""
                    },
                    "max_rows": {
                        "type": "integer",
                        "default": 200
                    }
                }
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "bfactor_summary",
            "description": "Summarize B-factor values for the currently loaded structure.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "find_buried_residues",
            "description": ("Name the buried residues — the core — of the loaded structure, by "
                            "measuring each residue's relative solvent accessibility. This is "
                            "what a question about 'the core', 'buried', 'interior' or "
                            "'packed' positions asks for; it needs no backend. Use it before "
                            "compute_ddg or predict_mutation_effect when the positions are "
                            "described as core rather than named."),
            "parameters": {
                "type": "object",
                "properties": {
                    "chain": {
                        "type": "string",
                        "description": "Optional chain identifier, such as A; every protein "
                                       "chain when empty.",
                        "default": ""
                    },
                    "max_residues": {"type": "integer", "default": 15}
                    # No cutoff argument on purpose: qwen2.5:14b passed 0.2 and
                    # called 72 of 2LZM's 164 residues "the core". The buried
                    # cut-off is one definition (BURIED_RSA), the same one the
                    # ΔΔG report's burial line uses.
                }
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "detect_contacts",
            "description": "Detect residue-level contacts between two selections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sel1": {"type": "string", "default": "protein"},
                    "sel2": {"type": "string", "default": "protein"},
                    "cutoff": {"type": "number", "default": 4.0},
                    "max_rows": {"type": "integer", "default": 100}
                }
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "detect_salt_bridges",
            "description": ("Detect candidate salt bridges between acidic and basic residues. "
                            "Not for disulfide bonds — use find_interactions."),
            "parameters": {
                "type": "object",
                "properties": {
                        "chain": {
                            "type": "string",
                            "description": (
                                "Optional chain or segment identifier, such as A. "
                                "When provided, both interacting residues must "
                                "belong to that chain."
                            )
                        },
                    "cutoff": {"type": "number", "default": 4.0},
                    "max_rows": {"type": "integer", "default": 100}
                }
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "detect_hydrogen_bonds",
            "description": ("Detect candidate hydrogen bonds using a distance-based donor/acceptor "
                            "screen. Not for disulfide bonds — use find_interactions."),
            "parameters": {
                "type": "object",
                "properties": {
                    "cutoff": {"type": "number", "default": 3.5},
                    "max_rows": {"type": "integer", "default": 100}
                }
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "nearby_residues",
            "description": "Find residues near a selected atom, residue, ligand, or protein region using MDAnalysis selections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selection": {"type": "string"},
                    "cutoff": {"type": "number", "default": 5.0},
                    "max_rows": {"type": "integer", "default": 100}
                },
                "required": ["selection"]
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_mda_angle",
            "description": "Measure the angle formed by three atom selections using MDAnalysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sel1": {"type": "string"},
                    "sel2": {"type": "string"},
                    "sel3": {"type": "string"}
                },
                "required": ["sel1", "sel2", "sel3"]
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "measure_mda_dihedral",
            "description": "Measure the dihedral angle formed by four atom selections using MDAnalysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sel1": {"type": "string"},
                    "sel2": {"type": "string"},
                    "sel3": {"type": "string"},
                    "sel4": {"type": "string"}
                },
                "required": ["sel1", "sel2", "sel3", "sel4"]
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "align_structures",
            "description": "Structurally align two downloaded PDB structures by backbone RMSD",
            "parameters": {"type": "object", "properties": {
                "mobile_id": {"type": "string", "description": "PDB ID of structure to move"},
                "reference_id": {"type": "string", "description": "PDB ID of reference structure"}
            }, "required": ["mobile_id", "reference_id"]}
        }
    },
    {
        "type": "function", "function": {
            "name": "render_image",
            "description": ("Ray trace the current view with PyMOL into a "
                            "publication-quality PNG image. Use when the user asks to "
                            "render, ray trace, or make a figure/image/picture. This "
                            "does not change the interactive 3D viewer."),
            "parameters": {"type": "object", "properties": {
                "quality": {"type": "string",
                            "description": "'draft' (fast) or 'publication' (slow, best quality)"},
                "width":   {"type": "integer", "description": "pixels, e.g. 1200"},
                "height":  {"type": "integer", "description": "pixels, e.g. 900"}
            }, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_label",
            "description": ("Pin a text label onto a region of the structure in the 3D "
                            "viewer, so a figure can be read without a colour key. Use for "
                            "'label the transmembrane domain as TM', 'mark residues 1-500 "
                            "as the N-terminal domain', 'annotate chain A'."),
            "parameters": {"type": "object", "properties": {
                "text":      {"type": "string",
                              "description": "What the label should read, e.g. 'TM'"},
                "target":    {"type": "string",
                              "description": ("What to label: 'transmembrane', "
                                              "'extracellular', 'intracellular', a residue "
                                              "range like '100-250' or 'A/100-250', "
                                              "'chain A', or a residue like 'ARG12'")},
                "structure": {"type": "string",
                              "description": "Which loaded structure; empty means the active one"},
                "color":     {"type": "string",
                              "description": "yellow, white, cyan, orange, green, magenta, red, blue, or #RRGGBB"},
                "offset":    {"type": "number",
                              "description": ("Angstrom to push the label out from the "
                                              "region's centre so it clears the structure. "
                                              "Use 25-35 for a domain, 0 for a single residue.")}
            }, "required": ["text", "target"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "clear_labels",
            "description": "Remove pinned text labels from the viewer.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string",
                         "description": "Remove only labels reading this; empty removes all"}
            }, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_labels",
            "description": "List the text labels currently pinned to the scene.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_active_structure",
            "description": ("Make one of the loaded structures the active one, so "
                            "selections and analysis apply to it. Use for 'work on "
                            "1UBQ now', 'switch to the prepared copy', 'make 4HHB "
                            "active', 'analyse the other one instead'."),
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string",
                           "description": "PDB id or label of the structure to activate"}
            }, "required": ["target"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "show_structure",
            "description": ("Draw or stop drawing a WHOLE loaded structure without "
                            "unloading it, keeping its layers and any superposition. "
                            "Use for 'hide 1M17 for now', 'show 4HHB again', 'just "
                            "look at the prepared copy', 'bring the other structure "
                            "back'. For part of a structure use hide/show instead."),
            "parameters": {"type": "object", "properties": {
                "target":  {"type": "string",
                            "description": "PDB id or label; 'all' for every structure"},
                "visible": {"type": "boolean",
                            "description": "true to draw it, false to hide it"}
            }, "required": ["target"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "clear_measurements",
            "description": ("Remove the dashed measurement and interaction lines from "
                            "the viewer. Use for 'clear the measurements', 'remove the "
                            "distance lines', 'get rid of the interaction lines', 'take "
                            "the dashed lines off'. Structures and colours are kept."),
            "parameters": {"type": "object", "properties": {
                "kind": {"type": "string",
                         "description": ("'measurements' for distances, angles and "
                                         "dihedrals, 'interactions' for interaction "
                                         "lines, 'all' for both (default)")}
            }, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_membrane_build",
            "description": ("Stop the running membrane (PACKMOL-Memgen) build. Use for "
                            "'cancel the membrane build', 'stop packing the lipids', "
                            "'kill the membrane job'. Its files are kept."),
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
]
# Lambda dispatch table maps tool names → callables with argument extraction

def _safe_int(value, default):
    if value is None:
        return default

    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("", "none", "null"):
            return default

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default):
    if value is None:
        return default
    return float(value)


def _num(value, default: float) -> float:
    """A number from a tool argument: 100, "100", "100 ns"; default otherwise."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    m = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    return float(m.group(0)) if m else default


def _given(value) -> bool:
    """False for an argument the model left empty ("", None, "null", "none")."""
    return value is not None and str(value).strip().lower() not in ("", "none", "null")


def _known_args(fn, args: dict) -> dict:
    """The tool arguments `fn` accepts — a stray key must not crash the call."""
    import inspect
    accepted = inspect.signature(fn).parameters
    return {k: v for k, v in (args or {}).items() if k in accepted}


__all__ = [n for n in list(globals()) if not n.startswith("__")]
