#!/bin/bash
# Check this machine for the OPTIONAL tools app.py's agent can use --
# AmberTools, PyMOL, DSSP, Foldseek (+ its reference database), fpocket, ESM-2
# and ESMFold, MMseqs2 (+ its Swiss-Prot database) and AutoDock Vina
# (torch env + model checkpoint) -- and
# offer to install whichever are missing.
#
# run.sh now installs all of these automatically on every launch; this
# script stays for an interactive, ask-first re-check.
#
# None of these are required to run the app (run.sh already runs fine
# without any of them; the tools that need them just report "unavailable").
# This script exists for someone who wants the fuller feature set and would
# rather be asked than dig the install commands out of run.sh/requirements.txt
# themselves. It only ever touches its own named conda envs (ambertools,
# pymol-render, dssp, foldseek, fpocket, esm), the Hugging Face model cache and protein-viz-agent/foldseek_db/ (or
# $FOLDSEEK_DB) -- nothing here is required for those names, run.sh's
# existing discovery logic already looks for exactly these.
#
# Usage:
#   bash setup_tools.sh              # check each tool, prompt before installing
#   bash setup_tools.sh --yes        # check each tool, install whatever is missing, no prompts
#   bash setup_tools.sh --check-only # report status only, never install, never prompt
set -u

cd "$(dirname "$0")"

ASSUME_YES=false
CHECK_ONLY=false
for arg in "$@"; do
    case "$arg" in
        --yes|-y) ASSUME_YES=true ;;
        --check-only) CHECK_ONLY=true ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg (see --help)"
            exit 1
            ;;
    esac
done

# ── Locate conda ──────────────────────────────────────────────────────────────
# Same candidate list as run.sh's conda discovery, kept as its own copy for
# the same reason run.sh/deploy.sh/ollama.sh don't share code with each
# other -- each entry point (script) here is independent on purpose.
CONDA_ROOT=""
for candidate in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" \
                 "/opt/homebrew/Caskroom/miniconda/base" "/opt/anaconda3" "/opt/miniconda3"; do
    if [ -f "$candidate/etc/profile.d/conda.sh" ]; then
        CONDA_ROOT="$candidate"
        break
    fi
done

if [ -z "$CONDA_ROOT" ]; then
    echo "Could not find a conda installation. Install Miniconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    echo "All three tools below are installed as conda environments, so none"
    echo "of this script can do anything without conda."
    exit 1
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
echo "Using conda at $CONDA_ROOT"
echo

confirm() {
    # $1 = prompt text. Returns 0 (install) or 1 (skip).
    if $CHECK_ONLY; then
        return 1
    fi
    if $ASSUME_YES; then
        return 0
    fi
    if [ ! -t 0 ]; then
        echo "  (non-interactive, no terminal to prompt on -- skipping. Use --yes to install without asking.)"
        return 1
    fi
    local reply
    read -r -p "  $1 [y/N] " reply
    case "$reply" in
        [yY]|[yY][eE][sS]) return 0 ;;
        *) return 1 ;;
    esac
}

STATUS_AMBERTOOLS="not checked"
STATUS_PYMOL="not checked"
STATUS_DSSP="not checked"
STATUS_FOLDSEEK="not checked"
STATUS_FOLDSEEK_DB="not checked"
STATUS_FOLDSEEK_AFDB="not checked"
STATUS_FPOCKET="not checked"
STATUS_ESM="not checked"
STATUS_ESM_MODEL="not checked"
STATUS_ESMFOLD="not checked"
STATUS_MMSEQS="not checked"
STATUS_MMSEQS_DB="not checked"
STATUS_VINA="not checked"
STATUS_DDG="not checked"

# ── 1. AmberTools ────────────────────────────────────────────────────────────
# Needed by: prepare_structure (hydrogens via reduce), build_membrane,
# simulation/quantum/oniom setup. Matches run.sh's own cross-conda-root
# matching (an env can live under a different conda root than the one this
# script found and still be picked up by name or path basename).
echo "── AmberTools ──────────────────────────────────────────────────────────"
AMBERTOOLS_ENV="ambertools"
AMBER_ENV_PATH=$(conda env list | awk -v e="$AMBERTOOLS_ENV" \
    '{n=split($NF,parts,"/")} $1==e || parts[n]==e {print $NF; exit}')
if [ -n "$AMBER_ENV_PATH" ] && [ -x "$AMBER_ENV_PATH/bin/packmol-memgen" ]; then
    echo "Found -- $AMBER_ENV_PATH"
    STATUS_AMBERTOOLS="found ($AMBER_ENV_PATH)"
else
    echo "Not found. Used by: prepare_structure (hydrogens), build_membrane,"
    echo "simulation/quantum/oniom tool setup."
    if confirm "Install AmberTools now? This downloads a conda-forge package (can take several minutes)."; then
        if conda create -n "$AMBERTOOLS_ENV" --override-channels -c conda-forge ambertools -y; then
            STATUS_AMBERTOOLS="installed"
            echo "AmberTools installed."
        else
            STATUS_AMBERTOOLS="install failed"
            echo "AmberTools install failed -- see the conda output above."
        fi
    else
        STATUS_AMBERTOOLS="skipped"
        echo "Skipped."
    fi
fi
echo

# ── 2. PyMOL ─────────────────────────────────────────────────────────────────
# Needed by: render_image (ray-traced publication figures). Checks every env
# whose name mentions pymol, not just the first match -- a name match alone
# doesn't guarantee `import pymol2` actually works (found on this machine
# during testing: one such env had the name but not the package).
echo "── PyMOL ────────────────────────────────────────────────────────────────"
PYMOL_FOUND=""
while IFS= read -r envpath; do
    [ -z "$envpath" ] && continue
    if [ -x "$envpath/bin/python" ] && "$envpath/bin/python" -c "import pymol2" >/dev/null 2>&1; then
        PYMOL_FOUND="$envpath"
        break
    fi
done < <(conda env list | awk '$1 ~ /pymol/ {print $NF}')

if [ -n "$PYMOL_FOUND" ]; then
    echo "Found -- $PYMOL_FOUND (import pymol2 works)"
    STATUS_PYMOL="found ($PYMOL_FOUND)"
else
    echo "Not found (or a pymol-named env exists but can't import pymol2)."
    echo "Used by: render_image (PyMOL ray-traced figures)."
    if confirm "Install PyMOL (open-source build) now? This downloads a conda-forge package."; then
        if conda create -n pymol-render -c conda-forge pymol-open-source -y; then
            STATUS_PYMOL="installed"
            echo "PyMOL installed."
        else
            STATUS_PYMOL="install failed"
            echo "PyMOL install failed -- see the conda output above."
        fi
    else
        STATUS_PYMOL="skipped"
        echo "Skipped."
    fi
fi
echo

# ── 3. DSSP ──────────────────────────────────────────────────────────────────
# Needed by: describe_fold's computed-topology half (its CATH/SCOP half is a
# plain HTTP call and needs nothing here). conda-forge's dssp 4.x has been
# observed to segfault unpredictably on at least one arm64 macOS machine
# (every input, including DSSP's own bundled test file); dssp=3.1.4 was
# stable there. Rather than assume that's true on every machine, this
# installs the current package first and smoke-tests it for real, only
# falling back to 3.x if the smoke test actually fails here.
echo "── DSSP ─────────────────────────────────────────────────────────────────"
dssp_bin=""
if [ -n "${DSSP_BIN:-}" ] && [ -x "${DSSP_BIN:-}" ]; then
    dssp_bin="$DSSP_BIN"
elif command -v mkdssp >/dev/null 2>&1; then
    dssp_bin="$(command -v mkdssp)"
else
    DSSP_ENV_PATH=$(conda env list | awk '$1 ~ /dssp/ {print $NF; exit}')
    if [ -n "$DSSP_ENV_PATH" ] && [ -x "$DSSP_ENV_PATH/bin/mkdssp" ]; then
        dssp_bin="$DSSP_ENV_PATH/bin/mkdssp"
    fi
fi

if [ -n "$dssp_bin" ] && "$dssp_bin" --version >/dev/null 2>&1; then
    echo "Found -- $dssp_bin ($("$dssp_bin" --version 2>&1 | head -1))"
    STATUS_DSSP="found ($dssp_bin)"
elif [ -n "$dssp_bin" ]; then
    echo "Found a binary at $dssp_bin but it fails to even run \`--version\` --"
    echo "broken install, not just missing."
    if confirm "Reinstall DSSP as dssp=3.1.4 (the version known to work) now?"; then
        if conda install -n dssp -c conda-forge "dssp=3" -y 2>/dev/null \
           || conda create -n dssp -c conda-forge "dssp=3" -y; then
            STATUS_DSSP="reinstalled as 3.x"
            echo "DSSP reinstalled as 3.x."
        else
            STATUS_DSSP="install failed"
            echo "DSSP install failed -- see the conda output above."
        fi
    else
        STATUS_DSSP="skipped (broken)"
        echo "Skipped."
    fi
else
    echo "Not found. Used by: describe_fold's computed secondary-structure"
    echo "topology (its CATH/SCOP classification lookup still works without it)."
    if confirm "Install DSSP now? This downloads a conda-forge package."; then
        if conda create -n dssp -c conda-forge dssp -y; then
            if "$CONDA_ROOT/envs/dssp/bin/mkdssp" --version >/dev/null 2>&1; then
                STATUS_DSSP="installed (4.x, smoke test passed)"
                echo "DSSP installed and smoke-tested OK."
            else
                echo "DSSP 4.x installed but fails to run \`--version\` on this machine"
                echo "(matches the known arm64 macOS segfault) -- falling back to 3.x."
                if conda install -n dssp -c conda-forge "dssp=3" -y; then
                    STATUS_DSSP="installed (fell back to 3.x)"
                    echo "DSSP 3.x installed."
                else
                    STATUS_DSSP="install failed"
                    echo "DSSP 3.x fallback install failed -- see the conda output above."
                fi
            fi
        else
            STATUS_DSSP="install failed"
            echo "DSSP install failed -- see the conda output above."
        fi
    else
        STATUS_DSSP="skipped"
        echo "Skipped."
    fi
fi
echo

# ── 4. Foldseek (binary + reference database) ───────────────────────────────
# Needed by: find_structural_neighbors, and describe_fold's fallback for
# chains with no CATH/SCOP classification of their own (AlphaFold models,
# local files, recent entries). Two separate pieces: the binary (small conda
# package) and a reference database to search against. The PDB database is
# ~2.2 GB to download, ~4.2 GB unpacked -- asked for separately and never
# fetched silently.
echo "── Foldseek ─────────────────────────────────────────────────────────────"
FOLDSEEK_DB_PREFIX="${FOLDSEEK_DB:-$PWD/protein-viz-agent/foldseek_db/pdb}"
fs_bin=""
if [ -n "${FOLDSEEK_BIN:-}" ] && [ -x "${FOLDSEEK_BIN:-}" ]; then
    fs_bin="$FOLDSEEK_BIN"
elif command -v foldseek >/dev/null 2>&1; then
    fs_bin="$(command -v foldseek)"
else
    FS_ENV_PATH=$(conda env list | awk '$1 ~ /foldseek/ {print $NF; exit}')
    if [ -n "$FS_ENV_PATH" ] && [ -x "$FS_ENV_PATH/bin/foldseek" ]; then
        fs_bin="$FS_ENV_PATH/bin/foldseek"
    fi
fi

if [ -n "$fs_bin" ] && "$fs_bin" version >/dev/null 2>&1; then
    echo "Binary found -- $fs_bin ($("$fs_bin" version 2>&1 | head -1))"
    STATUS_FOLDSEEK="found ($fs_bin)"
else
    echo "Binary not found. Used by: find_structural_neighbors, and describe_fold's"
    echo "fallback for structures with no CATH/SCOP classification of their own."
    if confirm "Install Foldseek now? This downloads a small conda-forge/bioconda package."; then
        if conda create -n foldseek -c conda-forge -c bioconda foldseek -y; then
            fs_bin="$CONDA_ROOT/envs/foldseek/bin/foldseek"
            STATUS_FOLDSEEK="installed"
            echo "Foldseek installed."
        else
            STATUS_FOLDSEEK="install failed"
            echo "Foldseek install failed -- see the conda output above."
        fi
    else
        STATUS_FOLDSEEK="skipped"
        echo "Skipped."
    fi
fi

if [ -f "$FOLDSEEK_DB_PREFIX.dbtype" ]; then
    echo "Database found -- $FOLDSEEK_DB_PREFIX"
    STATUS_FOLDSEEK_DB="found ($FOLDSEEK_DB_PREFIX)"
elif [ -n "$fs_bin" ] && [ -x "$fs_bin" ]; then
    echo "Reference database not found at $FOLDSEEK_DB_PREFIX."
    if confirm "Download the Foldseek PDB database now? ~2.2 GB download, ~4.2 GB on disk."; then
        mkdir -p "$(dirname "$FOLDSEEK_DB_PREFIX")"
        fs_tmp="$(mktemp -d)"
        if "$fs_bin" databases PDB "$FOLDSEEK_DB_PREFIX" "$fs_tmp"; then
            STATUS_FOLDSEEK_DB="downloaded ($FOLDSEEK_DB_PREFIX)"
            echo "Foldseek PDB database ready."
        else
            STATUS_FOLDSEEK_DB="download failed"
            echo "Database download failed -- see the output above."
        fi
        rm -rf "$fs_tmp"
    else
        STATUS_FOLDSEEK_DB="skipped"
        echo "Skipped. Later: foldseek databases PDB $FOLDSEEK_DB_PREFIX /tmp/fs"
    fi
else
    STATUS_FOLDSEEK_DB="not checked (no binary)"
fi

# Optional second database: AlphaFold models of reviewed UniProt entries.
# Used when a chain has no PDB match (e.g. AF-O95905) or when asked for
# AlphaFold DB explicitly. Asked separately -- another ~1.6 GB.
FOLDSEEK_AFDB_PREFIX="${FOLDSEEK_AFDB:-$PWD/protein-viz-agent/foldseek_db/afdb_swissprot}"
if [ -f "$FOLDSEEK_AFDB_PREFIX.dbtype" ]; then
    echo "AlphaFold DB (Swiss-Prot) database found -- $FOLDSEEK_AFDB_PREFIX"
    STATUS_FOLDSEEK_AFDB="found ($FOLDSEEK_AFDB_PREFIX)"
elif [ -n "$fs_bin" ] && [ -x "$fs_bin" ]; then
    echo "Optional AlphaFold DB (Swiss-Prot) database not found at $FOLDSEEK_AFDB_PREFIX."
    if confirm "Download it now? ~1.6 GB download, ~2.4 GB on disk (optional)."; then
        mkdir -p "$(dirname "$FOLDSEEK_AFDB_PREFIX")"
        fs_tmp="$(mktemp -d)"
        if "$fs_bin" databases Alphafold/Swiss-Prot "$FOLDSEEK_AFDB_PREFIX" "$fs_tmp"; then
            STATUS_FOLDSEEK_AFDB="downloaded ($FOLDSEEK_AFDB_PREFIX)"
            echo "AlphaFold DB (Swiss-Prot) database ready."
        else
            STATUS_FOLDSEEK_AFDB="download failed"
            echo "Database download failed -- see the output above."
        fi
        rm -rf "$fs_tmp"
    else
        STATUS_FOLDSEEK_AFDB="skipped"
        echo "Skipped. Later: foldseek databases Alphafold/Swiss-Prot $FOLDSEEK_AFDB_PREFIX /tmp/fs"
    fi
else
    STATUS_FOLDSEEK_AFDB="not checked (no binary)"
fi
echo

# ── 4.5. fpocket ─────────────────────────────────────────────────────────────
# Needed by: find_pockets (binding-pocket / druggability detection from the
# structure's geometry). Single small binary, no database, no GPU. fpocket
# has no --version flag; run bare it prints a usage banner naming itself.
echo "── fpocket ──────────────────────────────────────────────────────────────"
fp_bin=""
if [ -n "${FPOCKET_BIN:-}" ] && [ -x "${FPOCKET_BIN:-}" ]; then
    fp_bin="$FPOCKET_BIN"
elif command -v fpocket >/dev/null 2>&1; then
    fp_bin="$(command -v fpocket)"
else
    FP_ENV_PATH=$(conda env list | awk '$1 ~ /fpocket/ {print $NF; exit}')
    if [ -n "$FP_ENV_PATH" ] && [ -x "$FP_ENV_PATH/bin/fpocket" ]; then
        fp_bin="$FP_ENV_PATH/bin/fpocket"
    fi
fi

if [ -n "$fp_bin" ] && "$fp_bin" 2>&1 | grep -qi fpocket; then
    echo "Found -- $fp_bin"
    STATUS_FPOCKET="found ($fp_bin)"
else
    echo "Not found. Used by: find_pockets (candidate binding pockets + druggability)."
    if confirm "Install fpocket now? This downloads a small conda-forge package."; then
        if conda create -n fpocket -c conda-forge fpocket -y; then
            STATUS_FPOCKET="installed"
            echo "fpocket installed."
        else
            STATUS_FPOCKET="install failed"
            echo "fpocket install failed -- see the conda output above."
        fi
    else
        STATUS_FPOCKET="skipped"
        echo "Skipped."
    fi
fi
echo

# ── 5. ESM-2 (torch + transformers env, plus the model checkpoint) ───────────
# Needed by: predict_mutation_effect (zero-shot mutation-effect scoring).
# torch stays out of the parora env and the Docker image; the worker runs in
# its own env. Any env whose name mentions esm or torch and can import both
# counts (esm_tools.py discovers it the same way). The checkpoint is fetched
# once into the Hugging Face cache; after that the app runs it offline.
echo "── ESM-2 ────────────────────────────────────────────────────────────────"
ESM_MODEL_NAME="${ESM_MODEL:-facebook/esm2_t33_650M_UR50D}"
ESM_FOUND=""
if [ -n "${ESM_PYTHON:-}" ] && "$ESM_PYTHON" -c "import torch, transformers" >/dev/null 2>&1; then
    ESM_FOUND="$ESM_PYTHON"
else
    while IFS= read -r envpath; do
        [ -z "$envpath" ] && continue
        if [ -x "$envpath/bin/python" ] && "$envpath/bin/python" -c "import torch, transformers" >/dev/null 2>&1; then
            ESM_FOUND="$envpath/bin/python"
            break
        fi
    done < <(conda env list | awk '$1 ~ /esm|torch/ {print $NF}')
fi
if [ -n "$ESM_FOUND" ]; then
    echo "Found -- $ESM_FOUND (torch + transformers import)"
    STATUS_ESM="found ($ESM_FOUND)"
else
    echo "Not found. Used by: predict_mutation_effect (ESM-2 mutation-effect scoring)."
    if confirm "Create an 'esm' env with PyTorch + transformers now? Large download (~1-2 GB)."; then
        if conda create -n esm -c conda-forge python=3.11 pytorch transformers -y; then
            ESM_FOUND="$(conda env list | awk '$1=="esm" {print $NF; exit}')/bin/python"
            STATUS_ESM="installed"
            echo "ESM env installed."
        else
            STATUS_ESM="install failed"
            echo "ESM env install failed -- see the conda output above."
        fi
    else
        STATUS_ESM="skipped"
        echo "Skipped."
    fi
fi
if [ -n "$ESM_FOUND" ]; then
    ESM_CACHED_PROBE="from huggingface_hub import try_to_load_from_cache as t; import sys
sys.exit(0 if all(isinstance(t('$ESM_MODEL_NAME', f), str) for f in ('config.json','model.safetensors')) else 1)"
    if "$ESM_FOUND" -c "$ESM_CACHED_PROBE" >/dev/null 2>&1; then
        echo "Model $ESM_MODEL_NAME already downloaded."
        STATUS_ESM_MODEL="found"
    elif confirm "Download $ESM_MODEL_NAME from Hugging Face now (~2.6 GB, once)?"; then
        if "$ESM_FOUND" -c "from huggingface_hub import snapshot_download
snapshot_download('$ESM_MODEL_NAME', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"; then
            STATUS_ESM_MODEL="downloaded"
        else
            STATUS_ESM_MODEL="download failed"
        fi
    else
        STATUS_ESM_MODEL="skipped"
    fi
else
    STATUS_ESM_MODEL="not checked (no env)"
fi
# ESMFold (S14.3) shares this env; only its checkpoint differs, and it is big.
if [ -n "$ESM_FOUND" ]; then
    ESMFOLD_MODEL_NAME="${ESMFOLD_MODEL:-facebook/esmfold_v1}"
    ESMFOLD_PROBE="from huggingface_hub import try_to_load_from_cache as t; import sys
sys.exit(0 if all(isinstance(t('$ESMFOLD_MODEL_NAME', f), str) for f in ('config.json','pytorch_model.bin')) else 1)"
    if "$ESM_FOUND" -c "$ESMFOLD_PROBE" >/dev/null 2>&1; then
        echo "Model $ESMFOLD_MODEL_NAME already downloaded."
        STATUS_ESMFOLD="found"
    elif confirm "Download $ESMFOLD_MODEL_NAME for predict_structure (~8.5 GB, once)?"; then
        if "$ESM_FOUND" -c "from huggingface_hub import snapshot_download
snapshot_download('$ESMFOLD_MODEL_NAME', allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])"; then
            STATUS_ESMFOLD="downloaded"
        else
            STATUS_ESMFOLD="download failed"
        fi
    else
        STATUS_ESMFOLD="skipped"
    fi
else
    STATUS_ESMFOLD="not checked (no env)"
fi
echo

# ── 6. MMseqs2 + its sequence database (S14.1: score_conservation) ───────────
# Needed by: score_conservation (homology search, then per-residue
# conservation). The database is UniProtKB/Swiss-Prot in MMseqs2's own
# format, built once by `mmseqs databases` -- ~1.2 GB on disk, local only.
echo "── MMseqs2 (conservation) ───────────────────────────────────────────────"
MM_DB="${MMSEQS_DB:-$PWD/protein-viz-agent/mmseqs_db/swissprot}"
mm_bin=""
if [ -n "${MMSEQS_BIN:-}" ] && [ -x "${MMSEQS_BIN:-}" ]; then
    mm_bin="$MMSEQS_BIN"
elif command -v mmseqs >/dev/null 2>&1; then
    mm_bin="$(command -v mmseqs)"
else
    MM_ENV_PATH=$(conda env list | awk '$1 ~ /mmseqs/ {print $NF; exit}')
    if [ -n "$MM_ENV_PATH" ] && [ -x "$MM_ENV_PATH/bin/mmseqs" ]; then
        mm_bin="$MM_ENV_PATH/bin/mmseqs"
    fi
fi
if [ -n "$mm_bin" ]; then
    echo "Found -- $mm_bin"
    STATUS_MMSEQS="found ($mm_bin)"
else
    echo "Not found. Used by: score_conservation (per-residue conservation, colouring)."
    if confirm "Install MMseqs2 now? Small conda package."; then
        if conda create -n mmseqs2 -c conda-forge -c bioconda mmseqs2 -y; then
            mm_bin="$(conda env list | awk '$1=="mmseqs2" {print $NF; exit}')/bin/mmseqs"
            STATUS_MMSEQS="installed"
        else
            STATUS_MMSEQS="install failed"
        fi
    else
        STATUS_MMSEQS="skipped"
    fi
fi
if [ -n "$mm_bin" ] && [ -x "$mm_bin" ]; then
    if [ -f "$MM_DB.dbtype" ]; then
        echo "Database already built -- $MM_DB"
        STATUS_MMSEQS_DB="found ($MM_DB)"
    elif confirm "Download the UniProtKB/Swiss-Prot database to $MM_DB (~1.2 GB on disk)?"; then
        mkdir -p "$(dirname "$MM_DB")"
        mm_tmp="$(mktemp -d)"
        if "$mm_bin" databases UniProtKB/Swiss-Prot "$MM_DB" "$mm_tmp"; then
            STATUS_MMSEQS_DB="downloaded"
        else
            STATUS_MMSEQS_DB="download failed"
        fi
        rm -rf "$mm_tmp"
    else
        STATUS_MMSEQS_DB="skipped"
    fi
else
    STATUS_MMSEQS_DB="not checked (no binary)"
fi
echo

# ── 7. AutoDock Vina + Meeko + RDKit (S14.2: dock_ligand) ────────────────────
# Needed by: dock_ligand. One interpreter must import all three, so this
# checks the env as a whole. conda's meeko lags RDKit, so pip upgrades it.
echo "── AutoDock Vina (docking) ──────────────────────────────────────────────"
vina_py=""
if [ -n "${VINA_PYTHON:-}" ] && "$VINA_PYTHON" -c "import vina, meeko, rdkit" >/dev/null 2>&1; then
    vina_py="$VINA_PYTHON"
else
    while IFS= read -r envpath; do
        [ -z "$envpath" ] && continue
        if [ -x "$envpath/bin/python" ] \
            && "$envpath/bin/python" -c "import vina, meeko, rdkit" >/dev/null 2>&1; then
            vina_py="$envpath/bin/python"
            break
        fi
    done < <(conda env list | awk '$1 ~ /vina|autodock|adtools/ {print $NF}')
fi
if [ -n "$vina_py" ]; then
    echo "Found -- $vina_py (vina + meeko + rdkit import)"
    STATUS_VINA="found ($vina_py)"
else
    echo "Not found. Used by: dock_ligand (runs the docking, not just input files)."
    if confirm "Create a 'vina' env with AutoDock Vina, Meeko and RDKit now (~0.5 GB)?"; then
        if conda create -n vina -c conda-forge python=3.12 vina meeko rdkit gemmi scipy -y; then
            vina_py="$(conda env list | awk '$1=="vina" {print $NF; exit}')/bin/python"
            "$vina_py" -m pip install -q --upgrade "meeko>=0.6" || true
            STATUS_VINA="installed"
        else
            STATUS_VINA="install failed"
        fi
    else
        STATUS_VINA="skipped"
    fi
fi
echo

# ── 8. ΔΔG force field (S14.4: compute_ddg) — look only, never install ───────
# FoldX needs an academic licence and Rosetta a non-commercial one, each
# accepted by the user in person, so this script will not download either.
echo "── ddG force field (FoldX / Rosetta) ────────────────────────────────────"
ddg_found=""
ddg_expired=""
# A FoldX licence is dated and the date is compiled in: past it the binary still
# runs and still prints its name, so reporting it as found would contradict what
# ddg.py then does with it (todo.txt D9).
for cand in "${FOLDX_BIN:-}" "$(command -v foldx 2>/dev/null)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" --version 2>&1 | grep -qiE 'time has expired|licen[cs]e (has )?expired'; then
        [ -n "$ddg_expired" ] || ddg_expired="$cand"
        continue
    fi
    ddg_found="FoldX ($cand)"; break
done
if [ -z "$ddg_found" ]; then
    for cand in "${ROSETTA_DDG_BIN:-}" "$(command -v cartesian_ddg 2>/dev/null)"; do
        [ -n "$cand" ] && [ -x "$cand" ] && { ddg_found="Rosetta ($cand)"; break; }
    done
fi
if [ -n "$ddg_found" ]; then
    echo "Found -- $ddg_found"
    [ -n "$ddg_expired" ] && echo "  (FoldX at $ddg_expired skipped: licence expired)"
    STATUS_DDG="found ($ddg_found)"
elif [ -n "$ddg_expired" ]; then
    echo "FoldX is installed at $ddg_expired but its licence has expired, so compute_ddg will"
    echo "report unavailable and stability questions get the ESM-2 + burial proxy instead."
    echo "FoldX licences are dated, not renewed in place: sign in to the same academic account"
    echo "at foldxsuite.crg.eu, download the current build and unpack it beside the old one."
    STATUS_DDG="FoldX licence expired"
else
    echo "None installed. compute_ddg will report unavailable, and stability questions get"
    echo "the ESM-2 + burial proxy instead (which is not a ddG)."
    echo "Neither engine can be installed from here -- both need a licence you accept:"
    echo "  FoldX:   foldxsuite.crg.eu (academic licence), then export FOLDX_BIN=/path/to/foldx"
    echo "  Rosetta: rosettacommons.org (free non-commercial), then"
    echo "           export ROSETTA_DDG_BIN=/path/to/cartesian_ddg"
    STATUS_DDG="not installed (licensed)"
fi
echo

# ── Summary ──────────────────────────────────────────────────────────────────
echo "── Summary ──────────────────────────────────────────────────────────────"
printf "  %-12s %s\n" "AmberTools" "$STATUS_AMBERTOOLS"
printf "  %-12s %s\n" "PyMOL" "$STATUS_PYMOL"
printf "  %-12s %s\n" "DSSP" "$STATUS_DSSP"
printf "  %-12s %s\n" "Foldseek" "$STATUS_FOLDSEEK"
printf "  %-12s %s\n" "Foldseek DB" "$STATUS_FOLDSEEK_DB"
printf "  %-12s %s\n" "AFDB (opt.)" "$STATUS_FOLDSEEK_AFDB"
printf "  %-12s %s\n" "fpocket" "$STATUS_FPOCKET"
printf "  %-12s %s\n" "ESM-2 env" "$STATUS_ESM"
printf "  %-12s %s\n" "ESM-2 model" "$STATUS_ESM_MODEL"
printf "  %-12s %s\n" "ESMFold" "$STATUS_ESMFOLD"
printf "  %-12s %s\n" "MMseqs2" "$STATUS_MMSEQS"
printf "  %-12s %s\n" "Swiss-Prot DB" "$STATUS_MMSEQS_DB"
printf "  %-12s %s\n" "AutoDock Vina" "$STATUS_VINA"
printf "  %-12s %s\n" "ddG engine" "$STATUS_DDG"
echo
echo "Nothing further to do -- run.sh's own discovery already looks for these"
echo "exact conda env names (ambertools, a *pymol* name, dssp, foldseek, fpocket) every time it"
echo "starts the app, so a freshly installed tool is picked up automatically"
echo "on the next \`bash run.sh\`."
