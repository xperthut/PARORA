# PARORA on a Linux / Ubuntu server

Step-by-step setup for running PARORA on an Ubuntu server (22.04 or 24.04 LTS,
x86-64 or aarch64). It covers what the project is, everything it installs or
downloads, which LLMs to pull, and how to keep it running as a service.

> **Deploying on Meharry CORTEX HPC (EDA)?** Start with
> [section 12](#12-meharry-cortex-hpc-eda). CORTEX runs SUSE Linux Enterprise
> 15-SP4, and users have no root access, so `apt`, `sudo`, systemd and nginx
> (sections 3, 5 and 6) don't apply there as written. Section 12 says what to
> do instead and which questions to settle with EDA first. Sections 1, 2, 4.3,
> 7, 9 and 11 apply unchanged.

---

## 1. What PARORA is

PARORA is a natural-language front end for exploring protein structures. You type
a request ("load 1M17 and show the ligand contacts"); a **local LLM served by
Ollama** picks tools that search RCSB PDB / UniProt, load structures, drive an
NGL.js 3D viewer in the browser, and run structural analysis, structure
preparation and MD/QM input generation.

- No cloud API keys. All LLM inference runs on the server through Ollama.
- The server does need **outbound HTTPS** to public science databases (section 9).

### Entry points (pick one)

All three live in `protein-viz-agent/`. They don't share code, and each one
uses its own model:

| Entry point | Command | Model (config.yaml) | Port | Tools |
| --- | --- | --- | --- | --- |
| **`app.py`** (full agent, the one to deploy) | `bash run.sh` | `qwen2.5:14b` | 8501 | 67 tools: analysis, prep, MD/QM, pockets, Foldseek, ESM-2, PyMOL |
| `server.py` (FastAPI + SSE) | `uvicorn server:app` | `qwen2.5:7b` | 8000 | 3 tools (search, load, style) |
| `app_lite.py` (debug) | `streamlit run app_lite.py` | `llama3.2:latest` | 8501 | same 3 tools |

The rest of this guide assumes **`app.py` launched by `run.sh`**. It's the
only path that reaches every tool, including AmberTools and PyMOL. Docker
(section 8) runs `app.py` too, but leaves those two out.

---

## 2. Hardware requirements

| Resource | Minimum (CPU only, 1-3 users) | Recommended (GPU, ~10-20 users) |
| --- | --- | --- |
| OS | 64-bit Ubuntu 22.04+ | Ubuntu 22.04 / 24.04 LTS |
| CPU | 8 cores, x86-64 with AVX2 | 16+ cores |
| RAM | 16 GB (`qwen2.5:14b` needs ~12 GB loaded) | 32-64 GB |
| GPU | none (answers are slow: tens of seconds) | NVIDIA, 12-24 GB VRAM, driver 535+ |
| Disk | 40 GB free SSD | 100+ GB free SSD |
| Network | outbound HTTPS | outbound HTTPS + inbound 443 through a reverse proxy |

With less than 16 GB RAM, use the 7B model: `PARORA_MODEL_APP=qwen2.5:7b bash run.sh`.

### Disk use (approximate)

| Item | Size | Required? |
| --- | --- | --- |
| Miniconda + `parora` env (Python 3.12, Streamlit, MDAnalysis, RDKit, ...) | ~3 GB | Yes |
| Ollama + model `qwen2.5:14b` | ~9-10 GB | Yes |
| AmberTools env | ~3-5 GB | Optional |
| PyMOL, DSSP, fpocket, Foldseek envs | ~1-2 GB | Optional |
| Foldseek PDB database | ~4.2 GB (2.2 GB download) | Optional |
| Foldseek AlphaFold/Swiss-Prot database | ~2.4 GB | Optional |
| ESM-2 env (PyTorch + transformers) | ~2-3 GB | Optional |
| ESM-2 checkpoint `facebook/esm2_t33_650M_UR50D` | ~2.6 GB | Optional |
| Runtime data (`structures/`, `prepared/`, `simulations/`, logs) | grows with use | Yes |

The first full run downloads **~15-20 GB** and can take **30-60 minutes**. After
that, a launch spends about 5 seconds on checks. `run.sh` skips any large
optional download when free disk is less than its size + 5 GB.

---

## 3. System prerequisites (install by hand, once)

`run.sh` installs Miniconda, the Python environment, Ollama, the model and all
optional tools by itself. You only need a few base OS packages first:

```bash
sudo apt update
sudo apt install -y git curl ca-certificates bzip2 perl lsof unzip
```

| Package | Why |
| --- | --- |
| `git` | clone the repo |
| `curl` | `run.sh` fails without it; downloads Miniconda and Ollama |
| `bzip2`, `ca-certificates` | Miniconda installer |
| `perl` | provides `shasum`, which `run.sh` uses to see whether `requirements.txt` changed |
| `lsof` | port-in-use check (there is a fallback, but `lsof` is cleaner) |

### GPU (optional, strongly recommended)

```bash
sudo ubuntu-drivers autoinstall      # or: sudo apt install nvidia-driver-535 (or newer)
sudo reboot
nvidia-smi                           # must list the GPU before Ollama is installed
```

Ollama's Linux installer detects the NVIDIA driver and uses CUDA automatically.

### Headless rendering libraries (only if you want PyMOL images)

PyMOL runs without a display on a server. If `render_image` fails with an
OpenGL/EGL error, install:

```bash
sudo apt install -y libgl1 libegl1 libxrender1 libxext6
```

### Service account (recommended)

```bash
sudo useradd -m -s /bin/bash parora
sudo mkdir -p /opt/parora && sudo chown parora:parora /opt/parora
```

Give this account sudo for the first run only. The Ollama installer needs
sudo, and `run.sh` asks for the password at that point. You can also install
Ollama yourself first (step 4.2).

---

## 4. Install step by step

### 4.1 Get the code

```bash
sudo -iu parora
git clone https://github.com/xperthut/PARORA.git /opt/parora
cd /opt/parora
```

### 4.2 (Optional) Install Ollama yourself

`run.sh` does this if Ollama is missing. Doing it by hand lets you set it up
before the first launch:

```bash
curl -fsSL https://ollama.com/install.sh | sh    # installs to /usr/local, creates systemd service "ollama"
systemctl status ollama                          # should be active (running)
curl http://localhost:11434/api/version          # {"version":"..."}
```

Ollama tuning that's useful on a shared server (systemd override):

```bash
sudo systemctl edit ollama
# add:
# [Service]
# Environment="OLLAMA_NUM_PARALLEL=2"      # requests answered at once (2-4 depending on VRAM)
# Environment="OLLAMA_KEEP_ALIVE=30m"
# Environment="OLLAMA_HOST=127.0.0.1:11434" # keep it local; use 0.0.0.0 only for Docker (section 8)
sudo systemctl daemon-reload && sudo systemctl restart ollama
```

### 4.3 Pull the LLM(s)

`run.sh` pulls only the model `config.yaml` names for `app.py`. To pull it
yourself, or to pull the models the other entry points use:

| Model | Used by | Size on disk | RAM/VRAM loaded |
| --- | --- | --- | --- |
| **`qwen2.5:14b`** | `app.py` (default, the S2 benchmark winner: 97.2% eval pass rate) | ~9 GB | ~12 GB |
| `qwen2.5:7b` | `server.py`; fallback for `app.py` on small machines (92.5%) | ~4.7 GB | ~6 GB |
| `llama3.2:latest` | `app_lite.py` | ~2 GB | ~3 GB |

```bash
ollama pull qwen2.5:14b          # required for app.py
# optional:
ollama pull qwen2.5:7b
ollama pull llama3.2
# or all three at once:
bash ollama.sh
ollama list
```

To point `app.py` at another locally pulled model, edit
`protein-viz-agent/config.yaml` (`app: model:`) or set
`PARORA_MODEL_APP=<name>`.

### 4.4 First launch: `run.sh` installs everything else

```bash
cd /opt/parora
bash run.sh --check     # optional dry run: reports what is missing, changes nothing
bash run.sh             # installs what is missing, then starts the app
```

What `run.sh` checks or installs, in order (all without asking):

**Required**: if any of these fails, `run.sh` exits 1 and prints the manual fix:

1. **Platform**: Linux/macOS, `curl`, RAM, free disk, internet.
2. **Miniconda** in `~/miniconda3` (`Miniconda3-latest-Linux-x86_64.sh` or
   `-aarch64`), then `conda init bash`.
3. **Conda env `parora`** from `parora.yml` (Python 3.12 + pip, conda-forge only).
4. **Python packages** from `protein-viz-agent/requirements.txt`, installed
   with pip: `fastapi`, `uvicorn[standard]`, `streamlit`, `watchdog`,
   `ollama`, `pyyaml`, `rcsb-api`, `requests`, `MDAnalysis`, `numpy`,
   `pandas`, `biopython`, `rdkit`, at the exact versions in
   `constraints.txt`. pip runs again only when `requirements.txt` or
   `constraints.txt` changes (stamp: `<env>/.parora_requirements.sha`).
5. **Ollama**: installed with the official script (needs sudo) if missing, and
   started if it isn't running. When no systemd service is running it, the
   script starts `ollama serve` in the background and logs to
   `protein-viz-agent/logs/ollama.log`.
6. **Model**: pulls the `app` model from `config.yaml` (`qwen2.5:14b`).

**Optional**: a failure here never blocks launch, and the affected feature
reports "unavailable" in the app. Every conda env is created with
`--override-channels -c conda-forge`, so a fresh Miniconda needs no Terms of
Service acceptance.

| Tool | Conda env | Enables (app tools) | Env var exported |
| --- | --- | --- | --- |
| AmberTools (`tleap`, `antechamber`, `reduce`, `packmol-memgen`) | `ambertools` | `prepare_structure` hydrogens, membrane building, `setup_amber`, `setup_qm`, `setup_oniom`, `parameterize_ligand` | `PACKMOL_MEMGEN` |
| PyMOL (open-source) | `pymol-render` | `render_image` (ray-traced figures) | `PYMOL_PYTHON` |
| DSSP 4.x (falls back to 3.x if 4.x fails its smoke test) | `dssp` | `describe_fold` computed topology | `DSSP_BIN` |
| fpocket | `fpocket` | `find_pockets` (pockets + druggability) | `FPOCKET_BIN` |
| Foldseek (conda-forge + bioconda) | `foldseek` | `find_structural_neighbors`, `describe_fold` fallback | `FOLDSEEK_BIN` |
| Foldseek PDB database | `protein-viz-agent/foldseek_db/pdb` | local structure search | `FOLDSEEK_DB` |
| Foldseek AlphaFold/Swiss-Prot DB | `protein-viz-agent/foldseek_db/afdb_swissprot` | search for chains with no PDB match | `FOLDSEEK_AFDB` |
| PyTorch + transformers (Python 3.11) | `esm` | `predict_mutation_effect`, stability estimate | `ESM_PYTHON` |
| ESM-2 checkpoint `facebook/esm2_t33_650M_UR50D` | Hugging Face cache (`~/.cache/huggingface`) | same; afterwards it runs offline (`HF_HUB_OFFLINE=1`) | `ESM_MODEL` (override) |

Finally, `run.sh` picks a free port (8501, or the next free one) and runs
`streamlit run app.py --server.headless=true`. Install output goes to
`protein-viz-agent/logs/setup.log`. Runtime logs go to
`protein-viz-agent/logs/parora.log`.

Prefer to be asked before each optional install? Run `bash setup_tools.sh`
(interactive), or `bash setup_tools.sh --yes` / `--check-only`.

### 4.5 Verify

```bash
bash run.sh --check                              # every row should show ✓ (optional rows may be !)
curl -sI http://127.0.0.1:8501 | head -1         # HTTP/1.1 200 OK
tail -f /opt/parora/protein-viz-agent/logs/parora.log
```

From your laptop, tunnel in for a first test before exposing anything:

```bash
ssh -L 8501:127.0.0.1:8501 parora@<server>
# open http://localhost:8501 and try: "load 1CRN and color by secondary structure"
```

---

## 5. Run as a systemd service

`run.sh` ends with `exec streamlit ...`, so it works as a long-running
service. Do the first (installing) run interactively as in 4.4, then:

```ini
# /etc/systemd/system/parora.service
[Unit]
Description=PARORA protein-structure agent (app.py)
After=network-online.target ollama.service
Wants=network-online.target ollama.service

[Service]
User=parora
WorkingDirectory=/opt/parora
Environment=HOME=/home/parora
# Listen on localhost only; the reverse proxy (section 6) publishes it.
Environment=STREAMLIT_SERVER_ADDRESS=127.0.0.1
# Optional overrides:
# Environment=PARORA_MODEL_APP=qwen2.5:7b
# Environment=PARORA_LOG_LEVEL=INFO
# Environment=PARORA_LOG_DIR=/var/log/parora
ExecStart=/bin/bash /opt/parora/run.sh --port 8501
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now parora
journalctl -u parora -f
```

**Important:** without `STREAMLIT_SERVER_ADDRESS=127.0.0.1`, Streamlit listens
on all interfaces. Either set it or block port 8501 in the firewall:

```bash
sudo ufw allow OpenSSH
sudo ufw allow 443/tcp
sudo ufw enable            # 8501 and 11434 stay closed to the outside
```

---

## 6. Publish over HTTPS (nginx)

Streamlit needs WebSocket upgrade headers, or the page loads and then hangs on
"Connecting...".

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
```

```nginx
# /etc/nginx/sites-available/parora
map $http_upgrade $connection_upgrade { default upgrade; '' close; }

server {
    server_name parora.example.edu;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 600s;        # long agent turns (simulation setup, Foldseek)
        client_max_body_size 200m;      # structure uploads
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/parora /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d parora.example.edu
```

PARORA has **no built-in login**, and its session is per browser tab. Put
access control in nginx (`auth_basic`, SSO, or a VPN/IP allow-list). Limiting
users and per-account settings are covered in
`hosting/PARORA Hosting Guide for Meharry SACS.md`, sections 6-7.

---

## 7. Configuration reference

Edit `protein-viz-agent/config.yaml`, or set environment variables (variables
win over the file):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server (can be another machine) |
| `PARORA_MODEL_APP` | `qwen2.5:14b` | model for `app.py` |
| `PARORA_MODEL_SERVER` / `PARORA_MODEL_APP_LITE` | `qwen2.5:7b` / `llama3.2:latest` | other entry points |
| `PARORA_TEMPERATURE` | `0.0` | sampling temperature |
| `PARORA_NUM_CTX` | `16384` | context window (32k scored the same) |
| `PARORA_KEEP_ALIVE` | `30m` | how long Ollama keeps the model loaded |
| `PARORA_THINK` | unset | only for reasoning models (qwen3) |
| `PARORA_TOOL_K` | `10` | tool schemas retrieved per request (0 = all) |
| `PARORA_PARALLEL` | `4` | parallel read-only tool workers (1 = off) |
| `PARORA_CRITIC` | on | `0` disables the self-check pass (saves one model call per reply) |
| `PARORA_CONFIRM` | `auto` | write-confirmation policy: `auto` / `always` / `never` |
| `PARORA_LOG_LEVEL`, `PARORA_LOG_DIR` | INFO, `protein-viz-agent/logs` | logging |
| `PARORA_FEEDBACK_DIR` | `protein-viz-agent/feedback` | 👍/👎 feedback store |
| `PACKMOL_MEMGEN`, `AMBERHOME`, `PYMOL_PYTHON`, `DSSP_BIN`, `FPOCKET_BIN`, `FOLDSEEK_BIN`, `FOLDSEEK_DB`, `FOLDSEEK_AFDB`, `ESM_PYTHON`, `ESM_MODEL` | found by `run.sh` | optional tool locations |

Note: launching `streamlit run app.py` by hand doesn't run `run.sh`'s
discovery, so the app sees fewer optional tools. Always start it through
`run.sh`, or export those variables yourself (for example
`source discover_tools.sh`).

---

## 8. Alternative: Docker

`bash deploy.sh` builds `protein-viz-agent/Dockerfile` (python:3.12-slim + pip
requirements) and runs **`app.py`** on port 8501. The image **does not
include** AmberTools, PyMOL, DSSP, fpocket, Foldseek or ESM-2, so those tools
report "unavailable". Use `run.sh` if you need them.

Linux-specific changes:

1. Install Docker Engine 24+: <https://docs.docker.com/engine/install/ubuntu/>.
2. Ollama runs on the host, so make it reachable from the container. Set
   `OLLAMA_HOST=0.0.0.0:11434` in the ollama systemd override (4.2), and keep
   port 11434 closed in `ufw`.
3. Add `--add-host=host.docker.internal:host-gateway` to the `docker run` line
   in `deploy.sh`. `host.docker.internal` only resolves by itself on macOS.
4. Bind to localhost only: change `-p 8501:8501` to `-p 127.0.0.1:8501:8501`.
5. A new Python module imported by `app.py` needs its own `COPY` line in the
   Dockerfile.

---

## 9. Outbound network access the server needs

| Host | Used for | When |
| --- | --- | --- |
| `repo.anaconda.com`, `conda.anaconda.org` (conda-forge, bioconda), `pypi.org`, `files.pythonhosted.org` | Miniconda, envs, pip packages | install / update |
| `ollama.com`, `registry.ollama.ai` | Ollama installer, model pulls | install / model pull |
| `huggingface.co` | ESM-2 checkpoint | install only |
| Foldseek database mirrors (via `foldseek databases`) | PDB / AFDB databases | install only |
| `files.rcsb.org`, `data.rcsb.org`, `search.rcsb.org` | PDB search and structure download | runtime |
| `rest.uniprot.org` | protein name to accession, function text | runtime |
| `alphafold.ebi.ac.uk` | AlphaFold model when no PDB entry exists | runtime |
| `www.ebi.ac.uk` (PDBe SIFTS) | CATH/SCOP fold classification | runtime |
| `opm-back.cc.lehigh.edu`, `opm-assets.storage.googleapis.com` | membrane orientation (OPM) | runtime |
| `search.foldseek.com` | online Foldseek search, only when there's no local DB and the user agrees | runtime, on consent |

NGL.js is served by PARORA itself (`viewer_component/`), not from a CDN. The
**user's browser** needs no outside host: structures are sent from the server's
own copy. It asks `files.rcsb.org` only if that copy has been deleted.

Behind an HTTP proxy, export `HTTPS_PROXY` / `HTTP_PROXY` for the `parora`
user (and in the systemd units) before running `run.sh`.

---

## 10. Day-to-day operations

```bash
# update
cd /opt/parora && git pull && sudo systemctl restart parora   # run.sh re-syncs pip if requirements.txt changed

# status / logs
bash run.sh --check
tail -f protein-viz-agent/logs/parora.log
less protein-viz-agent/logs/setup.log
journalctl -u ollama -f

# models
ollama list
ollama ps                  # what is loaded and on GPU or CPU
```

Housekeeping: the runtime folders under `protein-viz-agent/` (`structures/`,
`prepared/`, `membranes/`, `simulations/`, `renders/`, `logs/`, `.undo_trash/`,
`feedback/`) are gitignored and grow with use. Clean them now and then.
`.undo_trash/` holds files moved aside by "undo" and is never emptied
automatically.

### Agent quality check (optional, after model or prompt changes)

```bash
~/miniconda3/envs/parora/bin/python evals/run.py              # needs Ollama up; writes evals/reports/<stamp>/
~/miniconda3/envs/parora/bin/python evals/recovery_replay.py  # no model, ~10 s
```

---

## 11. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `run.sh`: "curl not found" | `sudo apt install curl` |
| Ollama install stops at a sudo prompt under systemd | do the first run interactively, or install Ollama by hand (4.2) |
| "Cannot reach the Ollama server" | `systemctl status ollama`; check `OLLAMA_HOST` |
| Model replies very slowly | `ollama ps`: if it says CPU, check `nvidia-smi` and the driver, then reinstall Ollama after the driver; or use `qwen2.5:7b` |
| Out of memory loading the model | `PARORA_MODEL_APP=qwen2.5:7b`, or lower `OLLAMA_NUM_PARALLEL` |
| Page loads, then "Connecting..." forever | nginx is missing the WebSocket `Upgrade`/`Connection` headers |
| Viewer is empty | check the browser console; if `structures/<ID>.pdb` was deleted, load the entry again |
| A tool says "unavailable" | `bash run.sh --check` shows which optional piece is missing; see `logs/setup.log` |
| DSSP crashes | `run.sh` already falls back to `dssp=3`; by hand: `conda install -n dssp --override-channels -c conda-forge "dssp=3"` |
| Optional download skipped | low disk: free space (needs size + 5 GB), then run `bash run.sh` again |
| PyMOL render fails with GL/EGL error | install the headless GL libraries (section 3) |
| Docker container can't reach Ollama | section 8, steps 2-3 |

---

## 12. Meharry CORTEX HPC (EDA)

Reference: <https://meharry.edu/meet-meharry/enterprise-data-and-analytics/accelerate-discovery/hpc-cortex/>

### 12.1 How CORTEX differs from a plain Ubuntu server

What the EDA page says, and what it means for PARORA:

| CORTEX fact (EDA page) | Effect on PARORA |
| --- | --- |
| OS: **SUSE Linux Enterprise for HPC 15-SP4** | no `apt`; `zypper` needs root. Miniconda, conda envs and the Ollama binary all run fine on SLES 15 |
| Shared cluster, normal user accounts | **no sudo**: `run.sh` can't use the official Ollama installer (it calls sudo), and there's no systemd and no nginx. Install Ollama into your own folder (12.4) |
| Clusters: Axon/Ada, Dendron, **Cognos** (CPU), **Synapse** (GPU, AI) | run the LLM on a **Synapse GPU node**. Ada/Midframe compute nodes (64-128 EPYC cores, 512 GB-2 TB RAM) run it CPU-only, which works but is slower |
| Software list includes **MIOpen** (AMD's deep-learning library) | the GPUs may be **AMD (ROCm)**, not NVIDIA. Ollama then also needs its ROCm package (12.4). Check on a GPU node with `rocm-smi` or `nvidia-smi` |
| Scheduler: **SLURM "to be deployed soon"** | the app runs inside a Slurm job (12.5) or, until Slurm is live, on a node EDA assigns you |
| Head node + compute nodes, InfiniBand, shared parallel file system | put everything (~40 GB) on project storage, not a small home quota; compute nodes see the same files |
| Outbound internet from compute nodes: **not stated** | PARORA needs outbound HTTPS **at runtime** (RCSB, UniProt, AlphaFold, PDBe, OPM; section 9). Without it, only cached or uploaded structures work |
| Container support: **not stated** | Docker is almost certainly unavailable. Use the conda path (`run.sh`) |
| Software list includes PyTorch, PyMOL, Rosetta | `run.sh` still builds its own PyMOL and ESM envs. Rosetta isn't needed: PARORA only writes Rosetta input files |

### 12.2 Settle these with EDA first

1. **Account and cluster:** request access ("Request HPC Access" form on the EDA
   page) and ask for a **Synapse GPU** allocation.
2. **GPU details:** vendor and model, VRAM per GPU, and driver (ROCm or CUDA)
   version. `qwen2.5:14b` needs ~12 GB of VRAM; `qwen2.5:7b` needs ~6 GB.
3. **Slurm:** is it live yet? Partition name, GPU request syntax
   (`--gres=gpu:1`?), and maximum job walltime.
4. **Network:** do compute nodes have outbound HTTPS, directly or through a
   proxy (`HTTPS_PROXY`)? The login node needs it for the install as well.
5. **Storage:** a project directory with ≥ 60 GB (40 GB of installs plus room
   for data), and whether it's purged.
6. **Access to the web app:** may users SSH-tunnel to a compute node? Is there
   Open OnDemand, or an internal web/reverse-proxy node?
7. **Shared service:** for a lab- or campus-wide PARORA (not one researcher at a
   time), ask for a **persistent service node or VM** where you have root, or
   EDA runs it. That's the mode B setup in 12.7.
8. Is a **long-running Ollama server** allowed on a GPU node, and on which port?

### 12.3 Two ways to run it

| Mode | Who it's for | Needs EDA help? |
| --- | --- | --- |
| **A. Personal session**: a Slurm job on a GPU node; you reach it through an SSH tunnel | one researcher at a time, testing, demos | no (only an account and storage) |
| **B. Shared service**: always-on, HTTPS, login, many users | lab or department use | yes: a service node or VM (12.7) |

Steps 12.4-12.6 cover **mode A**.

### 12.4 One-time install (no root, on the login node)

Do this on a node that has internet, usually the login/head node. Replace
`/path/to/project` with your EDA project directory.

**1. Base tools.** SLES usually has these already. Check:

```bash
which curl perl bzip2 tar git      # all must resolve; ask EDA for any that is missing
```

**2. Shared environment file.** Every later step and the Slurm job read it.

```bash
export PARORA_ROOT=/path/to/project/parora
mkdir -p $PARORA_ROOT/{ollama,ollama_models,hf_cache}

cat > $PARORA_ROOT/parora.env <<EOF
export PARORA_ROOT=$PARORA_ROOT
export PATH=\$PARORA_ROOT/ollama/bin:\$PATH          # user-space Ollama, found by run.sh
export OLLAMA_MODELS=\$PARORA_ROOT/ollama_models      # model files on project storage, not \$HOME
export HF_HOME=\$PARORA_ROOT/hf_cache                 # ESM-2 checkpoint cache
export STREAMLIT_SERVER_ADDRESS=127.0.0.1           # never listen on the cluster network
export OLLAMA_HOST=http://127.0.0.1:11434           # Slurm job overrides the port per job
# export HTTPS_PROXY=http://proxy.meharry.edu:PORT  # only if EDA says so
EOF
source $PARORA_ROOT/parora.env
```

**3. Code.**

```bash
git clone https://github.com/xperthut/PARORA.git $PARORA_ROOT/PARORA
```

**4. Miniconda on project storage.** `run.sh` only looks for conda in fixed
places such as `~/miniconda3`, so install it on project storage and link it
there:

```bash
curl -fsSL -o /tmp/mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash /tmp/mc.sh -b -p $PARORA_ROOT/miniconda3 && rm /tmp/mc.sh
ln -s $PARORA_ROOT/miniconda3 ~/miniconda3
~/miniconda3/bin/conda init bash
# put conda's own package cache on project storage too
~/miniconda3/bin/conda config --add pkgs_dirs $PARORA_ROOT/miniconda3/pkgs
```

**5. Ollama in user space.** The Linux archive is `.tar.zst`. SLES `tar` may
lack zstd support, so decompress with conda's `zstd`:

```bash
~/miniconda3/bin/conda install -y -n base --override-channels -c conda-forge zstd
curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst \
    | ~/miniconda3/bin/zstd -d | tar x -C $PARORA_ROOT/ollama
# AMD GPUs only (if `rocm-smi` works on the GPU node):
curl -fsSL https://ollama.com/download/ollama-linux-amd64-rocm.tar.zst \
    | ~/miniconda3/bin/zstd -d | tar x -C $PARORA_ROOT/ollama
ollama -v                                       # client works (server not running yet)
```

With `ollama` on `PATH`, `run.sh` never tries the sudo installer. When the
server isn't running, `run.sh` starts `ollama serve` itself.

**6. Model.**

```bash
ollama serve > $PARORA_ROOT/ollama-pull.log 2>&1 &
sleep 5
ollama pull qwen2.5:14b         # ~9 GB into $OLLAMA_MODELS
ollama pull qwen2.5:7b          # optional fallback for smaller GPUs
kill %1                         # don't leave a server running on the login node
```

**7. Everything else.** This runs the full `run.sh` install: the `parora`
env, pip packages, AmberTools, PyMOL, DSSP, fpocket, Foldseek with its PDB and
AlphaFold databases, and ESM-2. Expect 30-60 minutes and ~15-20 GB.

```bash
cd $PARORA_ROOT/PARORA
bash run.sh
# When it prints "Starting PARORA → http://localhost:8501", installation is done.
# Press Ctrl+C: the app itself runs on a compute node, not here (12.5).
bash run.sh --check             # every required row ✓
```

Notes:

- The ESM env gets conda-forge PyTorch, which runs on CPU. The 650M ESM-2
  model is fine on CPU. To use the GPU instead, point `ESM_PYTHON` at a CORTEX
  PyTorch Python that can also `import transformers`.
- If the login node limits CPU time or memory, ask EDA whether to run step 7
  in an interactive job instead (`srun --pty bash`). The node still needs
  internet.

### 12.5 Run it: Slurm job on a GPU node

Save as `$PARORA_ROOT/parora.sbatch`, and adjust the `#SBATCH` lines to what
EDA gives you:

```bash
#!/bin/bash
#SBATCH --job-name=parora
#SBATCH --partition=gpu            # EDA's Synapse/GPU partition name
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=parora-%j.log

source /path/to/project/parora/parora.env

# Per-job ports, so two users on one node don't collide.
APP_PORT=$(( 8501 + SLURM_JOB_ID % 400 ))
OLLAMA_PORT=$(( 11500 + SLURM_JOB_ID % 400 ))
export OLLAMA_HOST=http://127.0.0.1:$OLLAMA_PORT

ollama serve > $PARORA_ROOT/ollama-$SLURM_JOB_ID.log 2>&1 &
for i in $(seq 1 60); do curl -s -o /dev/null $OLLAMA_HOST/api/version && break; sleep 1; done

echo "PARORA on $(hostname), port $APP_PORT"
echo "Tunnel from your laptop:"
echo "  ssh -L 8501:127.0.0.1:$APP_PORT -J $USER@<cortex-login> $USER@$(hostname)"
echo "then open http://localhost:8501"

cd $PARORA_ROOT/PARORA
exec bash run.sh --port $APP_PORT
```

```bash
sbatch $PARORA_ROOT/parora.sbatch
tail -f parora-<jobid>.log          # shows the node, the port and the tunnel command
ollama ps                           # on the node: model should be on GPU, not CPU
scancel <jobid>                     # stop
```

- **Tunnel:** the `-J` (jump-host) form needs SSH into compute nodes during a
  job. Most Slurm sites allow that. If CORTEX doesn't, ask EDA for its
  approved way to reach a job port, such as Open OnDemand.
- **Don't bind to the cluster network** (`0.0.0.0`) to make tunnelling
  easier. PARORA has no login, so anyone on the cluster could use your
  session and write files as you.
- **Before Slurm is live:** run the same commands, from the `source` line
  down, inside `tmux` on whichever node EDA assigns.
- **CPU-only nodes:** drop `--gres`, raise `--cpus-per-task` (e.g. 64), and
  expect slower answers. Use `PARORA_MODEL_APP=qwen2.5:7b` if it's too slow.
- **Walltime:** the session ends when the job does. Working files stay under
  `$PARORA_ROOT/PARORA/protein-viz-agent/` (`structures/`, `simulations/`, ...),
  but the chat session doesn't.

### 12.6 No internet on compute nodes?

`run.sh` only warns about this. The app starts, but anything that fetches
data fails at runtime: PDB search and download, UniProt lookup, AlphaFold,
CATH/SCOP, OPM membranes, and online Foldseek. Local Foldseek, fpocket, ESM-2,
DSSP, AmberTools and PyMOL still work offline. Options, best first:

1. EDA provides an HTTPS proxy: set `HTTPS_PROXY` / `HTTP_PROXY` in `parora.env`.
2. Pre-fetch the structures you need on the login node into
   `protein-viz-agent/structures/` (the app reads that cache first), or upload
   files in the app.

### 12.7 Mode B: shared service (needs EDA)

A multi-user, always-on PARORA doesn't fit batch jobs that walltimes end.
Ask EDA for one of these:

1. **A persistent service node or VM with root**, ideally with a GPU. Follow
   sections 3-6 of this guide, using `sudo zypper install curl git bzip2 perl
   lsof unzip` in place of `apt` if it runs SLES, or Ubuntu as written. Use
   systemd plus nginx with HTTPS and login (section 6 and the Meharry hosting
   guide).
2. **Split setup:** a long-running Ollama on a Synapse GPU node, and the app
   on a small web VM, with `OLLAMA_HOST=http://<gpu-node>:<port>` in the app's
   environment. Ollama has no authentication of its own, so EDA must
   firewall that port so only the web VM can reach it.

In both cases, set `OLLAMA_NUM_PARALLEL` to the number of users you expect at
once (2-4 per 24 GB GPU with `qwen2.5:14b`).
