<img src="./img/banner.svg">

---

# NPC Detection Pipeline

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache2.0-green)](LICENSE)

Nasopharyngeal carcinoma (NPC) is endemic in Southeast Asia, and more than 95% of incidences are WHO Type III undifferentiated NPC, which has an excellent treatment outcome and survival prognosis if detected early. However, early NPC is very difficult to detect, often asymptomatic or causing only non-specific symptoms. Recently, Epstein-Barr Virus (EBV) blood testing on plasma DNA has shown great promise, with high sensitivity and specificity and improved pickup of early NPC (early:advanced roughly 7:3). One current limitation is PPV, where roughly 1 in 5 patients with positive results has NPC (1). With more early tumours identified through EBV blood testing, it is crucial to localise them accurately. In this regard, MRI has demonstrated better sensitivity than endoscopy (2-4).

---

## Pipeline overview

| Step | What it does | Output |
|---|---|---|
| **1.&nbsp;Normalize** | Nyul intensity normalisation + Huang tissue-mask generation (use brain mask for optimal normalisation instead) | `NyulNormalizer/` + `HuangThresholding/` |
| **2.&nbsp;Localize** | Coarse → grow → fine NPC tumour segmentation (UNetLocTexHistDeeper) | segmentation `.nii.gz` masks |
| **3.&nbsp;Discriminate** | rAIdiologist CNN+Transformer scores malignancy; generates self-attention playback maps | `results.csv` + `SelfAttention/` |
| **4.&nbsp;Batch** | UI-parity batch processing (DICOM/NIfTI/Zip/Folder) + mandatory PNG attention playback export + resumable processing | `results.csv` + `attention_grid.png` |

Each step is independently callable, or you can run the full pipeline in one command.

---

## Key features

* **Flexible framework** - compatible with hyperparameter tuning (powered by Guild AI), model swapping, various input formats, and augmentation (powered by [torchio](https://torchio.org/))
* **Full-stack end-to-end** - once trained, the pipeline can be applied end-to-end from DICOM to localisation and discrimination results
* **Interpretability enhancement** - the discrimination module writes self-attention weights that serve as an interpretability heatmap
* **Interactive screening & PACS heatmap viewer** - dark-first Streamlit clinical UI with client-memory lazy slice scrubbing, window/level (W/L), attention overlays, and clinical PDF report export

---

## Quick Start

### Inference

**Full end-to-end pipeline** (DICOM or NIfTI input; supports `--dual-crop / --no-dual-crop` and `--lr-merge / --no-lr-merge`, both default `False`):

```bash
python cli_inference.py pipeline /path/to/input /path/to/output \
    --rai-checkpoint models_weights/rAIdiologist_B01.pt
```

**Run steps individually:**

```bash
# 1. Normalize raw NIfTI images (or DICOM series)
python cli_inference.py normalize /data/raw_nii /data/normalized \
    --models-dir models_weights/

# 2. Localize the tumour
python cli_inference.py localize /data/normalized/NyulNormalizer /data/segmentation \
    --probmap-dir /data/normalized/HuangThresholding \
    --id-list 1000,1001

# 3. Score malignancy + generate playback maps
python cli_inference.py discriminate \
    /data/normalized/NyulNormalizer \
    /data/segmentation \
    /data/results \
    --checkpoint models_weights/rAIdiologist_B01.pt \
    --dual-crop
```

**Batch processing (UI parity):**

```bash
# Process multiple NIfTI files with mandatory PNG attention playback
npc-screen batch --checkpoint models_weights/rAIdiologist_B01.pt \
    --models-dir models_weights/ \
    --skip-normalization *.nii.gz

# Process a folder of DICOM series
npc-screen batch --checkpoint models_weights/rAIdiologist_B01.pt \
    --models-dir models_weights/ \
    /path/to/dicom_folder
```

**Resume an interrupted run:**

```bash
npc-screen batch --checkpoint models_weights/rAIdiologist_B01.pt \
    --models-dir models_weights/ \
    --resume \
    /path/to/dicom_folder
```

The `batch` command supports:
- Auto-detection of NIfTI, DICOM, folders, and `.zip` archives.
- Mandatory self-attention playback export as `.png` (montage + individual slices).
- Tumour segmentation mask export as `.nii.gz` on the original input grid.
- Formatted summary table on stdout and detailed `results.csv`.
- `--dual-crop / --no-dual-crop` support (default: `--no-dual-crop`).
- `--lr-merge / --no-lr-merge` patient left-right mirror merge (symmetric TTA; default: `--no-lr-merge`; works with both Original and D1 `--dual-crop`).
- Multi-series DICOM options (`--all-series`, `--series-uid`, `--include-non-t2w-fs`).
- Content-addressable preprocessing cache (`--no-cache`, `--clear-cache`).
- `--resume` flag to skip already-completed cases (atomic writes ensure integrity).

> **Note on `--debug`:** `--debug` is supported on `normalize` (first 3 cases), `localize` (first 2 cases), and `pipeline` (first 3 cases) for a quick sanity check; it does **not** apply to `discriminate` or `batch`.

**Output layout:**

`pipeline` / `discriminate` output:
```
output/
├── segmentation/          # Post-processed NPC tumour masks (.nii.gz)
├── discrimination/
│   ├── results.csv        # Per-case malignancy probability
│   └── SelfAttention/     # Transformer attention maps (.nii.gz, 20 heads)
└── pipeline.log
```

`batch` command output:
```
npc_batch_output/          # Default output for 'batch' command
├── results.csv            # Summary of all cases
└── <case_stem>/
    ├── segmentation.nii.gz   # Original-grid mask
    ├── attention_grid.png    # Montage of attention slices
    └── attention/            # Individual slice PNGs
```

### `batch` Command Reference

#### Options
| Option | Description |
|---|---|
| `--checkpoint` | **Required.** rAIdiologist `.pt` model weights. |
| `--models-dir` | Directory with `Normalization-T2w-fs/` and `checkpoints/NPC_segment_T2WFS_v1.0.pt`. Required unless both `--skip-normalization` and `--skip-localization` are set. |
| `-o, --output-dir` | Output directory (default: `npc_batch_output`). |
| `--resume` | Inspect `results.csv` and output folder to skip completed cases. |
| `--skip-normalization` | NIfTI only: inputs are already Nyul-normalised (DICOM is always converted and normalised). |
| `--skip-localization` | Skip tumour segmentation; centre-crop instead (no mask, no contour). |
| `--dual-crop / --no-dual-crop` | Enhanced D1 Approach 1a attention: locked unshifted `(0,0)` score + 2-pass `±16 px` replicate-padded Exact-RF heatmap (replaces legacy Concat dual-crop; default: `--no-dual-crop`). |
| `--lr-merge / --no-lr-merge` | Patient left-right mirror merge (symmetric TTA): averages original & mirrored logits and merges flip-aligned attention maps. Works with both Original and D1 `--dual-crop` (default: `--no-lr-merge`). |
| `--device` | Inference device: `auto`, `cpu`, `cuda`, or `mps` (default: `auto`). |
| `--all-series` | Score every T2w-fs series of each DICOM input as its own case. |
| `--series-uid` | Score only this `SeriesInstanceUID` in each DICOM input (mutually exclusive with `--all-series`). |
| `--include-non-t2w-fs` | With `--all-series`: also score non-T2w-fs series (with a warning). |
| `--contour / --no-contour` | Draw the tumour contour on attention PNGs when localisation ran (default: `--contour`). |
| `--attention-reduce` | How attention layers are combined for PNGs: `mean` or `max` (default: `mean`). |
| `--no-cache` | Bypass the preprocessing/result caches (no read, no write). |
| `--clear-cache` | Clear the preprocessing cache (`~/.cache/npc-pipeline/preprocess`) before running. |

#### Exit Codes
| Code | Meaning |
|---|---|
| 0 | All cases processed successfully (or skipped if intended). |
| 1 | One or more cases failed (all completed outputs and `results.csv` still written). |
| 2 | Invalid CLI usage / validation error. |
| 3 | Fatal error (e.g. missing model weights or dependencies). |

#### `results.csv` Columns
The 20-column CSV schema is:
- `case`, `stem`, `input`: Case identification, sanitised output stem, and input path(s).
- `status`: `ok`, `failed`, or `skipped`.
- `score`, `prediction`, `decision_threshold`: Malignancy probability, binary label, and classification threshold.
- `input_kind`, `normalized`, `localized`, `dual_crop`, `lr_merge`: Detected input kind and processing flags.
- `device`, `elapsed_s`, `input_hash`: Compute device, runtime in seconds, and SHA-256 content hash.
- `segmentation_path`, `attention_grid_path`, `attention_slices_dir`: Relative output paths for mask and PNG attention artefacts.
- `warnings`, `error`: Diagnostics and per-case warning/error messages.

#### Reading the self-attention map

In the `SelfAttention` folder, you will find the resampled input ROI with a suffix of `_image` and the transformer self-attention heatmap with a suffix of `_pb_pred` (one `.nii.gz` per case). You can read it directly by loading them in any `.nii.gz` reading software such as [ITK-Snap](https://www.itksnap.org/) by loading the image first and the playback self-attention as 'Additional Image', selecting it as overlay.

![reading_pb](./img/read_pb.gif)

---

### Interactive Screening UI & PACS Heatmap Viewer

Three interactive front-ends cover clinical screening, quick scoring, and offline NIfTI inspection (see [`ui/README_UI.md`](ui/README_UI.md) for the complete UI guide):

```bash
# 1. Clinical Screening & PACS Viewer (recommended)
cd ui && streamlit run app_streamlit.py      # http://localhost:8501

# 2. Lightweight Quick-Score UI (Gradio)
cd ui && python app_gradio.py                # http://127.0.0.1:7860

# 3. Offline Results Viewer (inspect saved discriminate/pipeline outputs)
cd discrimination_module/ui && uv sync && uv run viewer-trans
```

#### Walkthrough (Example: Case 1227)

1. **Upload or pull a study**: Choose **Files** (NIfTI `.nii`/`.nii.gz`, DICOM series, or `.zip`), **Folder**, or **PACS** (Orthanc / DIMSE / DICOMweb with automatic DIXON Water extraction and axial T2w-fs tag ranking). Expand **Advanced** to toggle tumour localisation, **Enhanced attention — D1 (`±16 px` Exact-RF)**, or **L↔R mirror merge (symmetric TTA)**.

   ![NPC Detection Pipeline web UI landing and case upload](img/ui-landing.png)

2. **Review malignancy score & interactive PACS heatmap (Case 1227)**: Once inference completes, the result banner reports malignancy probability against the 50% threshold (with a 40–60% borderline band), lesion volume, runtime, and one-click exports (**Segmentation NIfTI** and **2-page Clinical PDF Report**). Below it, the client-memory **PACS Self-Attention Viewer** renders axial MRI slices and self-attention overlays side-by-side (or overlaid / all-slices grid) at 60 FPS with mouse-wheel slice scrubbing, 16-bit Window/Level drag controls, peak-tumour / peak-attention jump buttons, and cine playback.

   ![Case 1227 screening result and side-by-side PACS self-attention viewer](img/ui-case-1227-viewer.png)

3. **Inspect attention layers, colormaps & resolution grid**: Expand **Attention Display Option** (or press `M`) to switch between **Mean / Max / per-layer Head**, change perceptual colormaps (**Turbo / Inferno / JET**), adjust threshold and opacity, or overlay the **self-attention resolution grid** reflecting the active inference mode (`8×8` standard vs `10×10` `D1 ±16 px` Exact-RF).

   ![Case 1227 self-attention viewer with Attention Display Option and 10x10 resolution grid](img/ui-case-1227-grid.png)

4. **Built-in illustrated documentation (`Docs`)**: Click **Docs** in the header (or open `?page=docs`) at any time to browse the offline visual guide explaining preprocessing, localisation, Transformer decision derivation, self-attention construction, and L↔R mirror merge—without losing loaded case results.

   ![Built-in illustrated Docs page showing end-to-end pipeline overview](img/ui-docs-overview.png)

---

## PACS Integration (Orthanc / DIMSE / DICOMweb)

The pipeline supports pulling MRI studies from a PACS (Orthanc, hospital DIMSE, or DICOMweb), running NPC screening locally, and optionally writing back research results as DICOM artifacts.

### PACS Dependencies

Install PACS networking and clinical PDF reporting dependencies with:

```bash
# Core PACS support: pydicom, pynetdicom (DIMSE C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE), requests (DICOMweb/REST)
pip install -e ".[pacs,report]"

# Optional: add highdicom for highdicom-backed DICOM-SEG encoding (pure-pydicom fallback is built in)
pip install -e ".[pacs-full,report]"

# Full interactive UI + PACS + PDF stack
pip install -e ".[ui,pacs,report]"
```

### Configuration

Copy [`pacs.example.yaml`](pacs.example.yaml) to `~/.config/npc-pipeline/pacs.yaml` (or a git-ignored `pacs.local.yaml`) and supply credentials via environment variables (`env:NPC_PACS_USERNAME`, `env:NPC_PACS_PASSWORD`, `env:NPC_PACS_TOKEN`) or `NPC_PACS_*` overrides (`NPC_PACS_PROFILE`, `NPC_PACS_HOST`, `NPC_PACS_PORT`, `NPC_PACS_AE_TITLE`, `NPC_PACS_ALLOW_PUSH`). Never commit real PACS hostnames, IPs, or credentials.

### CLI Commands

```bash
# Verify connectivity to the configured PACS profile
npc-screen pacs echo

# Search studies/series by PatientID, StudyDate, or Modality (omit --modality or pass "" on large Orthanc DBs)
npc-screen pacs search --patient-id 123456 --modality MR

# Pull a study/series into an ephemeral directory and run screening
npc-screen pacs pull 1.2.840... --screen --checkpoint models_weights/rAIdiologist_B01.pt

# Start a local C-STORE SCP listener for auto-routing studies
npc-screen pacs listen --port 11112 --checkpoint models_weights/rAIdiologist_B01.pt
```

### Explicit Opt-In Write-Back (`--push`)

Write-back is **disabled by default** (`allow_push: false`). When explicitly enabled in config and requested with `--push`, `pacs/dicom_export.py` generates three study-linked research artifacts prefixed with `AI NPC Research` and marked research-use-only:
- **Encapsulated PDF** (`1.2.840.10008.5.1.4.1.1.104.1`): Clinical screening summary report.
- **Secondary Capture Series** (`1.2.840.10008.5.1.4.1.1.7`): Axial RGB self-attention heatmap slices with optional tumour contour.
- **DICOM-SEG** (`1.2.840.10008.5.1.4.1.1.66.4`): Binary tumour segmentation mask aligned to the source slice stack.

### Ephemeral Storage & PHI Redaction

Pulled DICOM studies are staged in temporary directories and cleaned up after inference when ephemeral mode is enabled, and patient identifiers (name, ID, birth date) are redacted from pipeline logs (`redact_phi_logs: true`).

### Local Orthanc Dev Sandbox

For offline PACS testing without touching a live hospital archive, launch the local Orthanc container (DIMSE `:4242` and HTTP/DICOMweb `:8042`):

```bash
docker compose -f docker-compose.pacs-dev.yml up -d
```

---

### Training your own model

Training is managed by [Guild AI](https://guild.ai/). All commands below should be run from the respective module directory.

#### Localisation model

```bash
cd localisation_module
guild run localisation:train
guild run localisation:validation   # evaluate on test split
```

See [`localisation_module/README.md`](localisation_module/README.md) for data setup, flags, and cross-validation details.

#### Discrimination model (two-stage)

```bash
cd discrimination_module

# Stage 1 — pretrain the CNN backbone as a binary classifier
guild run rAIdiologist:pretrain

# Stage 2 — train the full CNN + Transformer pipeline
guild run rAIdiologist:train

# Evaluate on test split
guild run rAIdiologist:validation
```

See [`discrimination_module/README.md`](discrimination_module/README.md) for training modes, flags, and the two-stage schedule.

---

## Docker

A multi-stage lowercase [`Dockerfile`](Dockerfile) is provided with three build targets:

| Target | Base image | Extras | Default entrypoint / command |
|---|---|---|---|
| `runtime-cli` | `python:3.10-slim-bookworm` | `.[pacs,report]` | `npc-screen --help` (headless CLI + PACS, non-root `appuser`) |
| `runtime-ui` | `python:3.10-slim-bookworm` | `.[ui,pacs,report]` | `streamlit run ui/app_streamlit.py --server.address=0.0.0.0 --server.port=8501` |
| `train-gpu` | `nvidia/cuda:11.8.0-runtime-ubuntu22.04` | `.[train,report]` | `bash` (CUDA 11.8 training environment) |

### Build

```bash
# Headless CLI image
docker build --target runtime-cli -t npc-pipeline:cli .

# Streamlit UI + PDF reporting image
docker build --target runtime-ui -t npc-pipeline:ui .

# CUDA 11.8 training image
docker build --target train-gpu -t npc-pipeline:train .
```

### Run

```bash
# Batch CLI screening
docker run --rm \
  -v /host/data:/data \
  -v /host/models_weights:/app/models_weights \
  npc-pipeline:cli batch \
    --checkpoint /app/models_weights/rAIdiologist_B01.pt \
    --models-dir /app/models_weights \
    -o /data/output \
    /data/dicom_folder

# Interactive Streamlit PACS UI
docker run --rm -p 8501:8501 \
  -e NPC_UPLOAD_ROOT=/data \
  -v /host/data:/data \
  -v /host/models_weights:/app/models_weights \
  npc-pipeline:ui

# GPU training container (Guild AI runs persisted to /guild-home)
docker run --gpus all -it \
  -e GUILD_HOME=/guild-home \
  -v /host/guild-home:/guild-home \
  -v /host/data:/data \
  -v /host/models_weights:/app/models_weights \
  npc-pipeline:train
```

---

## Installation

```bash
# Clone and install in editable mode
git clone <repo-url>
cd npc_detection_pipeline
pip install -e .

# Optional extras:
#   pip install -e ".[report]"      # Clinical PDF report generation (reportlab)
#   pip install -e ".[ui,report]"   # Streamlit/Gradio UIs + PDF reporting
#   pip install -e ".[pacs]"        # PACS DIMSE / DICOMweb integration
#   pip install -e ".[pacs-full]"   # PACS + highdicom DICOM-SEG support
#   pip install -e ".[dev]"         # pytest, pytest-cov, ruff, black
```

> **Note:** The `pytorch_med_imaging` (PMI) framework is a required local dependency for full model inference and training and must be installed separately from its own repository:
> ```bash
> pip install -e /path/to/pytorch_med_imaging
> ```

Python >= 3.9 and PyTorch >= 2.0 are recommended. A CUDA-capable GPU is required for training; inference also runs on CPU or Apple Silicon (MPS).

---

## Testing & Development

Install development tools and run the test suite and linters locally:

```bash
pip install -e ".[dev]"

# Run unit, CLI, UI helper, and PDF report tests
pytest -v

# Filter by marker (unit, report, torch, gpu, private_data)
pytest -m unit -v

# Lint and formatting checks (configured in pyproject.toml)
ruff check .
black --check .
```

GitHub Actions CI (`.github/workflows/ci.yml`) runs `ruff check .`, `pytest -v` across Python 3.10 and 3.11, and a wheel build + import/CLI smoke test on every push and pull request.

---

## Model weights

Pre-trained weights are **not bundled** in this repository. See [`models_weights/instructions-to-obtain-model-weights.md`](models_weights/instructions-to-obtain-model-weights.md) for download instructions. Place the downloaded files under `models_weights/` following the layout described there.

---

## Repository layout

```
npc_detection_pipeline/
├── cli_inference.py                          # Main CLI entry point (npc-screen)
├── inference_api.py                          # Shared screening API & caching
├── attention_render.py                       # PNG attention playback & contour rendering
├── data_preparation.py                       # Batch preprocessing helpers
├── Dockerfile                                # Multi-stage CLI / UI / GPU training image
├── docker-compose.pacs-dev.yml               # Local Orthanc PACS dev sandbox (DIMSE + DICOMweb)
├── pacs.example.yaml                         # Sanitized example PACS configuration template
├── pyproject.toml                            # Package metadata, extras, pytest/ruff/black config
├── requirements.txt                          # Core dependencies
├── .github/
│   └── workflows/
│       └── ci.yml                            # GitHub Actions CI (lint, test, package-smoke)
├── pacs/                                     # PACS connectivity, PHI redaction & DICOM export
│   ├── dixon.py                              # Multi-contrast DIXON Water extraction
│   ├── series_ranking.py                     # DICOM tag-based axial T2w-fs series scoring
│   └── dicom_export.py                       # Encapsulated PDF, SC heatmap & DICOM-SEG builders
├── ui/                                       # Web UIs & PACS viewer
│   ├── app_streamlit.py                      # Clinical Streamlit screening & PACS viewer
│   ├── docs_page.py                          # Built-in offline illustrated Docs ("How it works") page
│   ├── app_gradio.py                         # Quick-score Gradio interface
│   ├── pacs_series_server.py                 # Client-memory PACS series slice server
│   ├── pacs_viewer/                          # Custom interactive PACS heatmap viewer component
│   ├── assets/docs/                          # De-identified offline documentation figures
│   ├── README_UI.md                          # Detailed UI documentation
│   └── .streamlit/config.toml                # Dark-first PACS theme
├── utils/
│   ├── report_gen.py                         # Clinical PDF report generator
│   └── assets/                               # Bundled report logo & branding assets
├── tests/                                    # Automated test suite
│   ├── test_batch_cli.py
│   ├── test_inference_api_unit.py
│   ├── test_pacs_export.py
│   ├── test_pacs_series_server.py
│   ├── test_report_gen.py
│   └── test_ui_helpers.py
├── models_weights/                           # NDA-gated model weights (not bundled)
│   └── instructions-to-obtain-model-weights.md
├── img/                                      # Documentation images & GIFs
├── localisation_module/                      # Segmentation sub-project
│   ├── README.md
│   └── loctexthist/
└── discrimination_module/                    # rAIdiologist sub-project
    ├── README.md
    ├── rAIdiologist/
    └── ui/
        └── results_viewer/                   # Offline NIfTI results & attention viewer
```

---

## Citation

If you use this pipeline in your research, please consider citing the manuscript (TBD).

---

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.

## Reference

1. Chan, K. C. A. et al. Analysis of Plasma Epstein–Barr Virus DNA to Screen for Nasopharyngeal Cancer. N Engl J Med 377, 513–522 (2017).
2. King, A. D. et al. Early Detection of Cancer: Evaluation of MR Imaging Grading Systems in Patients with Suspected Nasopharyngeal Carcinoma. AJNR Am J Neuroradiol 41, 515–521 (2020).
3. King, A. D. et al. Complementary roles of MRI and endoscopic examination in the early detection of nasopharyngeal carcinoma. Annals of Oncology 30, 977–982 (2019).
4. King, A. D. et al. Early detection of nasopharyngeal carcinoma: performance of a short contrast-free screening magnetic resonance imaging. JNCI: Journal of the National Cancer Institute 116, 665–672 (2024).
