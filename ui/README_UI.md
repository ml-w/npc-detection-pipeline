# Inference UIs (Gradio + Streamlit)

Two front-ends over one shared module, `inference_api.py`.

| App | What it shows |
|-----|---------------|
| `app_gradio.py` | Quick score UI: upload -> malignancy probability (`%`), decision, and runtime/warnings |
| `app_streamlit.py` | Clinical-style PACS viewer (dark-first default with Light toggle, no sidebar): inline normalisation controls, batch KPIs + clickable summary table + CSV export, enriched result card (lesion volume in cm³, DICOM metadata, 40–60% borderline zone cue), lazy NIfTI/PDF/ZIP exports, an illustrated offline Documentation ("How it works") page (`ui/docs_page.py`), and a 60 fps client-memory PACS volume & attention viewer (`ui/pacs_viewer/`). Run from `ui/` so `.streamlit/config.toml` is used |

Input is auto-detected: one or more NIfTI files (each file is one case), or a DICOM series (files, folder or `.zip`).
DICOM is always converted and Nyul-normalised (shown as a read-only badge once detected). For NIfTI, the inline
**NIfTI intensity normalisation** checkbox decides (unticked = the file is assumed already normalised). The shared
inference logic lives in `inference_api.py` at the repository root.

## Input sources

* **Files** - pick one or more files (or a `.zip`).
* **Folder** - upload a whole folder (Streamlit: `st.file_uploader(accept_multiple_files="directory")`;
  Gradio: `gr.File(file_count="directory")`). Sub-folders are walked recursively. Folder upload in Streamlit
  requires **Streamlit >= 1.49.0**; older versions (e.g. 1.48.x) show a warning and fall back to the multi-file
  selector in "Folder" mode: select all the files of the case manually, and they are treated as the folder content.
* **Server path** (Streamlit only) - read a folder or file that already lives on the server, without uploading it.
  Hidden unless the environment variable **`NPC_UPLOAD_ROOT`** is set; the path (and every file found in it, after
  symlinks are resolved) must lie inside that directory and contain no control characters, otherwise it is rejected.
  `NPC_UPLOAD_ROOT=/data/cases streamlit run app_streamlit.py`
* **PACS** (Streamlit only, shown when the `pacs` package is available) - query studies and pull T2w-fs DICOM series
  from a configured PACS server (Orthanc / DIMSE / DICOMweb / built-in Mock PACS demo) into ephemeral session storage.

DICOM files are recognised by the `DICM` marker at byte 128, whatever their name (PACS exports often use UID-based
names with no `.dcm` suffix); `.dcm` / `.ima` files are accepted by extension. After an upload or server path is read,
the Streamlit page shows what was detected (e.g. "Detected: 120 DICOM files in 2 series"); clearing uploads or starting
a new run clears previous results so stale patient outputs never stay visible.

## Theme & Utility Bar

* **Dark-first PACS theme** - `ui/.streamlit/config.toml` sets `base = "dark"` (`#11141B` background, `#171B24`
  surfaces, `#EEF0F6` primary text, `#6C5EC2` accent) for reading-room contrast and native widget styling.
* **Docs ("How it works")** - located in the top-right utility bar next to the theme toggle (also directly reachable via `?page=docs`). Opens the 5-section offline illustrated guide (`ui/docs_page.py`) with theme-aware SVG diagrams explaining the end-to-end pipeline, Nyul/spatial normalisation, 3-stage localisation, `rAIdiologist` Transformer decision derivation, visual self-attention construction anchored to the Transformer block, and the optional L↔R Mirror Merge enhancement with a de-identified asymmetrical NPC case showcase (`ui/assets/docs/lr_asym_*.png`). Switching to Docs and back preserves any loaded case results.
* **Light / Dark toggle** - located in the top-right utility bar (persists across reloads via `?theme=light`).
* **Clear caches** - located next to the theme toggle as a confirmation popover (`Clear caches` -> `Confirm clear`).
  Clears Streamlit caches, in-memory model/inference/hash/PACS series caches, the disk preprocessing cache, active upload/scan
  state, and leftover `npc_*` temp directories.

## PACS Client-Memory Heatmap Viewer (`ui/pacs_viewer/`)

The Streamlit self-attention viewer uses a self-contained HTML5 Canvas2D component (`ui/pacs_viewer/index.html` + `ui/pacs_viewer/__init__.py`) backed by `pacs_series_server.py`:

* **Lazy on-demand loading & client RAM cache** - Registers the volume (`16-bit` MRI, attention modes/heads, binary tumour mask) as individually addressable axial slices over same-origin Streamlit `/media/` endpoints. Opening a case loads the initial slice immediately and prefetches neighboring slices outward in idle time (max 2 concurrent fetches). Attention layers (`Mean`, `Max`, or individual `Head k`) are fetched lazily on demand when selected and kept in client browser memory (`Map`) for instant toggle-back.
* **Strict memory disposal** - Switching cases, unloading/reloading the tab (`beforeunload` / `pagehide`), or clicking **Clear caches -> Confirm clear** aborts in-flight requests and releases cached slice buffers immediately.
* **Zero-rerun 60 fps Canvas2D compositing** - Slice scrubbing, 16-bit Window/Level adjustment (presets + direct canvas click-drag: horizontal = width, vertical = level, double-click = reset), colormaps (**Turbo**, **Inferno**, **JET**), dual thresholds, opacity, tumour contour colour/thickness (`Cyan` / `White` / `Yellow`, `1–3 px`), **Side-by-Side** / **Overlay** / clickable **Grid (All)** views, and **Cine** playback (`4` / `8` / `12 fps`) all run locally in the browser with zero Python server reruns.
* **Controls & shortcuts** - Attention display settings live inside the collapsed-by-default **Attention Display Option** drawer (keeping the active mode badge visible while collapsed and the overlay enabled on the canvas; the legacy fallback viewer uses a matching collapsed **Attention Display Option** expander). Mouse wheel over the viewport steps slices ±1; integrated cache/tumour tick strip lets you jump directly to any slice. When focused: `←`/`→` or `↑`/`↓` (slice), `Space` (cine play/pause), `A` (toggle attention), `S` (toggle tumour contour), `G` (cycle view mode), `T` (peak tumour slice), `P` (peak attention slice), `R` (reset W/L).
* **100% offline hospital compliance** - `ui/pacs_viewer/index.html` is pure vanilla HTML, CSS, and ES6 JavaScript with zero external CDN requests, designed for air-gapped clinical intranets.

## Setup (dedicated venv; the repo's own requirements are untouched)

```bash
cd ui
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # base UI + PDF report + PACS (pydicom, pynetdicom, requests, reportlab)
# real inference additionally: pip install -r requirements-real.txt  (adds the real-inference dependencies; + build pytorch_med_imaging, see file)
```

Or install from the repository root with optional extras: `pip install -e ".[ui,pacs,report]"` (add `highdicom` via `.[ui,pacs-full,report]` for `highdicom`-backed DICOM-SEG encoding; pure-`pydicom` DICOM-SEG fallback works without it).

## Run

```bash
python app_gradio.py                       # http://127.0.0.1:7860
streamlit run app_streamlit.py             # http://localhost:8501
```

Weights: the real model needs `models_weights/rAIdiologist_B01.pt` (distributed under NDA), or pass `checkpoint=`.
Real mode is verified on the example cases: CLI, `inference_api`, Gradio and Streamlit give the same score.

## DICOM series selection and exports

**Series selection.** When an upload contains more than one DICOM series, the Streamlit case card shows a
*DICOM series* selectbox listing each series by description and file count, sorted best-first using DICOM tag-based
T2w-fs ranking (`★ [score] ... (Recommended)` for top candidates, `[score] ... (Possible)` for borderline matches,
and `[score] ...` for unlikely sequences), with a **Match reasons** caption immediately beneath the selected series.
Coronal/sagittal and post-contrast (`+C`/Gd) sequences are hidden by default via **Hide Coronal/Sagittal & Post-Contrast**
(untick to reveal all sequences). Legacy unranked objects fall back to the "(T2w-fs)" suffix; if no series matches, an
explicit warning is shown and the first series is selected for review. Single-series uploads need no choice and show no
selectbox.

**Scoring all series.** Streamlit's *Score all T2w-fs series* option (and `run_inference_batch(..., all_series=True)`
used by the Gradio app) scores each T2w-fs series as its own case, staging only that series' files. The model is
trained on T2w-fs images, so other sequences are skipped (reported as "Skipped" rows) unless
`include_non_t2w_fs=True` / *Also score series not identified as T2w-fs* is set; those results carry a warning.

**Lazy / on-demand exports (NIfTI, PDF, ZIP).** Exports are prepared on demand rather than computed eagerly on every
case switch:
* *Prepare segmentation (NIfTI)* -> *Download segmentation (NIfTI)* (`<case_id>_segmentation.nii.gz`, shown only when
  `InferenceResult.segmentation_image` is set). `export_segmentation()` writes the tumour mask on the original input
  voxel grid.
* *Generate report (PDF)* -> *Download Report (PDF)* (`<case_id>_report.pdf`, per-case readiness preserved across
  case switches; generation errors are caught and displayed inline).
* *Prepare all cases (ZIP)* -> *Download all segmentations (ZIP)* for multi-case batches with segmentations.

## PACS Integration (Query, Pull & Opt-In Push)

When the `pacs` package is installed, `app_streamlit.py` adds a **PACS** input source and a **DICOM / PACS** result action popover:

* **Local configuration (no hardcoded credentials)** - Profiles are loaded exclusively via `pacs.config.load_pacs_profiles(include_mock=True)` from `~/.config/npc-pipeline/pacs.yaml` (see `pacs.example.yaml` at the repository root for the schema) plus the built-in Mock PACS demo. Never commit real IP addresses, hostnames, or credentials to code or config templates.
* **Query & ephemeral pull** - Select a profile (each displays its protocol and `read-only` / `push enabled` badge), optionally run **Test connection** (`echo`), and search studies by `Patient ID`, `Accession #`, `Study Date (YYYYMMDD)`, or `Modality` (default `MR`). Click a row in the studies table (or use the study dropdown) to list series ranked best-first with DICOM tag-based `Recommended` / `Possible` scores and a **Match reasons** caption beneath the selected series. Single-instance series (localizers, scouts, screenshots, reports) and coronal/sagittal or post-contrast (`+C`/Gd) sequences are hidden by default via **Exclude single-instance series (1 instance)** and **Hide Coronal/Sagittal & Post-Contrast** (untick either checkbox to reveal them), with a breakdown caption showing how many series are hidden. Click **Pull selected series** to stage the DICOM files into session-tracked ephemeral temp storage and run inference.
* **Lifecycle cleanup** - Pulled temp directories are pruned immediately when pulling another series, clicking **Clear pulled series**, switching input sources away from **PACS**, clearing caches (**Clear caches -> Confirm clear**), or when the session ends.
* **Opt-in DICOM export & write-back (`DICOM / PACS` popover)** - Available on DICOM cases (both PACS-pulled and uploaded DICOMs). Choose any combination of **Encapsulated PDF report**, **Self-Attention Secondary Capture (SC)**, and **DICOM-SEG tumour mask** (when localisation ran), preview the generated `AI NPC Research - ...` `SeriesDescription` tags, and either:
  * **Prepare DICOM bundle (ZIP)** -> **Download DICOM ZIP** for local dry-run inspection without contacting any PACS server; or
  * **Push to PACS** (explicit opt-in): disabled by a lock notice whenever `allow_push` is `false` on the target profile, and when `allow_push: true` is set, still requires ticking the explicit confirmation checkbox before writing instances back to PACS.

## Batch of NIfTI files

Upload several `.nii` / `.nii.gz` files and each one is scored as a separate case, in upload order. The same
normalisation setting applies to all of them. The Streamlit page shows a 4-stat KPI strip (*Total cases*, *Suspicious*,
*Not suspicious*, *Skipped / Failed*), a clickable summary table (synced with *Prev*/*Next* buttons and the case
dropdown), and an *Export CSV* button. A case that fails (for example a corrupt or non-3D file) is reported per case
as an error and the other cases still run.

Python API: `run_inference(paths)` scores one case and raises `InputError` on two or more NIfTI files;
`run_inference_batch(paths)` scores every upload as its own case and returns a list of `CaseOutcome`
(`name`, `result` or `error`, exactly one set).

## Advanced Options

The **Advanced** expander in the Streamlit app holds:
* **Run tumour segmentation (localisation)** (default on) — independent of intensity normalisation; unticking skips
  localisation and uses a centre-cropped volume instead of a tumour-centred crop (no segmentation outline or export).
* **Enhanced attention — D1 (±16 px Exact-RF)** (default off) — replaces legacy Concat dual-crop (`rai_dual_crop_inference`):
  locks the malignancy probability to the validated unshifted `(0,0)` pass (zero score drift) while fusing two
  independent `±16 px` replicate-padded Exact-RF passes to close the 64 px midline gap (~3x discriminator runtime, zero extra VRAM).
* **L↔R mirror merge (symmetric TTA)** (default off) — runs both the original and patient left-right mirrored
  orientations, averages logits, and merges flip-aligned attention maps to reduce laterality bias and airway false
  positives. Compatible with both Original (`dual_crop=False`) and D1 (`dual_crop=True`, ~2x discriminator runtime, zero extra VRAM).

## Caching & Performance

* Cache keys are content-addressable: SHA-256 of the input file (DICOM: sorted per-file hashes) and of the weights,
  not file names or per-run UUIDs. Re-running the same case, even with a different upload name, reuses results.
* Preprocessing (normalisation / segmentation) is cached on disk under `~/.cache/npc-pipeline/preprocess/`.
* Models (max 8) and inference results (LRU, max 32) are cached in memory; the file-hash memo holds up to 1000 entries.
* Streamlit rendering caches key on the input hash (plus flags), so slices/grids are reused across runs of the same
  case, and changing opacity/threshold does not re-run inference.
* Superseded upload/scan temp directories are pruned immediately when inputs change or are cleared, and remaining
  session temp directories are removed when the session ends.

## Notes

* Score = `sigmoid(out[:, 0])`. The network emits 3 channels (fused logit, RNN confidence, RNN-only logit).
* Device: CUDA > MPS > CPU.
* Streamlit's primary viewer performs 16-bit windowing, colormap LUT blending (`Turbo` / `Inferno` / `JET`), and morphological tumour contour drawing client-side in `ui/pacs_viewer/index.html` (with `apply_jet_colormap` and `draw_contour` from `discrimination_module/ui/results_viewer` retained for legacy fallback).
* Attention colours: per case, min-max scaled, thresholded, then JET (blue = low, red = high). The mapping never
  depends on the score.
* Tumour outline: `InferenceResult.segmentation` is the localisation mask after the same resample / crop as the
  network input. Empty mask = the model located no tumour; `None` = no localisation model was available.
