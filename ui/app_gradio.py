"""Minimal Gradio front-end: upload a NIfTI / DICOM case -> malignancy score.

    python app_gradio.py                   # real model (needs weights, see README_UI.md)
"""
import argparse
import tempfile
from pathlib import Path

import gradio as gr
import sys


_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))



from inference_api import (InputError, ModelUnavailableError, detect_input, list_dicom_series,
                           run_inference_batch)


def _n_dicom_series(paths) -> int:
    """Number of DICOM series in the upload (0 for NIfTI input)."""
    with tempfile.TemporaryDirectory(prefix="npc_scan_") as scratch:
        kind, files = detect_input(paths, Path(scratch) / "expand")
        return len(list_dicom_series(files, Path(scratch) / "series")) if kind == "dicom" else 0


def predict(files, normalize, progress=gr.Progress()):
    if not files:
        raise gr.Error("Please upload a NIfTI file or a DICOM series (files, folder or .zip).")
    paths = [f if isinstance(f, str) else f.name for f in files]
    try:
        # Several series: score every T2w-fs one as its own case. A single series is scored whatever its
        # description says (same as the Streamlit app).
        outcomes = run_inference_batch(paths, normalize=normalize, all_series=_n_dicom_series(paths) > 1,
                                       progress=lambda frac, msg: progress(frac, desc=msg))
    except (InputError, ModelUnavailableError) as exc:
        raise gr.Error(str(exc))
    except Exception as exc:
        raise gr.Error(f"Inference failed: {type(exc).__name__}: {str(exc)[:200]}")

    rows = []
    for o in outcomes:
        if o.error:
            rows.append([o.name, "Error", "", o.error])
        else:
            rows.append([o.name, o.result.label, f"{o.result.score:.4f}", o.result.summary()])
    return rows


def build() -> gr.Blocks:
    with gr.Blocks(title="NPC rAIdiologist") as demo:
        gr.Markdown("# NPC rAIdiologist - malignancy score\nResearch use only; not a clinical device.")
        up_mode = gr.Radio(["Files", "Folder"], value="Files", label="Upload mode")
        files = gr.File(label="NIfTI (.nii/.nii.gz) or DICOM series", file_count="multiple")

        def update_file_count(mode):
            return gr.File(file_count="directory" if mode == "Folder" else "multiple")

        up_mode.change(update_file_count, up_mode, files)

        normalize = gr.Checkbox(label="Run intensity normalisation (NIfTI only; unticked = already normalised. "
                                      "DICOM is always normalised)", value=True)
        btn = gr.Button("Run", variant="primary")
        results = gr.Dataframe(headers=["Case", "Result", "Score", "Details"], label="Inference Results")
        btn.click(predict, [files, normalize], [results])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build().queue().launch(server_name=args.host, server_port=args.port)
