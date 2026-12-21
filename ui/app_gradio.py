"""Minimal Gradio front-end: upload a NIfTI / DICOM case -> malignancy score.

    python app_gradio.py                   # real model (needs weights, see README_UI.md)
"""
import argparse
import sys
from pathlib import Path

import gradio as gr

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inference_api import InputError, ModelUnavailableError, run_inference_batch  # noqa: E402


def _fmt_score(p: float) -> str:
    if p >= 0.9995:
        return ">99.9%"
    if p < 0.0005:
        return "<0.1%"
    return f"{p:.1%}"


def predict(files, normalize, lr_merge=False, progress=gr.Progress()):
    if not files:
        raise gr.Error("Please upload a NIfTI file or a DICOM series (files, folder or .zip).")
    paths = [f if isinstance(f, str) else f.name for f in files]
    try:
        outcomes = run_inference_batch(
            paths,
            normalize=normalize,
            lr_merge=bool(lr_merge),
            all_series=True,
            with_attention=False,
            progress=lambda frac, msg: progress(frac, desc=msg),
        )
    except (InputError, ModelUnavailableError) as exc:
        raise gr.Error(str(exc))
    except Exception as exc:
        raise gr.Error(f"Inference failed: {type(exc).__name__}: {str(exc)[:200]}")

    rows = []
    for o in outcomes:
        if o.error:
            rows.append([o.name, "Error", "", o.error])
        else:
            r = o.result
            details = f"{r.device}, {r.elapsed_s:.1f}s"
            if r.warnings:
                details += " | " + "; ".join(r.warnings)
            rows.append([o.name, r.label, _fmt_score(r.score), details])
    return rows


def build() -> gr.Blocks:
    with gr.Blocks(title="NPC Detection Pipeline — Quick Score") as demo:
        gr.Markdown("# NPC Detection Pipeline — Quick Score\nResearch use only; not a clinical device.")
        up_mode = gr.Radio(["Files", "Folder"], value="Files", label="Upload mode")
        files = gr.File(label="NIfTI (.nii/.nii.gz), DICOM series, or .zip archive", file_count="multiple")

        def update_file_count(mode):
            return gr.File(file_count="directory" if mode == "Folder" else "multiple")

        up_mode.change(update_file_count, up_mode, files)

        normalize = gr.Checkbox(
            label="NIfTI intensity normalisation (DICOM is always converted & normalised)",
            value=True,
        )
        lr_merge = gr.Checkbox(
            label="L↔R mirror merge (symmetric TTA)",
            value=False,
        )
        btn = gr.Button("Run", variant="primary")
        results = gr.Dataframe(headers=["Case", "Result", "Score", "Details"], label="Inference Results")
        btn.click(predict, [files, normalize, lr_merge], [results])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build().queue().launch(server_name=args.host, server_port=args.port)
