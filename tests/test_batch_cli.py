"""Tests for the root ``inference_api`` / ``attention_render`` modules and the ``npc-screen batch`` CLI.

Designed to run WITHOUT torch, streamlit, gradio, cv2, matplotlib or the NDA-gated weights:

* model scoring is replaced by ``inference_api._score_case`` (mocked to return a synthetic ``InferenceResult``);
* checkpoints are empty placeholder files (only their existence is checked before scoring);
* the real ``run_inference_batch`` / CLI / CSV / PNG / NIfTI-export code paths still run.

Tests that need torch (the real network) are kept in ``discrimination_module/tests/test_dual_crop_inference.py``
and are remote-only; see ``docs/dual_crop_batch_cli_audit.md`` section 7.
"""
import ast
import csv
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import attention_render  # noqa: E402
import cli_inference  # noqa: E402
import inference_api as api  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
H, W, S, L = 12, 10, 5, 3          # network grid (H, W, S); InferenceResult.volume/attention keep S-1 slices (first dropped)
NS = S - 1                         # slices in InferenceResult.volume / attention / segmentation


# --------------------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------------------
def _fake_result(case_id: str, *, with_seg: bool, dual: bool = False, score: float = 0.8) -> api.InferenceResult:
    import SimpleITK as sitk

    rng = np.random.default_rng(0)
    volume = rng.random((H, W, NS)).astype(np.float32)
    attention = rng.integers(0, 1001, size=(L, H, W, NS)).astype(np.int16)
    seg = None
    seg_img = None
    if with_seg:
        seg = np.zeros((H, W, NS), dtype=np.uint8)
        seg[4:8, 3:7, :] = 1
        seg_img = sitk.GetImageFromArray(np.zeros((S, W, H), dtype=np.uint8))   # placeholder original grid
    return api.InferenceResult(
        case_id=case_id, score=score, decision=score >= 0.5, device="cpu", input_kind="nifti",
        normalized=False, raw_outputs=[score, 0.5, score], elapsed_s=0.01, input_hash="abc123",
        warnings=[], dual_crop=dual, volume=volume, attention=attention, segmentation=seg,
        segmentation_image=seg_img,
    )


@pytest.fixture
def weights(tmp_path):
    """Placeholder checkpoint + models dir with the layout the CLI checks for."""
    ckpt = tmp_path / "models_weights" / "rAIdiologist_B01.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"placeholder")
    models = tmp_path / "models_weights"
    (models / "Normalization-T2w-fs").mkdir()
    (models / "checkpoints").mkdir()
    (models / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt").write_bytes(b"placeholder")
    return {"checkpoint": ckpt, "models_dir": models}


@pytest.fixture
def nifti_inputs(tmp_path):
    d = tmp_path / "inputs"
    d.mkdir()
    files = []
    for name in ("NPC001.nii.gz", "NPC002.nii.gz", "NPC003.nii.gz"):
        f = d / name
        f.write_bytes(b"\x1f\x8b placeholder")       # never read: _score_case is mocked
        files.append(f)
    return files


@pytest.fixture
def scorer(monkeypatch):
    """Replace model scoring with a function the test controls. Default: every case gets a segmentation."""
    calls = []
    state = {"fn": lambda files, **kw: _fake_result(Path(files[0]).name, with_seg=kw["localize"],
                                                    dual=kw["rai_dual_crop_inference"])}

    def fake_score_case(kind, files, **kw):
        calls.append({"kind": kind, "files": [Path(f).name for f in files], **kw})
        return state["fn"](files, **kw)

    monkeypatch.setattr(api, "_score_case", fake_score_case)
    return {"calls": calls, "state": state}


def _run_batch(args, cwd=None):
    runner = CliRunner()
    return runner.invoke(cli_inference.cli, ["batch", *args], catch_exceptions=False)


def _read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _assert_png(path: Path):
    assert path.is_file(), f"missing {path}"
    data = path.read_bytes()
    assert data.startswith(PNG_MAGIC)
    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.mode == "RGB"
        return im.size


# --------------------------------------------------------------------------------------------------
# Root modules and UI import compatibility
# --------------------------------------------------------------------------------------------------
class TestRootModules:
    def test_inference_api_lives_at_repo_root(self):
        assert (REPO_ROOT / "inference_api.py").is_file()
        assert not (REPO_ROOT / "ui" / "inference_api.py").exists()

    def test_repo_root_points_at_repository_not_ui(self):
        assert api.REPO_ROOT == REPO_ROOT
        assert api.DEFAULT_MODELS_DIR == REPO_ROOT / "models_weights"
        assert api.DEFAULT_CHECKPOINT == REPO_ROOT / "models_weights" / "rAIdiologist_B01.pt"

    def test_light_modules_do_not_import_heavy_stacks(self):
        """attention_render / inference_api / cli_inference must import without torch, streamlit, cv2, matplotlib
        (checked in a fresh interpreter so the test session's own imports cannot mask a leak)."""
        code = ("import sys, attention_render, inference_api, cli_inference\n"
                "bad = [m for m in ('torch', 'streamlit', 'cv2', 'matplotlib', 'gradio') if m in sys.modules]\n"
                "print(bad)")
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "[]"

    @pytest.mark.parametrize("ui_file", ["ui/app_streamlit.py", "ui/app_gradio.py"])
    def test_ui_imports_resolve_against_root_api(self, ui_file):
        """Every name the UI imports from ``inference_api`` must exist there (the UI apps cannot be imported here:
        gradio / streamlit are not installed in the test env)."""
        tree = ast.parse((REPO_ROOT / ui_file).read_text(encoding="utf-8"))
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                 and node.module == "inference_api" for alias in node.names}
        assert names, f"{ui_file} does not import from inference_api"
        missing = sorted(n for n in names if not hasattr(api, n))
        assert missing == []

    def test_ui_sources_do_not_import_ui_inference_api(self):
        for ui_file in ("ui/app_streamlit.py", "ui/app_gradio.py"):
            assert "ui.inference_api" not in (REPO_ROOT / ui_file).read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# attention_render (PNG attention export, pure numpy + Pillow)
# --------------------------------------------------------------------------------------------------
class TestAttentionRender:
    def test_jet_lut_shape_and_endpoints(self):
        lut = attention_render.jet_lut()
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
        assert tuple(lut[0]) == (0, 0, 127) or lut[0][2] > lut[0][0]      # blue-ish at low end
        assert lut[-1][0] > lut[-1][2]                                     # red-ish at high end

    def test_reduce_modes(self):
        att = np.arange(L * H * W * S, dtype=np.int16).reshape(L, H, W, S)
        assert attention_render.reduce_attention(att, "mean").shape == (H, W, S)
        assert np.array_equal(attention_render.reduce_attention(att, "max"), att.max(axis=0).astype(np.float32))
        assert np.array_equal(attention_render.reduce_attention(att, "head", 1), att[1].astype(np.float32))
        with pytest.raises(ValueError):
            attention_render.reduce_attention(att, "bogus")

    def test_normalize_attention_range_and_flat_case(self):
        att = np.random.default_rng(1).integers(0, 1001, size=(L, H, W, S)).astype(np.int16)
        n = attention_render.normalize_attention(att)
        assert n.min() == pytest.approx(0.0) and n.max() == pytest.approx(1.0)
        flat = np.zeros((L, H, W, S), dtype=np.int16)
        assert not attention_render.normalize_attention(flat).any()

    def test_window_bounds_fallback_for_constant_volume(self):
        lo, hi = attention_render.window_bounds(np.full((H, W, S), 7.0, dtype=np.float32))
        assert hi > lo

    def test_contour_is_boundary_only(self):
        seg = np.zeros((8, 8), dtype=np.uint8)
        seg[2:6, 2:6] = 1
        edge = attention_render.contour_mask(seg)
        assert edge.sum() == 12                   # 4x4 square boundary
        assert not edge[3, 3] and edge[2, 2]
        assert not attention_render.contour_mask(np.zeros((4, 4), np.uint8)).any()

    def test_compose_slice_shape_and_dtype(self):
        vol = np.random.default_rng(2).random((H, W, S)).astype(np.float32)
        att = np.random.default_rng(3).random((H, W, S)).astype(np.float32)
        seg = np.zeros((H, W, S), dtype=np.uint8)
        seg[3:6, 3:6, 2] = 1
        rgb = attention_render.compose_slice(vol, att, 2, (0.0, 1.0), segmentation=seg)
        # axial_view transposes (H, W) -> (W, H)
        assert rgb.shape == (W, H, 3) and rgb.dtype == np.uint8

    def test_contour_colour_is_drawn_on_boundary(self):
        vol = np.full((H, W, S), 0.5, dtype=np.float32)
        att = np.zeros((H, W, S), dtype=np.float32)             # no attention overlay
        seg = np.zeros((H, W, S), dtype=np.uint8)
        seg[3:9, 2:8, 1] = 1
        rgb = attention_render.compose_slice(vol, att, 1, (0.0, 1.0), segmentation=seg,
                                             contour_rgb=(255, 255, 0))
        yellow = np.all(rgb == np.array([255, 255, 0], dtype=np.uint8), axis=-1)
        assert yellow.any()
        no_contour = attention_render.compose_slice(vol, att, 1, (0.0, 1.0), segmentation=seg, contour=False)
        assert not np.all(no_contour == np.array([255, 255, 0], dtype=np.uint8), axis=-1).any()

    def test_save_attention_pngs_writes_valid_png_grid_and_slices(self, tmp_path):
        vol = np.random.default_rng(4).random((H, W, NS)).astype(np.float32)
        att = np.random.default_rng(5).integers(0, 1001, size=(L, H, W, NS)).astype(np.int16)
        seg = np.zeros((H, W, NS), dtype=np.uint8)
        seg[3:6, 3:6, 2] = 1
        out = attention_render.save_attention_pngs(vol, att, tmp_path / "case", segmentation=seg)

        grid_size = _assert_png(tmp_path / "case" / "attention_grid.png")
        slice_files = sorted((tmp_path / "case" / "attention").glob("slice_*.png"))
        # volume is already first-slice-dropped (InferenceResult contract): exactly NS slices, no second drop
        assert len(slice_files) == NS
        assert [p.name for p in slice_files] == [f"slice_{k:02d}.png" for k in range(NS)]
        assert out["grid"] == tmp_path / "case" / "attention_grid.png"
        assert len(out["slices"]) == vol.shape[-1]          # no second slice drop
        assert out["slices_dir"] == tmp_path / "case" / "attention"
        # axial_view transposes (H, W) -> (W, H) arrays; PIL reports (width, height) = (H, W)
        for p in slice_files:
            assert _assert_png(p) == (H, W)
        # grid: 5 columns, 1 row for NS=4 slices -> width 5*H + 4*pad, height W
        assert grid_size == (5 * H + 4 * 2, W)

    def test_save_attention_pngs_rejects_missing_inputs(self, tmp_path):
        vol = np.zeros((H, W, NS), dtype=np.float32)
        att = np.zeros((L, H, W, NS), dtype=np.int16)
        with pytest.raises(ValueError):
            attention_render.save_attention_pngs(None, att, tmp_path)
        with pytest.raises(ValueError):
            attention_render.save_attention_pngs(vol, None, tmp_path)

    def test_save_attention_pngs_rejects_bad_attention_shape(self, tmp_path):
        vol = np.zeros((H, W, NS), dtype=np.float32)
        with pytest.raises(ValueError):                  # 3-D attention: missing layer axis
            attention_render.save_attention_pngs(vol, np.zeros((H, W, NS), np.int16), tmp_path)
        with pytest.raises(ValueError):                  # slice count mismatch with volume
            attention_render.save_attention_pngs(vol, np.zeros((L, H, W, NS + 1), np.int16), tmp_path)

    def test_save_attention_pngs_never_writes_nifti(self, tmp_path):
        vol = np.zeros((H, W, NS), dtype=np.float32)
        att = np.zeros((L, H, W, NS), dtype=np.int16)
        attention_render.save_attention_pngs(vol, att, tmp_path)
        assert not list(tmp_path.rglob("*.nii*"))


# --------------------------------------------------------------------------------------------------
# inference_api helpers that do not need weights
# --------------------------------------------------------------------------------------------------
class TestInferenceApiHelpers:
    def test_export_segmentation_requires_nifti_extension(self, tmp_path):
        import SimpleITK as sitk
        res = _fake_result("c", with_seg=True)
        with pytest.raises(ValueError):
            api.export_segmentation(res, tmp_path / "seg.png")

    def test_export_segmentation_writes_original_grid_nifti_gz(self, tmp_path):
        import SimpleITK as sitk
        res = _fake_result("c", with_seg=True)
        out = api.export_segmentation(res, tmp_path / "seg" / "segmentation.nii.gz")
        assert out.is_file()
        img = sitk.ReadImage(str(out))
        assert img.GetSize() == res.segmentation_image.GetSize()

    def test_export_segmentation_without_mask_raises(self, tmp_path):
        res = _fake_result("c", with_seg=False)
        with pytest.raises(ValueError):
            api.export_segmentation(res, tmp_path / "seg.nii.gz")

    def test_detect_input_nifti_and_mixed_rejected(self, tmp_path, nifti_inputs):
        kind, files = api.detect_input(nifti_inputs, tmp_path / "scratch")
        assert kind == "nifti" and len(files) == 3
        dcm = tmp_path / "x.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")
        with pytest.raises(api.InputError):
            api.detect_input([nifti_inputs[0], dcm], tmp_path / "scratch2")

    def test_detect_input_rejects_unknown_file(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("hi")
        with pytest.raises(api.InputError):
            api.detect_input([f], tmp_path / "scratch")


# --------------------------------------------------------------------------------------------------
# CLI: help text, required options, validation
# --------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------
# Backward compatibility: existing commands keep the options they had at HEAD
# --------------------------------------------------------------------------------------------------
ORIGINAL_OPTIONS = {
    "normalize": ["--models-dir", "--sequence", "--debug"],
    "localize": ["--models-dir", "--probmap-dir", "--run-norm", "--id-list", "--id-file", "--id-globber",
                 "--sequence", "--skip-post-process", "--keep-intermediate-segments",
                 "--inference-resample-to-origin", "--resume", "--cleanup-progress", "--debug"],
    "discriminate": ["--checkpoint", "--id-globber", "--id-list"],
    "pipeline": ["--models-dir", "--rai-checkpoint", "--id-globber", "--id-list", "--sequence", "--skip-norm",
                 "--keep-intermediate", "--debug"],
}


class TestBackwardCompatibility:
    @pytest.mark.parametrize("command", sorted(ORIGINAL_OPTIONS))
    def test_original_options_still_present(self, command):
        params = {opt for p in cli_inference.cli.commands[command].params for opt in p.opts + p.secondary_opts}
        missing = [o for o in ORIGINAL_OPTIONS[command] if o not in params]
        assert missing == [], f"{command} lost options: {missing}"

    @pytest.mark.parametrize("command", ["normalize", "localize", "discriminate", "pipeline"])
    def test_help_runs(self, command):
        r = CliRunner().invoke(cli_inference.cli, [command, "--help"])
        assert r.exit_code == 0, r.output

    def test_top_level_commands_include_all_four_plus_batch(self):
        names = set(cli_inference.cli.commands)
        assert {"normalize", "localize", "discriminate", "pipeline", "batch"} <= names


class TestBatchCliOptions:
    def _help(self):
        return CliRunner().invoke(cli_inference.cli, ["batch", "--help"]).output

    def test_help_shows_relative_model_locations(self):
        text = self._help()
        assert "models_weights/rAIdiologist_B01.pt" in text
        assert "models_weights/" in text

    def test_checkpoint_and_models_dir_have_no_default(self):
        text = self._help()
        for opt, nxt in (("--checkpoint", "--models-dir"), ("--models-dir", "-o, --output-dir")):
            block = text.split(opt, 1)[1].split(nxt, 1)[0]
            assert "[default:" not in block, f"{opt} has a default"

    def test_checkpoint_is_required(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--models-dir", str(weights["models_dir"]),
                                                  *map(str, nifti_inputs)])
        assert r.exit_code == 2
        assert "--checkpoint" in r.output and "Missing option" in r.output

    def test_models_dir_required_when_normalising(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--skip-localization", *map(str, nifti_inputs)])
        assert r.exit_code == 2
        assert "--models-dir" in r.output

    def test_models_dir_required_when_localising(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--skip-normalization", *map(str, nifti_inputs)])
        assert r.exit_code == 2
        assert "--models-dir" in r.output

    def test_models_dir_not_required_when_both_skipped(self, nifti_inputs, weights, scorer):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--skip-normalization", "--skip-localization",
                                                  "-o", str(nifti_inputs[0].parent / "out"),
                                                  *map(str, nifti_inputs)])
        assert r.exit_code == 0, r.output
        assert scorer["calls"], "scoring was not reached"

    def test_missing_segmentation_checkpoint_is_usage_error(self, nifti_inputs, weights):
        (weights["models_dir"] / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt").unlink()
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--models-dir", str(weights["models_dir"]),
                                                  "--skip-normalization", *map(str, nifti_inputs)])
        assert r.exit_code == 2
        assert "NPC_segment_T2WFS_v1.0.pt" in r.output

    def test_series_uid_and_all_series_are_mutually_exclusive(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--models-dir", str(weights["models_dir"]),
                                                  "--all-series", "--series-uid", "1.2.3", *map(str, nifti_inputs)])
        assert r.exit_code == 2 and "mutually exclusive" in r.output

    def test_include_non_t2w_fs_requires_all_series(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--models-dir", str(weights["models_dir"]),
                                                  "--include-non-t2w-fs", *map(str, nifti_inputs)])
        assert r.exit_code == 2 and "--all-series" in r.output

    def test_device_choice_validated(self, nifti_inputs, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--models-dir", str(weights["models_dir"]),
                                                  "--device", "tpu", *map(str, nifti_inputs)])
        assert r.exit_code == 2

    def test_inputs_required(self, weights):
        r = CliRunner().invoke(cli_inference.cli, ["batch", "--checkpoint", str(weights["checkpoint"]),
                                                  "--models-dir", str(weights["models_dir"])])
        assert r.exit_code == 2


# --------------------------------------------------------------------------------------------------
# CLI: batch end-to-end with mocked scoring
# --------------------------------------------------------------------------------------------------
class TestBatchRun:
    def _args(self, weights, inputs, out, *extra):
        return ["--checkpoint", str(weights["checkpoint"]), "--models-dir", str(weights["models_dir"]),
                "-o", str(out), *extra, *map(str, inputs)]

    def test_multi_nifti_stdout_table_csv_segmentation_and_png(self, tmp_path, weights, nifti_inputs, scorer):
        out = tmp_path / "out"
        r = _run_batch(self._args(weights, nifti_inputs, out))
        assert r.exit_code == 0, r.output

        # stdout summary table
        assert "P(malig)" in r.stdout and "Status" in r.stdout
        assert "3 cases: 3 ok, 0 failed, 0 skipped" in r.stdout

        # results.csv: header + one row per case
        rows = _read_csv(out / "results.csv")
        assert len(rows) == 3
        assert {row["status"] for row in rows} == {"ok"}
        assert {row["stem"] for row in rows} == {"NPC001", "NPC002", "NPC003"}
        for row in rows:
            assert row["score"] and row["localized"] == "true"
            assert row["segmentation_path"].endswith("segmentation.nii.gz")
            assert row["attention_grid_path"].endswith("attention_grid.png")

        # per-case outputs: segmentation NIfTI on original grid + mandatory attention PNGs
        for stem in ("NPC001", "NPC002", "NPC003"):
            case = out / stem
            assert (case / "segmentation.nii.gz").is_file()
            _assert_png(case / "attention_grid.png")
            assert len(list((case / "attention").glob("slice_*.png"))) == NS
            assert not list(case.rglob("*attention*.nii*"))

    def test_csv_schema(self, tmp_path, weights, nifti_inputs, scorer):
        out = tmp_path / "out"
        _run_batch(self._args(weights, nifti_inputs[:1], out))
        with open(out / "results.csv", newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        for col in ("case", "stem", "input", "status", "score", "prediction", "decision_threshold",
                    "input_kind", "normalized", "localized", "dual_crop", "lr_merge", "device", "elapsed_s",
                    "input_hash", "segmentation_path", "attention_grid_path", "attention_slices_dir",
                    "warnings", "error"):
            assert col in header

    def test_skip_localization_writes_no_segmentation_but_still_png(self, tmp_path, weights, nifti_inputs, scorer):
        scorer["state"]["fn"] = lambda files, **kw: _fake_result(Path(files[0]).name, with_seg=False)
        out = tmp_path / "out"
        r = _run_batch(["--checkpoint", str(weights["checkpoint"]), "--skip-localization", "-o", str(out),
                        *map(str, nifti_inputs[:2]), "--models-dir", str(weights["models_dir"])])
        assert r.exit_code == 0, r.output
        assert all(c["localize"] is False for c in scorer["calls"])
        assert not list(out.rglob("segmentation.nii.gz"))
        rows = _read_csv(out / "results.csv")
        assert all(row["localized"] == "false" and row["segmentation_path"] == "" for row in rows)
        for row in rows:
            _assert_png(out / row["stem"] / "attention_grid.png")

    def test_skip_normalization_passes_normalize_false(self, tmp_path, weights, nifti_inputs, scorer):
        _run_batch(self._args(weights, nifti_inputs[:1], tmp_path / "a", "--skip-normalization"))
        assert scorer["calls"][-1]["normalize"] is False

    def test_default_runs_normalization(self, tmp_path, weights, nifti_inputs, scorer):
        _run_batch(self._args(weights, nifti_inputs[:1], tmp_path / "b"))
        assert scorer["calls"][-1]["normalize"] is True

    @pytest.mark.parametrize("flag, expected", [([], False), (["--dual-crop"], True), (["--no-dual-crop"], False)])
    def test_dual_crop_default_and_flag(self, tmp_path, weights, nifti_inputs, scorer, flag, expected):
        _run_batch(self._args(weights, nifti_inputs[:1], tmp_path / "d", *flag))
        assert scorer["calls"][-1]["rai_dual_crop_inference"] is expected

    @pytest.mark.parametrize("flag, expected", [([], False), (["--lr-merge"], True), (["--no-lr-merge"], False)])
    def test_lr_merge_default_and_flag(self, tmp_path, weights, nifti_inputs, scorer, flag, expected):
        _run_batch(self._args(weights, nifti_inputs[:1], tmp_path / "lr", *flag))
        assert scorer["calls"][-1]["lr_merge"] is expected

    def test_dual_crop_and_lr_merge_together(self, tmp_path, weights, nifti_inputs, scorer):
        _run_batch(self._args(weights, nifti_inputs[:1], tmp_path / "dlr", "--dual-crop", "--lr-merge"))
        assert scorer["calls"][-1]["rai_dual_crop_inference"] is True
        assert scorer["calls"][-1]["lr_merge"] is True

    def test_per_case_failure_is_recorded_and_batch_continues(self, tmp_path, weights, nifti_inputs, scorer):
        def flaky(files, **kw):
            if Path(files[0]).name == "NPC002.nii.gz":
                raise RuntimeError("boom in preprocessing")
            return _fake_result(Path(files[0]).name, with_seg=True)
        scorer["state"]["fn"] = flaky
        out = tmp_path / "out"
        r = _run_batch(self._args(weights, nifti_inputs, out))
        assert r.exit_code == 1                              # failures are reported via exit status
        assert "1 failed" in r.stdout and "2 ok" in r.stdout
        assert "boom in preprocessing" in r.stdout
        rows = {row["stem"]: row for row in _read_csv(out / "results.csv")}
        assert rows["NPC002"]["status"] == "failed"
        assert "boom in preprocessing" in rows["NPC002"]["error"]
        assert rows["NPC001"]["status"] == "ok" and rows["NPC003"]["status"] == "ok"

    def test_input_error_is_recorded_per_case(self, tmp_path, weights, nifti_inputs, scorer):
        def bad(files, **kw):
            if Path(files[0]).name == "NPC001.nii.gz":
                raise api.InputError("'NPC001.nii.gz' is corrupt or not a readable NIfTI image.")
            return _fake_result(Path(files[0]).name, with_seg=True)
        scorer["state"]["fn"] = bad
        out = tmp_path / "out"
        _run_batch(self._args(weights, nifti_inputs, out))
        rows = {row["stem"]: row for row in _read_csv(out / "results.csv")}
        assert rows["NPC001"]["status"] == "failed" and "corrupt" in rows["NPC001"]["error"]
        assert rows["NPC003"]["status"] == "ok"

    def test_model_unavailable_is_fatal_exit_3(self, tmp_path, weights, nifti_inputs, scorer):
        def missing(files, **kw):
            raise api.ModelUnavailableError("rAIdiologist checkpoint not found")
        scorer["state"]["fn"] = missing
        r = _run_batch(self._args(weights, nifti_inputs, tmp_path / "out"))
        assert r.exit_code == 3
        assert "rAIdiologist checkpoint not found" in r.output     # fatal message goes to stderr

    def test_existing_output_dir_is_overwritten(self, tmp_path, weights, nifti_inputs, scorer):
        out = tmp_path / "out"
        _run_batch(self._args(weights, nifti_inputs, out))
        r = _run_batch(self._args(weights, nifti_inputs[:1], out))
        assert r.exit_code == 0
        assert len(_read_csv(out / "results.csv")) == 1


# --------------------------------------------------------------------------------------------------
# CLI: --dual-crop wiring in discriminate / pipeline (heavy stages patched out)
# --------------------------------------------------------------------------------------------------
class TestDualCropWiring:
    @pytest.mark.parametrize("command", ["discriminate", "pipeline", "batch"])
    def test_dual_crop_param_default_false(self, command):
        p = next(p for p in cli_inference.cli.commands[command].params if p.name == "dual_crop")
        assert p.default is False
        assert "--dual-crop" in p.opts and "--no-dual-crop" in p.secondary_opts

    def test_discriminate_help_default_false(self):
        text = CliRunner().invoke(cli_inference.cli, ["discriminate", "--help"]).output
        assert "--dual-crop / --no-dual-crop" in text or "--dual-crop/--no-dual-crop" in text
        assert "[default: no-dual-crop]" in text

    def test_pipeline_help_default_false(self):
        text = CliRunner().invoke(cli_inference.cli, ["pipeline", "--help"]).output
        assert "--dual-crop" in text and "--no-dual-crop" in text

    @pytest.fixture
    def heavy_stubbed(self, monkeypatch):
        """Stub out torch/mnts-dependent stages so discriminate/pipeline wiring can be checked here."""
        monkeypatch.setattr(cli_inference, "_import_pipeline_deps", lambda: None)
        logger = mock.MagicMock()
        logger.__enter__.return_value = logger
        logger.__exit__.return_value = False
        monkeypatch.setattr(cli_inference, "MNTSLogger", mock.MagicMock(return_value=logger))
        monkeypatch.setattr(cli_inference, "MNTSLogger", mock.MagicMock(return_value=logger))
        disc = mock.MagicMock(name="run_discrimination")
        monkeypatch.setattr(cli_inference, "run_discrimination", disc)
        monkeypatch.setattr(cli_inference, "run_localize", mock.MagicMock(name="run_localize"))
        monkeypatch.setattr(cli_inference, "run_normalize", mock.MagicMock(name="run_normalize"))
        monkeypatch.setattr(cli_inference, "NPCSegmentControllerCFG", mock.MagicMock(name="cfg"), raising=False)
        monkeypatch.setattr(cli_inference, "_make_fallback_probmap", mock.MagicMock(), raising=False)
        return disc

    def _dual_kwarg(self, disc):
        kwargs = disc.call_args.kwargs
        return kwargs["dual_crop"]

    def test_discriminate_default_passes_false(self, tmp_path, heavy_stubbed):
        inp, prob = tmp_path / "in", tmp_path / "prob"
        inp.mkdir(); prob.mkdir()
        ckpt = tmp_path / "c.pt"; ckpt.write_bytes(b"x")
        r = CliRunner().invoke(cli_inference.cli, ["discriminate", str(inp), str(prob), str(tmp_path / "o"),
                                                  "--checkpoint", str(ckpt)])
        assert r.exit_code == 0, r.output
        assert self._dual_kwarg(heavy_stubbed) is False

    def test_discriminate_dual_crop_flag_true(self, tmp_path, heavy_stubbed):
        inp, prob = tmp_path / "in", tmp_path / "prob"
        inp.mkdir(); prob.mkdir()
        ckpt = tmp_path / "c.pt"; ckpt.write_bytes(b"x")
        r = CliRunner().invoke(cli_inference.cli, ["discriminate", str(inp), str(prob), str(tmp_path / "o"),
                                                  "--checkpoint", str(ckpt), "--dual-crop"])
        assert r.exit_code == 0, r.output
        assert self._dual_kwarg(heavy_stubbed) is True

    @pytest.mark.parametrize("command", ["discriminate", "pipeline", "batch"])
    def test_lr_merge_param_default_false(self, command):
        p = next(p for p in cli_inference.cli.commands[command].params if p.name == "lr_merge")
        assert p.default is False
        assert "--lr-merge" in p.opts and "--no-lr-merge" in p.secondary_opts

    def test_discriminate_lr_merge_flag_with_and_without_dual_crop(self, tmp_path, heavy_stubbed):
        inp, prob = tmp_path / "in", tmp_path / "prob"
        inp.mkdir(); prob.mkdir()
        ckpt = tmp_path / "c.pt"; ckpt.write_bytes(b"x")
        for flags, exp_dual, exp_lr in (
            ([], False, False),
            (["--lr-merge"], False, True),
            (["--dual-crop", "--lr-merge"], True, True),
        ):
            heavy_stubbed.reset_mock()
            r = CliRunner().invoke(
                cli_inference.cli,
                ["discriminate", str(inp), str(prob), str(tmp_path / "o"), "--checkpoint", str(ckpt), *flags],
            )
            assert r.exit_code == 0, r.output
            assert heavy_stubbed.call_args.kwargs["dual_crop"] is exp_dual
            assert heavy_stubbed.call_args.kwargs["lr_merge"] is exp_lr

    def test_pipeline_lr_merge_flag_reaches_discrimination(self, tmp_path, heavy_stubbed, weights):
        inp = tmp_path / "in"
        inp.mkdir()
        (weights["models_dir"] / "Normalization-T2w-fs").mkdir(exist_ok=True)
        for flags, exp_dual, exp_lr in (
            (["--lr-merge"], False, True),
            (["--dual-crop", "--lr-merge"], True, True),
        ):
            heavy_stubbed.reset_mock()
            r = CliRunner().invoke(
                cli_inference.cli,
                ["pipeline", str(inp), str(tmp_path / f"o_{exp_dual}_{exp_lr}"),
                 "--models-dir", str(weights["models_dir"]),
                 "--rai-checkpoint", str(weights["checkpoint"]),
                 "--skip-norm", *flags],
            )
            assert r.exit_code == 0, r.output
            assert heavy_stubbed.call_args.kwargs["dual_crop"] is exp_dual
            assert heavy_stubbed.call_args.kwargs["lr_merge"] is exp_lr

    def test_pipeline_dual_crop_flag_reaches_discrimination(self, tmp_path, heavy_stubbed, weights):
        inp = tmp_path / "in"
        inp.mkdir()
        (weights["models_dir"] / "Normalization-T2w-fs").mkdir(exist_ok=True)
        for flag, expected in ((["--dual-crop"], True), ([], False)):
            heavy_stubbed.reset_mock()
            r = CliRunner().invoke(cli_inference.cli, ["pipeline", str(inp), str(tmp_path / f"o{expected}"),
                                                      "--models-dir", str(weights["models_dir"]),
                                                      "--rai-checkpoint", str(weights["checkpoint"]),
                                                      "--skip-norm", *flag])
            assert r.exit_code == 0, r.output
            assert self._dual_kwarg(heavy_stubbed) is expected


# --------------------------------------------------------------------------------------------------
# T3 specifics: root defaults, cache bypass, temp-dir cleanup, torch-local imports, UI sources
# --------------------------------------------------------------------------------------------------
def _module_level_names(tree_src: str):
    import symtable
    return symtable.symtable(tree_src, "<mod>", "exec")


def _undefined_globals(path: Path):
    """Names read as globals inside functions/classes that are not bound at module level nor builtins."""
    import builtins
    src = path.read_text(encoding="utf-8")
    top = _module_level_names(src)
    bound = {s.get_name() for s in top.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_declared_global()}
    found = []

    def walk(t):
        if t.get_type() != "module":
            for s in t.get_symbols():
                if s.is_global() and s.is_referenced():
                    n = s.get_name()
                    if n not in bound and not hasattr(builtins, n):
                        found.append(f"{t.get_name()}:{n}")
        for c in t.get_children():
            walk(c)

    walk(top)
    return sorted(found)


@pytest.fixture
def import_stubs(monkeypatch):
    """Import-only stand-ins for torch / mnts so the cache and temp-dir logic can be exercised without the ML stack.
    The stubs never run inference; each test stops the flow with a sentinel exception before any model code."""
    import types
    torch_stub = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    mnts = types.ModuleType("mnts")
    mnts_logger = types.ModuleType("mnts.mnts_logger")

    class _StopLogger:
        def __init__(self, *a, **k):
            raise RuntimeError("stub: stop before pipeline")

    mnts_logger.MNTSLogger = _StopLogger
    mnts.mnts_logger = mnts_logger
    monkeypatch.setitem(sys.modules, "mnts", mnts)
    monkeypatch.setitem(sys.modules, "mnts.mnts_logger", mnts_logger)
    
    loctexthist = types.ModuleType("loctexthist")
    loctexthist_config = types.ModuleType("loctexthist.config")
    loctexthist_cfg = types.ModuleType("loctexthist.config.loctexthistCFG")
    loctexthist_cfg.NPCSegmentControllerCFG = types.ModuleType("NPCSegmentControllerCFG")
    monkeypatch.setitem(sys.modules, "loctexthist", loctexthist)
    monkeypatch.setitem(sys.modules, "loctexthist.config", loctexthist_config)
    monkeypatch.setitem(sys.modules, "loctexthist.config.loctexthistCFG", loctexthist_cfg)
    
    return None


class TestT3Specifics:
    # (a) defaults live under REPO_ROOT
    def test_default_paths_are_under_repo_root(self):
        assert api.REPO_ROOT == REPO_ROOT
        assert api.DEFAULT_MODELS_DIR == REPO_ROOT / "models_weights"
        assert api.DEFAULT_CHECKPOINT == REPO_ROOT / "models_weights" / "rAIdiologist_B01.pt"
        assert api.DEFAULT_MODELS_DIR.parent == REPO_ROOT
        assert api.DEFAULT_CHECKPOINT.parent == api.DEFAULT_MODELS_DIR

    # Static: no undefined names in root modules (catches the missing module-level imports found in T5)
    @pytest.mark.parametrize("module", ["inference_api.py", "attention_render.py", "cli_inference.py"])
    def test_no_undefined_global_names(self, module):
        assert _undefined_globals(REPO_ROOT / module) == []

    # (d) every function that uses torch must import it locally (torch is TYPE_CHECKING-only at module level)
    def test_torch_references_have_local_import(self):
        tree = ast.parse((REPO_ROOT / "inference_api.py").read_text(encoding="utf-8"))
        module_torch = False
        for node in tree.body:
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                    (a.asname or a.name).split(".")[0] == "torch" for a in node.names):
                module_torch = True
        offenders = []
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            uses = any(isinstance(n, ast.Name) and n.id == "torch" and isinstance(n.ctx, ast.Load)
                       for stmt in fn.body for n in ast.walk(stmt))
            if not uses:
                continue
            local = any(isinstance(n, (ast.Import, ast.ImportFrom)) and any(
                (a.asname or a.name).split(".")[0] == "torch" for a in n.names)
                for stmt in fn.body for n in ast.walk(stmt))
            if not local and not module_torch:
                offenders.append(fn.name)
        assert offenders == []

    # (f) _attention_volume must call TransformerEncoderLayerWithAttn.sa_from_playback (a staticmethod taking
    #     (playback, in_tensor, grid_size)); it is not a module-level name of rAIdiologistSolver.
    def test_attention_volume_uses_existing_sa_from_playback_signature(self):
        lstm = ast.parse((REPO_ROOT / "discrimination_module/rAIdiologist/config/network/lstm_rater.py")
                         .read_text(encoding="utf-8"))
        cls = next(n for n in lstm.body if isinstance(n, ast.ClassDef) and n.name == "TransformerEncoderLayerWithAttn")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "sa_from_playback")
        n_params = len(method.args.args)
        assert n_params == 3
        inf = ast.parse((REPO_ROOT / "inference_api.py").read_text(encoding="utf-8"))
        fn = next(n for n in inf.body if isinstance(n, ast.FunctionDef) and n.name == "_attention_volume")
        imported = [a.name for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert "sa_from_playback" not in imported, "imports a non-existent module-level sa_from_playback"
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "sa_from_playback"]
        assert calls and len(calls[0].args) == n_params

    # (e) UI app sources: gradio app imports sys and is valid Python
    def test_app_gradio_imports_sys_and_parses(self):
        src = (REPO_ROOT / "ui" / "app_gradio.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        assert "sys" in imported
        assert "sys." in src or "import sys" in src

    # (b) use_cache=False must not read or write the inference result cache
    def test_use_cache_false_skips_inference_cache(self, tmp_path, weights, monkeypatch, import_stubs):
        import SimpleITK as sitk
        monkeypatch.setattr(api, "pick_device", lambda pref="auto": "cpu")
        nii = tmp_path / "c.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 4, 3), np.float32)), str(nii))
        get_calls, set_calls = [], []
        monkeypatch.setattr(api, "_get_inference_cache", lambda k: get_calls.append(k) or None)
        monkeypatch.setattr(api, "_set_inference_cache", lambda k, r: set_calls.append(k))
        # Stop after the cache decision: the network/torch stage is never reached in this env.
        monkeypatch.setattr(api, "_real_preprocess",
                            lambda *a, **k: (_ for _ in ()).throw(api.ModelUnavailableError("stop")))
        with pytest.raises(api.ModelUnavailableError):
            api._score_case("nifti", [nii], normalize=False, localize=False, with_attention=True, device="cpu",
                            checkpoint=weights["checkpoint"], models_dir=weights["models_dir"], case_name=None,
                            series_uid=None, progress=lambda f, m: None, rai_dual_crop_inference=False,
                            use_cache=False)
        assert get_calls == [] and set_calls == []

    def test_use_cache_true_consults_inference_cache(self, tmp_path, weights, monkeypatch, import_stubs):
        import SimpleITK as sitk
        monkeypatch.setattr(api, "pick_device", lambda pref="auto": "cpu")
        nii = tmp_path / "c.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 4, 3), np.float32)), str(nii))
        get_calls = []
        monkeypatch.setattr(api, "_get_inference_cache", lambda k: get_calls.append(k) or None)
        monkeypatch.setattr(api, "_real_preprocess",
                            lambda *a, **k: (_ for _ in ()).throw(api.ModelUnavailableError("stop")))
        with pytest.raises(api.ModelUnavailableError):
            api._score_case("nifti", [nii], normalize=False, localize=False, with_attention=True, device="cpu",
                            checkpoint=weights["checkpoint"], models_dir=weights["models_dir"], case_name=None,
                            series_uid=None, progress=lambda f, m: None, rai_dual_crop_inference=False,
                            use_cache=True)
        assert len(get_calls) == 1

    def test_use_cache_false_bypasses_preprocess_cache(self, tmp_path, weights, monkeypatch, import_stubs):
        nii = tmp_path / "c.nii.gz"
        nii.write_bytes(b"x")
        get_calls, set_calls = [], []
        monkeypatch.setattr(api, "_get_preprocess_cache", lambda k: get_calls.append(k) or None)
        monkeypatch.setattr(api, "_set_preprocess_cache", lambda *a, **k: set_calls.append(a))
        with pytest.raises(RuntimeError, match="stub: stop"):
            api._real_preprocess("nifti", [nii], True, tmp_path / "w", weights["models_dir"], [],
                                 lambda f, m: None, localize=False, use_cache=False)
        assert get_calls == [] and set_calls == []

    def test_use_cache_true_reads_preprocess_cache(self, tmp_path, weights, monkeypatch, import_stubs):
        nii = tmp_path / "c.nii.gz"
        nii.write_bytes(b"x")
        get_calls = []
        monkeypatch.setattr(api, "_get_preprocess_cache", lambda k: get_calls.append(k) or None)
        with pytest.raises(RuntimeError, match="stub: stop"):
            api._real_preprocess("nifti", [nii], True, tmp_path / "w", weights["models_dir"], [],
                                 lambda f, m: None, localize=False, use_cache=True)
        assert len(get_calls) == 1

    # (c) temp dirs (npc_ui_*) are removed on success and on error (finally block)
    def _ui_dirs(self):
        import tempfile
        return {p for p in Path(tempfile.gettempdir()).glob("npc_ui_*")}

    def test_run_inference_removes_its_temp_dir_on_error(self, nifti_inputs, monkeypatch):
        """Two NIfTI files raise InputError inside run_inference after the temp dir is created: it must be removed."""
        created = []
        import tempfile as _tf
        real_mkdtemp = _tf.mkdtemp

        def spy(*a, **k):
            d = real_mkdtemp(*a, **k)
            created.append(Path(d))
            return d

        monkeypatch.setattr("tempfile.mkdtemp", spy)
        with pytest.raises(api.InputError):
            api.run_inference(nifti_inputs[:2])
        assert created, "run_inference did not create a temp dir (test would be vacuous)"
        assert all(not p.exists() for p in created)

    def test_score_case_removes_its_temp_dir_on_error(self, tmp_path, weights, monkeypatch, import_stubs):
        import SimpleITK as sitk
        import tempfile as _tf
        monkeypatch.setattr(api, "pick_device", lambda pref="auto": "cpu")
        nii = tmp_path / "c.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 4, 3), np.float32)), str(nii))
        created = []
        real_mkdtemp = _tf.mkdtemp

        def spy(*a, **k):
            d = real_mkdtemp(*a, **k)
            created.append(Path(d))
            return d

        monkeypatch.setattr("tempfile.mkdtemp", spy)
        monkeypatch.setattr(api, "_real_preprocess",
                            lambda *a, **k: (_ for _ in ()).throw(api.ModelUnavailableError("stop")))
        with pytest.raises(api.ModelUnavailableError):
            api._score_case("nifti", [nii], normalize=False, localize=False, with_attention=True, device="cpu",
                            checkpoint=weights["checkpoint"], models_dir=weights["models_dir"], case_name=None,
                            series_uid=None, progress=lambda f, m: None, rai_dual_crop_inference=False)
        assert created and all(not p.exists() for p in created)


# --------------------------------------------------------------------------------------------------
# --resume and incremental persistence
# --------------------------------------------------------------------------------------------------
NS_FULL = api.PATCH_SIZE[2] - 1      # slices per case that _inspect_case_state expects (24)
RESUME_STEMS = ("NPC001", "NPC002", "NPC003")


def _full_result(case_id, *, with_seg, dual, normalized, score=0.8, lr_merge=False):
    import SimpleITK as sitk

    rng = np.random.default_rng(0)
    volume = rng.random((H, W, NS_FULL)).astype(np.float32)
    attention = rng.integers(0, 1001, size=(L, H, W, NS_FULL)).astype(np.int16)
    seg = seg_img = None
    if with_seg:
        seg = np.zeros((H, W, NS_FULL), dtype=np.uint8)
        seg[4:8, 3:7, :] = 1
        seg_img = sitk.GetImageFromArray(np.zeros((NS_FULL + 1, W, H), dtype=np.uint8))
    return api.InferenceResult(
        case_id=case_id, score=score, decision=score >= 0.5, device="cpu", input_kind="nifti",
        normalized=normalized, raw_outputs=[score, 0.5, score], elapsed_s=0.01, input_hash="abc123",
        warnings=[], dual_crop=dual, lr_merge=lr_merge, volume=volume, attention=attention, segmentation=seg,
        segmentation_image=seg_img,
    )


class _SimulatedCrash(BaseException):
    """Escapes ``except Exception`` in batch_cmd and is not converted by click (unlike KeyboardInterrupt)."""


@pytest.fixture
def resume_scorer(monkeypatch):
    """Scorer that records every call and can inject failures or a KeyboardInterrupt (simulated crash)."""
    calls = []
    state = {"fail_on": set(), "crash_on": None}

    def fake(kind, files, **kw):
        name = Path(files[0]).name
        calls.append({"name": name, "normalize": kw["normalize"], "localize": kw["localize"],
                      "dual": kw["rai_dual_crop_inference"], "lr_merge": kw.get("lr_merge", False),
                      "precomputed_seg": kw["precomputed_seg"]})
        if name in state["fail_on"]:
            raise RuntimeError(f"injected failure for {name}")
        if state["crash_on"] == name:
            raise _SimulatedCrash(name)
        has_seg = bool(kw["localize"]) or kw["precomputed_seg"] is not None
        return _full_result(name, with_seg=has_seg, dual=kw["rai_dual_crop_inference"],
                            normalized=kw["normalize"], lr_merge=kw.get("lr_merge", False))

    monkeypatch.setattr(api, "_score_case", fake)
    return {"calls": calls, "state": state}


def _batch_args(weights, inputs, out, *extra):
    return ["--checkpoint", str(weights["checkpoint"]), "--models-dir", str(weights["models_dir"]),
            "-o", str(out), *extra, *map(str, inputs)]


def _called(calls):
    return sorted(c["name"] for c in calls)


def _seg(out, stem):
    return out / stem / "segmentation.nii.gz"


def _grid(out, stem):
    return out / stem / "attention_grid.png"


def _slice(out, stem, k):
    return out / stem / "attention" / f"slice_{k:02d}.png"


def _rows_by_stem(out):
    return {r["stem"]: r for r in _read_csv(out / "results.csv")}


class TestResumeHelp:
    def test_help_documents_resume(self):
        text = CliRunner().invoke(cli_inference.cli, ["batch", "--help"]).output
        assert "--resume" in text


class TestResumeSkipAndRerun:
    def test_full_resume_skips_complete_cases_without_inference(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        r1 = _run_batch(_batch_args(weights, nifti_inputs, out))
        assert r1.exit_code == 0, r1.output
        assert _called(resume_scorer["calls"]) == list(RESUME_STEMS_NII)
        resume_scorer["calls"].clear()

        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert resume_scorer["calls"] == []                          # inference never invoked
        rows = _rows_by_stem(out)
        assert {rows[s]["status"] for s in RESUME_STEMS} == {"ok"}   # status stays 'ok'
        assert "3 cases: 3 ok (3 resumed), 0 failed, 0 skipped" in r2.stdout

    def test_partial_resume_reports_resumed_count(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        _grid(out, "NPC002").unlink()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert "3 cases: 3 ok (2 resumed), 0 failed, 0 skipped" in r2.stdout

    def test_missing_png_reruns_step3_reusing_valid_segmentation(self, tmp_path, weights, nifti_inputs,
                                                                 resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        _grid(out, "NPC001").unlink()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == ["NPC001.nii.gz"]
        call = resume_scorer["calls"][0]
        assert call["precomputed_seg"] == _seg(out, "NPC001")       # Step 2 reused, not re-run
        assert _grid(out, "NPC001").is_file()                         # PNG regenerated

    def test_precomputed_seg_is_honoured_by_api_contract(self, tmp_path, weights, nifti_inputs, resume_scorer):
        """inference_api only uses ``precomputed_seg`` when ``localize`` is True (see _real_preprocess). So a
        resumed case must be invoked with localize=True AND precomputed_seg set; otherwise the segmentation is
        silently ignored and the case is centre-cropped."""
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        _grid(out, "NPC003").unlink()
        _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        call = next(c for c in resume_scorer["calls"] if c["name"] == "NPC003.nii.gz")
        assert call["precomputed_seg"] is not None
        assert call["localize"] is True

    @pytest.mark.parametrize("damage", ["missing_grid", "zero_byte_grid", "non_png_grid", "missing_slice",
                                        "zero_byte_slice", "too_few_slices"])
    def test_partial_or_corrupt_pngs_trigger_step3_only(self, tmp_path, weights, nifti_inputs, resume_scorer,
                                                        damage):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        if damage == "missing_grid":
            _grid(out, "NPC001").unlink()
        elif damage == "zero_byte_grid":
            _grid(out, "NPC001").write_bytes(b"")
        elif damage == "non_png_grid":
            _grid(out, "NPC001").write_bytes(b"not a png at all, just text")
        elif damage == "missing_slice":
            _slice(out, "NPC001", 7).unlink()
        elif damage == "zero_byte_slice":
            _slice(out, "NPC001", 7).write_bytes(b"")
        elif damage == "too_few_slices":
            _slice(out, "NPC001", NS_FULL - 1).unlink()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == ["NPC001.nii.gz"]
        assert resume_scorer["calls"][0]["precomputed_seg"] == _seg(out, "NPC001")

    @pytest.mark.parametrize("damage", ["zero_byte_seg", "garbage_seg", "missing_seg"])
    def test_corrupt_segmentation_reruns_localisation_and_step3(self, tmp_path, weights, nifti_inputs,
                                                                resume_scorer, damage):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        if damage == "zero_byte_seg":
            _seg(out, "NPC002").write_bytes(b"")
        elif damage == "garbage_seg":
            _seg(out, "NPC002").write_bytes(b"\x00garbage, not nifti" * 10)
        elif damage == "missing_seg":
            _seg(out, "NPC002").unlink()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == ["NPC002.nii.gz"]
        call = resume_scorer["calls"][0]
        assert call["precomputed_seg"] is None and call["localize"] is True

    def test_failed_row_is_retried_on_resume(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        resume_scorer["state"]["fail_on"] = {"NPC002.nii.gz"}
        r1 = _run_batch(_batch_args(weights, nifti_inputs, out))
        assert r1.exit_code == 1
        assert _rows_by_stem(out)["NPC002"]["status"] == "failed"
        resume_scorer["state"]["fail_on"] = set()
        resume_scorer["calls"].clear()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == ["NPC002.nii.gz"]
        assert _rows_by_stem(out)["NPC002"]["status"] == "ok"
        assert "3 cases: 3 ok (2 resumed), 0 failed, 0 skipped" in r2.stdout

    def test_dual_crop_mismatch_reuses_segmentation_and_reruns_step3(self, tmp_path, weights, nifti_inputs,
                                                                     resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume", "--dual-crop"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == list(RESUME_STEMS_NII)
        for c in resume_scorer["calls"]:
            assert c["dual"] is True
            assert c["precomputed_seg"] == _seg(out, c["name"][:-7])
        assert {r["dual_crop"] for r in _read_csv(out / "results.csv")} == {"true"}

    def test_lr_merge_mismatch_reuses_segmentation_and_reruns_step3(self, tmp_path, weights, nifti_inputs,
                                                                    resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        resume_scorer["calls"].clear()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume", "--lr-merge"))
        assert r2.exit_code == 0, r2.output
        assert len(resume_scorer["calls"]) == 3
        assert all(c["lr_merge"] is True for c in resume_scorer["calls"])
        assert all(c["precomputed_seg"] is not None for c in resume_scorer["calls"])
        assert {r["lr_merge"] for r in _read_csv(out / "results.csv")} == {"true"}
        assert "3 cases: 3 ok, 0 failed, 0 skipped" in r2.stdout

    def test_skip_localization_resume_skips_all_complete_cases(self, tmp_path, weights, nifti_inputs,
                                                               resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out, "--skip-localization"))
        resume_scorer["calls"].clear()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume", "--skip-localization"))
        assert r2.exit_code == 0, r2.output
        assert resume_scorer["calls"] == []
        assert "3 ok (3 resumed)" in r2.stdout


RESUME_STEMS_NII = ("NPC001.nii.gz", "NPC002.nii.gz", "NPC003.nii.gz")


class TestIncrementalPersistence:
    def test_crash_mid_batch_keeps_completed_cases_and_resume_finishes(self, tmp_path, weights, nifti_inputs,
                                                                       resume_scorer):
        out = tmp_path / "out"
        resume_scorer["state"]["crash_on"] = "NPC002.nii.gz"
        with pytest.raises(_SimulatedCrash):
            CliRunner().invoke(cli_inference.cli, ["batch", *_batch_args(weights, nifti_inputs, out)],
                               catch_exceptions=False)
        # earlier case fully persisted on disk
        assert _grid(out, "NPC001").is_file()
        assert len(list((out / "NPC001" / "attention").glob("slice_*.png"))) == NS_FULL
        assert _seg(out, "NPC001").stat().st_size > 0
        rows = _rows_by_stem(out)
        assert rows["NPC001"]["status"] == "ok"
        assert "NPC002" not in rows and "NPC003" not in rows
        assert not (out / "NPC003").exists()

        # resume finishes the rest; NPC001 is not re-inferred
        resume_scorer["state"]["crash_on"] = None
        resume_scorer["calls"].clear()
        r2 = _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert r2.exit_code == 0, r2.output
        assert _called(resume_scorer["calls"]) == ["NPC002.nii.gz", "NPC003.nii.gz"]
        rows = _rows_by_stem(out)
        assert {rows[s]["status"] for s in RESUME_STEMS} == {"ok"}
        assert "3 cases: 3 ok (1 resumed), 0 failed, 0 skipped" in r2.stdout

    def test_results_csv_is_flushed_after_each_case(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        seen = []

        def spy_factory():
            original = api._score_case

            def spy(kind, files, **kw):
                # when case 2 starts, case 1's row must already be on disk
                if Path(files[0]).name == "NPC002.nii.gz":
                    seen.append(_rows_by_stem(out).get("NPC001", {}).get("status"))
                return original(kind, files, **kw)
            return spy

        with mock.patch.object(api, "_score_case", spy_factory()):
            r = _run_batch(_batch_args(weights, nifti_inputs, out))
        assert r.exit_code == 0, r.output
        assert seen == ["ok"]

    def test_no_normalized_nifti_written_into_output_dir(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        _run_batch(_batch_args(weights, nifti_inputs, out))
        _run_batch(_batch_args(weights, nifti_inputs, out, "--resume"))
        assert not list(out.rglob("normalized*"))
        assert not [p for p in out.iterdir() if p.is_file() and p.name.endswith(".nii.gz")]


# --------------------------------------------------------------------------------------------------
# Remote-only: real torch network default (skipped here)
# --------------------------------------------------------------------------------------------------
def test_real_network_dual_crop_default_is_off():
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_med_imaging")
    from rAIdiologist.config.network.rAIdiologist import create_rAIdiologist_v5_1
    assert create_rAIdiologist_v5_1().rai_dual_crop_inference is False


# --------------------------------------------------------------------------------------------------
# Wave 1 P0 additions: attention_render upgrades, CLI resume hardening, DICOM/sequence handling
# --------------------------------------------------------------------------------------------------
class TestAttentionRenderUpgrades:
    @pytest.mark.parametrize("cmap", ["jet", "turbo", "inferno"])
    def test_luts_are_cached_and_valid(self, cmap):
        lut1 = attention_render.get_lut(cmap)
        lut2 = attention_render.get_lut(cmap)
        assert lut1 is lut2
        assert lut1.shape == (256, 3) and lut1.dtype == np.uint8
        assert not lut1.flags.writeable

    def test_unknown_colormap_raises(self):
        with pytest.raises(ValueError, match="Unsupported colormap"):
            attention_render.get_lut("rainbow_bogus")

    def test_contour_color_and_width(self):
        vol = np.full((16, 16, 3), 0.5, dtype=np.float32)
        att = np.zeros((16, 16, 3), dtype=np.float32)
        seg = np.zeros((16, 16, 3), dtype=np.uint8)
        seg[4:12, 4:12, 1] = 1
        rgb1 = attention_render.compose_slice(
            vol, att, 1, (0.0, 1.0), segmentation=seg, contour_color=(0, 229, 255), contour_width=1
        )
        rgb2 = attention_render.compose_slice(
            vol, att, 1, (0.0, 1.0), segmentation=seg, contour_color=(0, 229, 255), contour_width=2
        )
        cyan1 = np.all(rgb1 == np.array([0, 229, 255], dtype=np.uint8), axis=-1)
        cyan2 = np.all(rgb2 == np.array([0, 229, 255], dtype=np.uint8), axis=-1)
        assert cyan1.sum() > 0
        assert cyan2.sum() > cyan1.sum()

    def test_compose_slice_guards_flat_window_and_bad_seg_shape(self):
        vol = np.ones((H, W, S), dtype=np.float32) * 5.0
        att = np.zeros((H, W, S), dtype=np.float32)
        rgb = attention_render.compose_slice(vol, att, 0, (5.0, 5.0))
        assert rgb.shape == (W, H, 3) and np.all(rgb == 0)

        bad_seg = np.zeros((H + 1, W, S), dtype=np.uint8)
        with pytest.raises(ValueError, match="segmentation shape"):
            attention_render.compose_slice(vol, att, 0, (0.0, 1.0), segmentation=bad_seg)
        with pytest.raises(ValueError, match="segmentation shape"):
            attention_render.save_attention_pngs(vol, np.zeros((L, H, W, S), np.int16), Path("/tmp"), segmentation=bad_seg)

    def test_save_attention_pngs_forwards_head_and_renders_once(self, tmp_path, monkeypatch):
        vol = np.random.default_rng(7).random((H, W, NS)).astype(np.float32)
        att = np.zeros((L, H, W, NS), dtype=np.int16)
        att[0] = 1000
        att[2] = 0
        att[2, 2:5, 2:5, 1] = 1000

        calls = []
        orig = attention_render.compose_slice

        def spy(*a, **kw):
            calls.append(a[2])
            return orig(*a, **kw)

        monkeypatch.setattr(attention_render, "compose_slice", spy)
        out = attention_render.save_attention_pngs(
            vol, att, tmp_path / "head2", reduce="head", head=2, colormap="turbo"
        )
        assert len(calls) == NS
        assert _assert_png(out["grid"])[0] > 0
        assert len(out["slices"]) == NS

        # Head 2 vs Head 0 should produce distinct slice PNGs
        out0 = attention_render.save_attention_pngs(
            vol, att, tmp_path / "head0", reduce="head", head=0, colormap="turbo"
        )
        assert out0["slices"][1].read_bytes() != out["slices"][1].read_bytes()


class TestWave1CliHardening:
    def test_mid_resume_crash_preserves_unvisited_tail_rows(self, tmp_path, weights, nifti_inputs, resume_scorer):
        out = tmp_path / "out"
        assert _run_batch(_batch_args(weights, nifti_inputs, out)).exit_code == 0

        # Damage NPC001 and NPC002 PNGs so both rerun, while NPC003 remains untouched in tail
        _grid(out, "NPC001").unlink()
        _grid(out, "NPC002").unlink()
        resume_scorer["calls"].clear()
        resume_scorer["state"]["crash_on"] = "NPC002.nii.gz"

        with pytest.raises(_SimulatedCrash):
            CliRunner().invoke(
                cli_inference.cli,
                ["batch", *_batch_args(weights, nifti_inputs, out, "--resume")],
                catch_exceptions=False,
            )

        rows = _rows_by_stem(out)
        assert set(rows) == {"NPC001", "NPC002", "NPC003"}
        assert rows["NPC003"]["status"] == "ok"

    def test_resume_invalidates_on_input_checkpoint_attention_reduce_and_contour(
        self, tmp_path, weights, nifti_inputs, resume_scorer
    ):
        out = tmp_path / "out"
        assert _run_batch(_batch_args(weights, nifti_inputs[:1], out)).exit_code == 0
        assert (out / "NPC001" / ".case_meta.json").is_file()

        # 1. Change --attention-reduce -> reuses seg, re-runs Step 3
        resume_scorer["calls"].clear()
        r = _run_batch(_batch_args(weights, nifti_inputs[:1], out, "--resume", "--attention-reduce", "max"))
        assert r.exit_code == 0
        assert len(resume_scorer["calls"]) == 1
        assert resume_scorer["calls"][0]["precomputed_seg"] == _seg(out, "NPC001")

        # 2. Change --no-contour -> reuses seg, re-runs Step 3
        resume_scorer["calls"].clear()
        r = _run_batch(_batch_args(weights, nifti_inputs[:1], out, "--resume", "--attention-reduce", "max", "--no-contour"))
        assert r.exit_code == 0
        assert len(resume_scorer["calls"]) == 1
        assert resume_scorer["calls"][0]["precomputed_seg"] == _seg(out, "NPC001")

        # 3. Change checkpoint contents -> reuses seg, re-runs Step 3
        weights["checkpoint"].write_bytes(b"updated-checkpoint-weights")
        resume_scorer["calls"].clear()
        r = _run_batch(_batch_args(weights, nifti_inputs[:1], out, "--resume", "--attention-reduce", "max", "--no-contour"))
        assert r.exit_code == 0
        assert len(resume_scorer["calls"]) == 1
        assert resume_scorer["calls"][0]["precomputed_seg"] == _seg(out, "NPC001")

        # 4. Change input file content -> invalidates segmentation too (precomputed_seg is None)
        nifti_inputs[0].write_bytes(b"\x1f\x8b modified-nifti-bytes")
        resume_scorer["calls"].clear()
        r = _run_batch(_batch_args(weights, nifti_inputs[:1], out, "--resume", "--attention-reduce", "max", "--no-contour"))
        assert r.exit_code == 0
        assert len(resume_scorer["calls"]) == 1
        assert resume_scorer["calls"][0]["precomputed_seg"] is None

    def test_dicom_stem_derived_from_label_and_skip_norm_still_validates_norm_dir(
        self, tmp_path, weights, scorer, monkeypatch
    ):
        dcm_dir = tmp_path / "PatientAlpha"
        dcm_dir.mkdir()
        dcm = dcm_dir / "slice01.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")

        monkeypatch.setattr(api, "detect_input", lambda paths, scratch: ("dicom", [dcm]))
        out = tmp_path / "out"
        r = _run_batch([
            "--checkpoint", str(weights["checkpoint"]),
            "--models-dir", str(weights["models_dir"]),
            "--skip-normalization",
            "-o", str(out),
            str(dcm_dir),
        ])
        assert r.exit_code == 0, r.output
        rows = _read_csv(out / "results.csv")
        assert len(rows) == 1
        assert rows[0]["stem"] == "PatientAlpha"
        assert rows[0]["case"] == "PatientAlpha"

        # Removing Normalization-T2w-fs must fail upfront even with --skip-normalization
        (weights["models_dir"] / "Normalization-T2w-fs").rmdir()
        r_missing = _run_batch([
            "--checkpoint", str(weights["checkpoint"]),
            "--models-dir", str(weights["models_dir"]),
            "--skip-normalization",
            "-o", str(tmp_path / "out2"),
            str(dcm_dir),
        ])
        assert r_missing.exit_code == 2
        assert "Normalization-T2w-fs" in r_missing.output

    def test_is_dicom_dir_and_resolve_norm_states(self, tmp_path):
        d1 = tmp_path / "d1"
        d1.mkdir()
        (d1 / "a.DCM").write_bytes(b"x")
        assert cli_inference._is_dicom_dir(d1)

        d2 = tmp_path / "d2"
        d2.mkdir()
        (d2 / "IM0001").write_bytes(b"\x00" * 128 + b"DICM")
        assert cli_inference._is_dicom_dir(d2)

        d3 = tmp_path / "d3"
        d3.mkdir()
        (d3 / "._hidden.dcm").write_bytes(b"x")
        (d3 / "notes.txt").write_text("hi")
        assert not cli_inference._is_dicom_dir(d3)

        models = tmp_path / "models"
        (models / "norm_states" / "T2WFS").mkdir(parents=True)
        (models / "norm_states" / "T1W").mkdir(parents=True)
        # Fallback for T2WFS when Normalization-T2w-fs absent
        assert cli_inference._resolve_norm_states(models, "T2WFS") == models / "norm_states" / "T2WFS"
        # Primary preferred when present
        (models / "Normalization-T2w-fs").mkdir()
        assert cli_inference._resolve_norm_states(models, "T2WFS") == models / "Normalization-T2w-fs"
        assert cli_inference._resolve_norm_states(models, "T1W") == models / "norm_states" / "T1W"
        import click
        with pytest.raises(click.UsageError, match="CET1W"):
            cli_inference._resolve_norm_states(models, "CET1W")

