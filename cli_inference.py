from __future__ import annotations

"""
NPC screening pipeline CLI.

This CLI expects .nii.gz inputs. For converting Dicoms to nii, please see check
out the `mri-normalization-tools` script `mnts-dcm2nii`.

Commands
--------
normalize     Intensity-normalise images → NyulNormalizer/ + HuangThresholding/
localize      Tumour segmentation (coarse → grow → fine → post-process)
discriminate  rAIdiologist malignancy inference + self-attention playback maps
pipeline      End-to-end: normalize → localize → discriminate
batch         Batch processing with UI-parity (DICOM/NIfTI/Zip/Folder)

Each step is also available as a standalone Python function (``run_normalize``,
``run_localize``, ``run_discrimination``) that can be composed in custom scripts.
"""

import copy
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional, Union

import click
import numpy as np
# ---------------------------------------------------------------------------
# Inject submodule roots so their packages are importable without installation
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(_ROOT / 'localisation_module'))
sys.path.insert(0, str(_ROOT / 'discrimination_module'))

# ---------------------------------------------------------------------------
# Lazy import helper for heavy ML dependencies
# ---------------------------------------------------------------------------

# Module-level globals for lazy-loaded modules
torch = None
MNTSLogger = None
dicom2nii = None
NPCSegmentControllerCFG = None
run_inference = None
run_inference_pipeline = None
SimpleNamespace = None
grow_segmentation = None
seg_post_main = None
NPCSegmentPreprocesser = None
sitk = None
rAIdiologistSolverCFG = None
rAIdiologistInferencer = None
create_rAIdiologist_v5_1 = None
rAIController = None
PMITorchioDataLoader = None
PMITorchioDataLoaderCFG = None
PMIControllerCFG = None

def _import_pipeline_deps():
    """Lazy-load heavy dependencies to keep --help fast and avoid torch in light envs."""
    global torch, MNTSLogger, dicom2nii, NPCSegmentControllerCFG, run_inference
    global run_inference_pipeline, SimpleNamespace, grow_segmentation, seg_post_main
    global NPCSegmentPreprocesser, sitk, rAIdiologistSolverCFG, rAIdiologistInferencer
    global create_rAIdiologist_v5_1, rAIController, PMITorchioDataLoader
    global PMITorchioDataLoaderCFG, PMIControllerCFG

    if torch is not None:
        return

    import torch as _torch
    torch = _torch

    from mnts.mnts_logger import MNTSLogger as _MNTSLogger
    MNTSLogger = _MNTSLogger
    from mnts.scripts.dicom2nii import dicom2nii as _dicom2nii
    dicom2nii = _dicom2nii

    from loctexthist.config.loctexthistCFG import NPCSegmentControllerCFG as _NPCSegmentControllerCFG
    NPCSegmentControllerCFG = _NPCSegmentControllerCFG
    from loctexthist.cli.cli_inference import run_inference as _run_inference, run_inference_pipeline as _run_inference_pipeline
    run_inference = _run_inference
    run_inference_pipeline = _run_inference_pipeline
    from types import SimpleNamespace as _SimpleNamespace
    SimpleNamespace = _SimpleNamespace
    from loctexthist.utils.img_proc import grow_segmentation as _grow_segmentation, seg_post_main as _seg_post_main
    grow_segmentation = _grow_segmentation
    seg_post_main = _seg_post_main
    from loctexthist.utils.preprocess import NPCSegmentPreprocesser as _NPCSegmentPreprocesser
    NPCSegmentPreprocesser = _NPCSegmentPreprocesser

    import SimpleITK as _sitk
    sitk = _sitk

    from rAIdiologist.solvers import rAIdiologistSolverCFG as _rAIdiologistSolverCFG, rAIdiologistInferencer as _rAIdiologistInferencer
    rAIdiologistSolverCFG = _rAIdiologistSolverCFG
    rAIdiologistInferencer = _rAIdiologistInferencer
    from rAIdiologist.config.network.rAIdiologist import create_rAIdiologist_v5_1 as _create_rAIdiologist_v5_1
    create_rAIdiologist_v5_1 = _create_rAIdiologist_v5_1
    from rAIdiologist.rai_controller import rAIController as _rAIController
    rAIController = _rAIController
    from pytorch_med_imaging.pmi_data_loader import PMITorchioDataLoader as _PMITorchioDataLoader, PMITorchioDataLoaderCFG as _PMITorchioDataLoaderCFG
    PMITorchioDataLoader = _PMITorchioDataLoader
    PMITorchioDataLoaderCFG = _PMITorchioDataLoaderCFG
    from pytorch_med_imaging.controller import PMIControllerCFG as _PMIControllerCFG
    PMIControllerCFG = _PMIControllerCFG


# ---------------------------------------------------------------------------
# Static asset paths (bundled with the respective packages)
# ---------------------------------------------------------------------------
_LOCTEXTHIST_ASSETS = _ROOT / 'localisation_module' / 'loctexthist' / 'cli' / 'assets'
_RAI_TRANSFORM_INF = (
    _ROOT / 'discrimination_module' / 'rAIdiologist' / 'config' / 'rAIdiologist_transform_inf.yaml'
)
_DEFAULT_MODELS_DIR = _ROOT / 'models_weights'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_dicom_file(p: Path) -> bool:
    """True for ``.dcm`` / ``.ima`` files (case-insensitive) or files with ``DICM`` magic at offset 128."""
    name = p.name.lower()
    if name.endswith(('.nii', '.nii.gz', '.zip')):
        return False
    if p.suffix.lower() in ('.dcm', '.ima'):
        return True
    try:
        if not p.is_file() or p.stat().st_size < 132:
            return False
        with open(p, 'rb') as f:
            f.seek(128)
            return f.read(4) == b'DICM'
    except OSError:
        return False


def _is_dicom_dir(path: Path) -> bool:
    try:
        return any(
            p.is_file() and not p.name.startswith('.') and _is_dicom_file(p)
            for p in path.rglob('*')
        )
    except OSError:
        return False


def _resolve_norm_states(models_dir: Path, sequence: str) -> Path:
    """Resolve the normaliser state directory for ``sequence`` under ``models_dir``."""
    seq = (sequence or 'T2WFS').strip()
    if seq == 'T2WFS':
        primary = models_dir / 'Normalization-T2w-fs'
        if primary.is_dir():
            return primary
        fallback = models_dir / 'norm_states' / 'T2WFS'
        if fallback.is_dir():
            return fallback
        raise click.UsageError(
            f"Normalization states for sequence 'T2WFS' not found at {primary} or {fallback}."
        )
    target = models_dir / 'norm_states' / seq
    if target.is_dir():
        return target
    raise click.UsageError(
        f"Normalization states for sequence '{seq}' not found at {target}."
    )


def _make_fallback_probmap(nyul_dir: Path, huang_dir: Path, logger: MNTSLogger) -> None:
    """Create binary tissue masks from > 0 thresholding when HuangThresholding is absent."""
    _import_pipeline_deps()
    logger.warning(
        "HuangThresholding directory not found; generating tissue masks via threshold > 0."
    )
    huang_dir.mkdir(parents=True, exist_ok=True)
    for f in nyul_dir.glob('*.nii.gz'):
        im = sitk.ReadImage(str(f))
        mask = sitk.Cast(im > 0, sitk.sitkUInt8)
        sitk.WriteImage(mask, str(huang_dir / f.name))



# ---------------------------------------------------------------------------
# Pipeline step functions
# ---------------------------------------------------------------------------

def run_normalize(
    input_dir: Path,
    output_dir: Path,
    norm_graph: Path,
    norm_states: Path,
    logger: MNTSLogger,
    debug: bool = False,
) -> Tuple[Path, Path]:
    """Intensity-normalise NIfTI images and generate tissue probability maps."""
    _import_pipeline_deps()
    output_dir.mkdir(parents=True, exist_ok=True)
    nii_dir = input_dir

    if _is_dicom_dir(nii_dir):
        logger.info("{:-^80}".format(" DICOM → NIfTI Conversion "))
        nii_out = output_dir / 'nii_input'
        nii_out.mkdir(exist_ok=True)
        a = SimpleNamespace(
            input=str(nii_dir),
            output=str(nii_out),
            depth=1,
            idglobber=None,
            num_workers=1,
            check_image_type_tag=False,
            dump_dicom_tags=False,
            debug=False,
            prefix='',
            idlist=None,
            usefname=False,
            usepid=False,
            addtime=False,
            regex_replace=None,
            custom_filename_format=None,
            glob_id_from_directory=False,
            log=False,
            verbose=False
        )
        dicom2nii(a, logger)
        nii_dir = nii_out
        logger.info(f"Converted DICOM → NIfTI: {nii_dir}")

    if debug:
        debug_dir = output_dir / 'debug_input'
        debug_dir.mkdir(exist_ok=True)
        for i, f in enumerate(sorted(nii_dir.glob('*.nii.gz'))):
            if i >= 3:
                break
            shutil.copy2(f, debug_dir / f.name)
        nii_dir = debug_dir
        logger.info("Debug mode: limited to first 3 cases.")

    nyul_dir  = output_dir / 'NyulNormalizer'
    huang_dir = output_dir / 'HuangThresholding'

    logger.info("{:-^80}".format(" Intensity Normalisation "))
    norm = NPCSegmentPreprocesser(norm_graph, state_dir=norm_states)
    norm.input_dir  = nii_dir
    norm.output_dir = output_dir
    norm.exec()
    logger.info("Normalisation complete.")

    if not huang_dir.is_dir():
        _make_fallback_probmap(nyul_dir, huang_dir, logger)

    return nyul_dir, huang_dir



def run_localize(
    input_dir: Path,
    probmap_dir: Optional[Path],
    output_dir: Path,
    seg_cfg,
    logger: MNTSLogger,
    models_dir: Path = _DEFAULT_MODELS_DIR,
    sequence: str = 'T2WFS',
    t_start: Optional[float] = None,
    debug: bool = False,
    id_file: Optional[Path] = None,
    id_globber: Optional[str] = None,
    id_list: Optional[str] = None,
    keep_intermediate_segments: bool = False,
    skip_post_processing: bool = False,
    inference_resample_to_origin: bool = False,
    resume: bool = False,
    cleanup_progress: bool = False,
) -> Path:
    """Run NPC tumour localisation (coarse → grow → fine segmentation + post-processing)."""
    _import_pipeline_deps()
    if t_start is None:
        t_start = time.time()

    output_dir.mkdir(parents=True, exist_ok=True)

    if probmap_dir is None:
        fallback = output_dir / '_probmap_fallback'
        _make_fallback_probmap(input_dir, fallback, logger)
        probmap_dir = fallback

    logger.info("{:-^80}".format(" NPC Tumour Localisation "))

    run_inference_pipeline(
        cfg=seg_cfg,
        debug=debug,
        id_file=id_file,
        id_globber=id_globber,
        id_list=id_list,
        inference=True,
        inference_resample_to_origin=inference_resample_to_origin,
        input_dir=input_dir,
        keep_intermediate_segments=keep_intermediate_segments,
        main_logger=logger,
        models_dir=models_dir,
        output_dir=output_dir,
        sequence=sequence,
        skip_norm=True,
        skip_post_processing=skip_post_processing,
        t_start=t_start,
        resume=resume,
        cleanup_progress=cleanup_progress,
        input_probmap_dir=probmap_dir,
    )
    return output_dir



def run_discrimination(
    input_dir: Path,
    probmap_dir: Path,
    output_dir: Path,
    checkpoint: Path,
    id_globber: str,
    id_list: Optional[str],
    logger: MNTSLogger,
    dual_crop: bool = False,
    lr_merge: bool = False,
) -> None:
    """Run rAIdiologist inference with self-attention / playback maps enabled."""
    _import_pipeline_deps()
    logger.info("{:-^80}".format(" rAIdiologist Discrimination "))

    # PMI controller accepts id_list as None, a list, or a file path in inference mode.
    # A plain CSV string like "1000,1001" is not supported — convert to list.
    pmi_id_list: Optional[List] = None
    if id_list is not None:
        p = Path(id_list)
        if p.is_file():
            pmi_id_list = str(p)  # keep as file path; PMI handles INI/txt
        else:
            pmi_id_list = [s.strip() for s in id_list.split(',') if s.strip()]

    n_workers = max(1, (os.cpu_count() or 4) * 3 // 4)

    data_loader_cfg = PMITorchioDataLoaderCFG(
        input_data={
            'input': str(input_dir),
            'probmap': str(probmap_dir),
        },
        input_dtypes={'probmap': 'uint8'},
        master_data_key='input',
        augmentation=str(_RAI_TRANSFORM_INF),
        id_globber=id_globber,
        ignore_missing_ids=True,
        sampler='weighted',
        sampler_kwargs=dict(patch_size=[320, 320, 25]),
        tio_queue_kwargs=dict(
            max_length=15,
            samples_per_volume=1,
            num_workers=n_workers,
            shuffle_subjects=False,
            shuffle_patches=False,
            start_background=True,
            verbose=True,
        ),
    )

    solver_cfg = rAIdiologistSolverCFG(
        net=create_rAIdiologist_v5_1(rai_dual_crop_inference=dual_crop),
        batch_size=8,
        unpack_key_inference=['input'],
        rAI_inf_save_playbacks=True,
        rAI_fixed_mode=-1,
        rAI_lr_merge=lr_merge,
    )

    controller_cfg = PMIControllerCFG(
        run_mode='inference',
        fold_code=None,
        id_list=pmi_id_list,
        cp_load_dir=str(checkpoint),
        output_dir=str(output_dir),
        log_dir=str(output_dir / 'rAIdiologist.log'),
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        controller = rAIController(controller_cfg)
        controller.inferencer_cls = rAIdiologistInferencer
        controller.data_loader_cls = PMITorchioDataLoader
        controller.solver_cfg = solver_cfg
        controller.data_loader_cfg = data_loader_cfg
        controller.exec()



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """NPC screening pipeline tools."""


# ── normalize ───────────────────────────────────────────────────────────────

@cli.command('normalize')
@click.argument('input-dir',  type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--models-dir',
              default=lambda: str(_DEFAULT_MODELS_DIR),
              show_default=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Root directory containing normalizer states.")
@click.option('--sequence',
              default='T2WFS', show_default=True,
              type=click.Choice(['T2WFS', 'T1W', 'CET1W', 'CET1WFS'], case_sensitive=True),
              help="MRI sequence type; selects the normaliser state subdirectory.")
@click.option('--debug', is_flag=True,
              help="Limit processing to the first three cases.")
def normalize_cmd(
    input_dir: Path,
    output_dir: Path,
    models_dir: Path,
    sequence: str,
    debug: bool,
) -> None:
    """Intensity-normalise NIfTI (or DICOM) images and generate tissue masks.

    INPUT_DIR   Directory of .nii.gz files (or DICOM series).
    OUTPUT_DIR  Where NyulNormalizer/ and HuangThresholding/ are written.
    """
    _import_pipeline_deps()
    output_dir.mkdir(parents=True, exist_ok=True)
    with MNTSLogger(str(output_dir / 'normalize.log'), 'npc_normalize',
                    verbose=True, keep_file=True, log_level='debug') as logger:
        MNTSLogger.set_global_verbosity(True)
        norm_graph  = _LOCTEXTHIST_ASSETS / 'normalization_t2w.yaml'
        norm_states = _resolve_norm_states(models_dir, sequence)
        logger.info(f"Normalization graph : {norm_graph}")
        logger.info(f"Normalization states: {norm_states}")
        run_normalize(input_dir, output_dir, norm_graph, norm_states, logger, debug=debug)
        logger.info(f"Outputs written to {output_dir}")


# ── localize ─────────────────────────────────────────────────────────────────

@cli.command('localize')
@click.argument('input-dir',  type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--models-dir',
              default=lambda: str(_DEFAULT_MODELS_DIR),
              show_default=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Directory containing model checkpoints and normalization states.")
@click.option('--probmap-dir', default=None,
              type=click.Path(file_okay=False, path_type=Path),
              help="Pre-computed tissue masks (HuangThresholding). "
                   "Auto-derived from INPUT_DIR/../HuangThresholding or generated when absent.")
@click.option('--run-norm', is_flag=True,
              help="Run intensity normalisation on INPUT_DIR before localisation. "
                   "Mutually exclusive with --probmap-dir.")
@click.option('--id-list', default=None, type=str,
              help="Comma-separated case IDs, or path to a .txt/.ini file.")
@click.option('--id-file', default=None, type=click.Path(),
              help="Path to a .ini (testing section) or .txt (one ID per line) file.")
@click.option('--id-globber', default=r'^[a-zA-Z]{0,5}[0-9]+', show_default=True, type=str,
              help="Regex to extract case IDs from filenames.")
@click.option('--sequence', default='T2WFS',
              type=click.Choice(['T2WFS', 'T1W', 'CET1W', 'CET1WFS'], case_sensitive=True),
              show_default=True,
              help="MRI sequence type; selects normaliser states and checkpoint.")
@click.option('--skip-post-process', is_flag=True,
              help="Skip post-processing (edge smoothing, island removal).")
@click.option('--keep-intermediate-segments', is_flag=True,
              help="Copy coarse/fine/normalised intermediates into output-dir.")
@click.option('--inference-resample-to-origin', is_flag=True,
              help="Resample output segmentations back to the original input space.")
@click.option('--resume', is_flag=True,
              help="Resume from a previous interrupted run.")
@click.option('--cleanup-progress', is_flag=True,
              help="Delete saved progress state and start fresh.")
@click.option('--debug', is_flag=True,
              help="Limit processing to the first two cases.")
def localize_cmd(
    input_dir: Path,
    output_dir: Path,
    models_dir: Path,
    probmap_dir: Optional[Path],
    run_norm: bool,
    id_list: Optional[str],
    id_file: Optional[str],
    id_globber: Optional[str],
    sequence: str,
    skip_post_process: bool,
    keep_intermediate_segments: bool,
    inference_resample_to_origin: bool,
    resume: bool,
    cleanup_progress: bool,
    debug: bool,
) -> None:
    """Localise NPC tumour: coarse segmentation → grow → fine segmentation → post-processing.

    By default INPUT_DIR is expected to contain NyulNormalizer-normalised .nii.gz files.
    Use --run-norm to normalise raw (or DICOM) input first.

    INPUT_DIR   Normalised images (or raw / DICOM with --run-norm).
    OUTPUT_DIR  Where segmentation .nii.gz results are written.
    """
    import logging

    if run_norm and probmap_dir is not None:
        raise click.UsageError("--run-norm and --probmap-dir are mutually exclusive.")

    _import_pipeline_deps()
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with MNTSLogger(str(output_dir / 'localize.log'), 'npc_localize',
                    verbose=True, keep_file=True, log_level='debug') as logger:
        MNTSLogger.set_global_verbosity(True)

        # Suppress duplicate log output from sub-loggers
        logger_dict = logging.Logger.manager.loggerDict
        formatter = logging.Formatter(MNTSLogger.log_format)
        for _name, _inst in logger_dict.items():
            if isinstance(_inst, logging.Logger):
                for handler in _inst.handlers:
                    handler.setFormatter(formatter)

        nyul_dir = input_dir
        pmap_dir = probmap_dir

        if run_norm:
            norm_graph  = _LOCTEXTHIST_ASSETS / 'normalization_t2w.yaml'
            norm_states = _resolve_norm_states(models_dir, sequence)
            norm_out    = output_dir / 'normalized'
            logger.info(f"Running normalisation on {input_dir} → {norm_out}")
            nyul_dir, pmap_dir = run_normalize(
                input_dir, norm_out, norm_graph, norm_states, logger, debug=debug
            )
        elif pmap_dir is None:
            candidate = input_dir.parent / 'HuangThresholding'
            if candidate.is_dir():
                logger.info(f"Auto-detected probmap dir: {candidate}")
                pmap_dir = candidate

        cfg = NPCSegmentControllerCFG()
        cfg.sequence   = sequence
        cfg.verbose    = False
        cfg.run_mode   = 'inference'
        cfg.models_dir = str(models_dir)

        run_localize(
            input_dir=nyul_dir,
            probmap_dir=pmap_dir,
            output_dir=output_dir,
            seg_cfg=cfg,
            logger=logger,
            models_dir=models_dir,
            sequence=sequence,
            t_start=t_start,
            debug=debug,
            id_file=Path(id_file) if id_file else None,
            id_globber=id_globber,
            id_list=id_list,
            keep_intermediate_segments=keep_intermediate_segments,
            skip_post_processing=skip_post_process,
            inference_resample_to_origin=inference_resample_to_origin,
            resume=resume,
            cleanup_progress=cleanup_progress,
        )


# ── discriminate ─────────────────────────────────────────────────────────────

@cli.command('discriminate')
@click.argument('input-dir',   type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('probmap-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir',  type=click.Path(file_okay=False, path_type=Path))
@click.option('--checkpoint',
              required=True,
              type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
              help="Path to the rAIdiologist .pt checkpoint file.")
@click.option('--id-globber',
              default=r'^[a-zA-Z]{0,5}[0-9]+',
              show_default=True,
              help="Regex to extract case IDs from filenames.")
@click.option('--id-list',
              default=None, type=str,
              help="Comma-separated case IDs, or path to a .txt/.ini file.")
@click.option('--dual-crop/--no-dual-crop', default=False, show_default=True,
              help="D1 Approach 1a: locked (0,0) score + 2-pass ±16 px replicate-padded Exact-RF attention.")
@click.option('--lr-merge/--no-lr-merge', default=False, show_default=True,
              help="Patient L<->R mirror merge (symmetric TTA): averages original & mirrored logits and flip-aligned attention maps. Works with both Original and D1.")
def discriminate_cmd(
    input_dir: Path,
    probmap_dir: Path,
    output_dir: Path,
    checkpoint: Path,
    id_globber: str,
    id_list: Optional[str],
    dual_crop: bool,
    lr_merge: bool,
) -> None:
    """Run rAIdiologist discrimination and generate self-attention playback maps.

    INPUT_DIR    Nyul-normalised .nii.gz images.
    PROBMAP_DIR  Segmentation .nii.gz files from the ``localize`` step.
    OUTPUT_DIR   Where results.csv and SelfAttention/ maps are written.
    """
    _import_pipeline_deps()
    output_dir.mkdir(parents=True, exist_ok=True)
    with MNTSLogger(str(output_dir / 'discriminate.log'), 'npc_discriminate',
                    verbose=True, keep_file=True, log_level='debug') as logger:
        MNTSLogger.set_global_verbosity(True)

        resolved_id_list = None
        if id_list is not None:
            p = Path(id_list)
            resolved_id_list = str(p) if p.exists() else id_list

        run_discrimination(
            input_dir=input_dir,
            probmap_dir=probmap_dir,
            output_dir=output_dir,
            checkpoint=checkpoint,
            id_globber=id_globber,
            id_list=resolved_id_list,
            logger=logger,
            dual_crop=dual_crop,
            lr_merge=lr_merge,
        )
        logger.info(f"Discrimination results → {output_dir}")



# ── pipeline ─────────────────────────────────────────────────────────────────

@cli.command('pipeline')
@click.argument('input-dir',  type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--models-dir',
              default=lambda: str(_DEFAULT_MODELS_DIR),
              show_default=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Root directory containing model checkpoints and normalizer states.")
@click.option('--rai-checkpoint',
              required=True,
              type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
              help="Path to the rAIdiologist .pt checkpoint file.")
@click.option('--id-globber',
              default=r'^[a-zA-Z]{0,5}[0-9]+',
              show_default=True,
              help="Regex to extract case IDs from filenames.")
@click.option('--id-list',
              default=None,
              type=str,
              help="Comma-separated case IDs, or path to a .txt/.ini file with IDs to process.")
@click.option('--sequence',
              default='T2WFS',
              show_default=True,
              type=click.Choice(['T2WFS', 'T1W', 'CET1W', 'CET1WFS'], case_sensitive=True),
              help="MRI sequence type; selects the normaliser states and segmentation checkpoint.")
@click.option('--skip-norm', is_flag=True,
              help="Skip intensity normalisation (input must already be NyulNormalizer-normalised).")
@click.option('--keep-intermediate', is_flag=True,
              help="Copy coarse/fine segmentation and normalised images into output-dir.")
@click.option('--debug', is_flag=True,
              help="Limit processing to the first three cases (quick sanity check).")
@click.option('--dual-crop/--no-dual-crop', default=False, show_default=True,
              help="D1 Approach 1a: locked (0,0) score + 2-pass ±16 px replicate-padded Exact-RF attention.")
@click.option('--lr-merge/--no-lr-merge', default=False, show_default=True,
              help="Patient L<->R mirror merge (symmetric TTA): averages original & mirrored logits and flip-aligned attention maps. Works with both Original and D1.")
def pipeline(
    input_dir: Path,
    output_dir: Path,
    models_dir: Path,
    rai_checkpoint: Path,
    id_globber: str,
    id_list: Optional[str],
    sequence: str,
    skip_norm: bool,
    keep_intermediate: bool,
    debug: bool,
    dual_crop: bool,
    lr_merge: bool,
) -> None:
    """End-to-end NPC screening: normalisation → segmentation → discrimination → playback maps.

    INPUT_DIR   Directory of DICOM series or .nii.gz files.
    OUTPUT_DIR  Where all results are written.
    """
    _import_pipeline_deps()
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with MNTSLogger(str(output_dir / 'pipeline.log'), 'npc_pipeline',
                    verbose=True, keep_file=True, log_level='debug') as logger:
        MNTSLogger.set_global_verbosity(True)
        logger.info("{:=^80}".format(" NPC Screening Pipeline "))

        resolved_id_list = None
        if id_list is not None:
            p = Path(id_list)
            resolved_id_list = str(p) if p.exists() else id_list

        norm_graph  = _LOCTEXTHIST_ASSETS / 'normalization_t2w.yaml'
        norm_states = None if skip_norm else _resolve_norm_states(models_dir, sequence)
        seg_ckpt    = models_dir / f'checkpoints/NPC_segment_{sequence}_v1.0.pt'

        logger.info(f"Normalization graph : {norm_graph}")
        logger.info(f"Normalization states: {norm_states if norm_states is not None else '(skipped)'}")
        logger.info(f"Segmentation ckpt   : {seg_ckpt}")
        logger.info(f"rAIdiologist ckpt   : {rai_checkpoint}")
        logger.info(f"rAI transform       : {_RAI_TRANSFORM_INF}")

        with tempfile.TemporaryDirectory() as _tmp:
            tmp = Path(_tmp)
            normed_dir = tmp / 'normed'

            if not skip_norm:
                nyul_dir, huang_dir = run_normalize(
                    input_dir, normed_dir, norm_graph, norm_states, logger, debug)
            else:
                logger.info("Skipping normalisation; symlinking input as NyulNormalizer.")
                normed_dir.mkdir()
                nyul_dir  = normed_dir / 'NyulNormalizer'
                huang_dir = normed_dir / 'HuangThresholding'
                nyul_dir.symlink_to(input_dir.resolve(), target_is_directory=True)
                if not huang_dir.is_dir():
                    _make_fallback_probmap(nyul_dir, huang_dir, logger)

            if keep_intermediate:
                shutil.copytree(nyul_dir.parent, output_dir / 'normalised', dirs_exist_ok=True)

            # ── Steps 3–6: Localisation ────────────────────────────────────
            seg_cfg = NPCSegmentControllerCFG()
            seg_cfg.run_mode   = 'inference'
            seg_cfg.models_dir = str(models_dir)
            seg_cfg.sequence   = sequence

            seg_out_dir = output_dir / 'segmentation'
            run_localize(
                input_dir=nyul_dir,
                probmap_dir=huang_dir,
                output_dir=seg_out_dir,
                seg_cfg=seg_cfg,
                logger=logger,
                models_dir=models_dir,
                sequence=sequence,
                t_start=t_start,
                debug=debug,
                id_globber=id_globber,
                id_list=resolved_id_list,
                keep_intermediate_segments=keep_intermediate,
            )
            logger.info(f"Final segmentation → {seg_out_dir}")

            # ── Step 7: Discrimination ─────────────────────────────────────
            rai_out_dir = output_dir / 'discrimination'
            run_discrimination(
                input_dir=nyul_dir,
                probmap_dir=seg_out_dir,
                output_dir=rai_out_dir,
                checkpoint=rai_checkpoint,
                id_globber=id_globber,
                id_list=resolved_id_list,
                logger=logger,
                dual_crop=dual_crop,
                lr_merge=lr_merge,
            )
            logger.info(f"Discrimination results → {rai_out_dir}")

        elapsed = time.time() - t_start
        logger.info("{:=^80}".format(f" Pipeline Done (Total: {elapsed:.1f}s) "))


# ── batch ────────────────────────────────────────────────────────────────────

def _format_summary_table(rows: List[Dict[str, Any]]) -> str:
    """Format a summary table for stdout."""
    header = f"{'#':<3} {'Case':<30} {'Status':<10} {'P(malig)':<10} {'Prediction':<20} {'Dual':<6} {'LR':<5} {'Device':<8} {'Time(s)':<8}"
    lines = [header]
    for i, r in enumerate(rows, 1):
        case = r['case'][:30]
        status = r['status']
        raw_score = r.get('score')
        if isinstance(raw_score, (float, int)):
            score = f"{raw_score:.4f}"
        elif isinstance(raw_score, str) and raw_score.strip():
            try:
                score = f"{float(raw_score):.4f}"
            except ValueError:
                score = raw_score[:10]
        else:
            score = "-"
        pred = (r.get('prediction') or '-')[:20]
        raw_dual = r.get('dual_crop')
        if isinstance(raw_dual, bool):
            dual = "yes" if raw_dual else "no"
        elif isinstance(raw_dual, str):
            dual = "yes" if raw_dual.strip().lower() == "true" else "no"
        else:
            dual = "no"
        raw_lr = r.get('lr_merge')
        if isinstance(raw_lr, bool):
            lr = "yes" if raw_lr else "no"
        elif isinstance(raw_lr, str):
            lr = "yes" if raw_lr.strip().lower() == "true" else "no"
        else:
            lr = "no"
        device = r.get('device') or '-'
        raw_elapsed = r.get('elapsed_s')
        if isinstance(raw_elapsed, (float, int)):
            elapsed = f"{raw_elapsed:.1f}"
        elif isinstance(raw_elapsed, str) and raw_elapsed.strip():
            try:
                elapsed = f"{float(raw_elapsed):.1f}"
            except ValueError:
                elapsed = raw_elapsed[:8]
        else:
            elapsed = "-"
        
        line = f"{i:<3} {case:<30} {status:<10} {score:<10} {pred:<20} {dual:<6} {lr:<5} {device:<8} {elapsed:<8}"
        lines.append(line)
        if r.get('error'):
            err_text = str(r['error']).replace('\n', ' ')[:60]
            lines.append(f"    Error: {err_text}")
    
    lines.append("-" * len(header))
    ok = sum(1 for r in rows if r['status'] == 'ok')
    failed = sum(1 for r in rows if r['status'] == 'failed')
    skipped = sum(1 for r in rows if r['status'] == 'skipped')
    lines.append(f"{len(rows)} cases: {ok} ok, {failed} failed, {skipped} skipped")
    return "\n".join(lines)


def _is_valid_png(path: Path) -> bool:
    """Return True if path exists, is > 8 bytes, and starts with the PNG magic signature."""
    if not path.is_file() or path.stat().st_size <= 8:
        return False
    try:
        with open(path, 'rb') as f:
            return f.read(8) == b'\x89PNG\r\n\x1a\n'
    except OSError:
        return False


def _inspect_case_state(
    stem: str,
    output_dir: Path,
    localize: bool,
    dual_crop: bool,
    normalize: bool,
    existing_rows: Dict[str, Dict[str, Any]],
    expected_slices: Optional[int] = None,
    *,
    lr_merge: bool = False,
    input_hash: Optional[str] = None,
    checkpoint_hash: Optional[str] = None,
    attention_reduce: Optional[str] = None,
    contour: Optional[bool] = None,
) -> Tuple[bool, bool, Optional[Path]]:
    """
    Return (is_complete, needs_discrimination, precomputed_seg_path).
    """
    import inference_api as api
    if expected_slices is None:
        expected_slices = api.PATCH_SIZE[2] - 1

    case_dir = output_dir / stem
    seg_path = case_dir / 'segmentation.nii.gz'
    grid_path = case_dir / 'attention_grid.png'
    attn_dir = case_dir / 'attention'
    meta_path = case_dir / '.case_meta.json'

    meta: Optional[Dict[str, Any]] = None
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError):
            meta = None

    row = existing_rows.get(stem)

    # Check if input content or normalisation setting changed -> invalidates segmentation too
    input_mismatch = False
    if input_hash is not None:
        recorded_input_hash = meta.get('input_hash') if meta is not None else (row.get('input_hash') if row else None)
        if recorded_input_hash and recorded_input_hash != input_hash:
            input_mismatch = True

    norm_mismatch = False
    if meta is not None and 'normalized' in meta:
        if bool(meta.get('normalized')) != bool(normalize):
            norm_mismatch = True
    elif row and row.get('normalized') in ('true', 'false'):
        if row.get('normalized') != ('true' if normalize else 'false'):
            norm_mismatch = True

    # 1. Step 2 (Localisation)
    valid_seg = False
    if localize:
        if not input_mismatch and not norm_mismatch and seg_path.is_file() and seg_path.stat().st_size > 0:
            try:
                import SimpleITK as sitk
                reader = sitk.ImageFileReader()
                reader.SetFileName(str(seg_path))
                reader.ReadImageInformation()
                if reader.GetDimension() == 3:
                    valid_seg = True
            except Exception:
                pass
    else:
        valid_seg = True # Not needed

    # 2. Step 3 (Discrimination + PNGs + CSV + Metadata)
    valid_pngs = False
    if _is_valid_png(grid_path) and attn_dir.is_dir():
        expected_paths = [attn_dir / f'slice_{k:02d}.png' for k in range(expected_slices)]
        if expected_slices > 0 and all(_is_valid_png(p) for p in expected_paths):
            valid_pngs = True

    row_lr = row.get('lr_merge', 'false') if row else ''
    valid_csv = (
        bool(row) and row.get('status') == 'ok' and
        row.get('dual_crop') == ('true' if dual_crop else 'false') and
        row_lr == ('true' if lr_merge else 'false') and
        row.get('localized') == ('true' if localize else 'false') and
        row.get('normalized') == ('true' if normalize else 'false')
    )

    valid_meta = True
    if input_mismatch or norm_mismatch:
        valid_meta = False
    elif meta is not None:
        if (
            meta.get('dual_crop') != bool(dual_crop)
            or bool(meta.get('lr_merge', False)) != bool(lr_merge)
            or meta.get('localized') != bool(localize)
            or meta.get('normalized') != bool(normalize)
        ):
            valid_meta = False
        if input_hash is not None and meta.get('input_hash') != input_hash:
            valid_meta = False
        if checkpoint_hash is not None and meta.get('checkpoint_hash') != checkpoint_hash:
            valid_meta = False
        if attention_reduce is not None and meta.get('attention_reduce') != attention_reduce:
            valid_meta = False
        if contour is not None and meta.get('contour') != bool(contour):
            valid_meta = False
    elif any(v is not None for v in (checkpoint_hash, attention_reduce, contour)):
        valid_meta = False

    if valid_seg and valid_pngs and valid_csv and valid_meta:
        return True, False, (seg_path if localize else None)
    if valid_seg:
        return False, True, (seg_path if localize else None)
    return False, True, None


def _merged_resume_rows(
    current_rows: List[Dict[str, Any]],
    prior_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Preserve unvisited prior rows when writing incrementally during --resume."""
    if not prior_rows:
        return current_rows
    visited_stems = {r.get('stem') for r in current_rows if r.get('stem')}
    visited_non_stem_cases = {r.get('case') for r in current_rows if not r.get('stem') and r.get('case')}
    tail = [
        r for r in prior_rows
        if (r.get('stem') and r.get('stem') not in visited_stems)
        or (not r.get('stem') and r.get('case') not in visited_non_stem_cases)
    ]
    return list(current_rows) + tail


def _write_case_meta(case_dir: Path, meta: Dict[str, Any]) -> None:
    """Atomically write per-case resume metadata JSON."""
    meta_path = case_dir / '.case_meta.json'
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', dir=str(case_dir), delete=False, encoding='utf-8'
        ) as f:
            tmp_path = Path(f.name)
            json.dump(meta, f, indent=2, sort_keys=True)
        os.replace(tmp_path, meta_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _write_results_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    """Write results to a CSV file atomically."""
    fieldnames = [
        'case', 'stem', 'input', 'status', 'score', 'prediction', 'decision_threshold',
        'input_kind', 'normalized', 'localized', 'dual_crop', 'lr_merge', 'device', 'elapsed_s',
        'input_hash', 'segmentation_path', 'attention_grid_path', 'attention_slices_dir',
        'warnings', 'error'
    ]

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', dir=str(path.parent), delete=False, newline='', encoding='utf-8') as f:
            tmp_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                row = r.copy()
                for k, v in row.items():
                    if isinstance(v, bool):
                        row[k] = 'true' if v else 'false'
                    elif isinstance(v, float) and k == 'score':
                        row[k] = f"{v:.4f}"
                    elif v is None:
                        row[k] = ''
                writer.writerow({k: row.get(k, '') for k in fieldnames})
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


@cli.command('batch')
@click.argument('inputs', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--checkpoint', required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="rAIdiologist checkpoint, e.g. `models_weights/rAIdiologist_B01.pt` (NDA-gated; see models_weights/instructions-to-obtain-model-weights.md).")
@click.option('--models-dir', type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Directory with `Normalization-T2w-fs/` and `checkpoints/NPC_segment_T2WFS_v1.0.pt`, e.g. `models_weights/`. Required unless both --skip-normalization and --skip-localization are set.")
@click.option('-o', '--output-dir', type=click.Path(file_okay=False, path_type=Path), default='npc_batch_output', show_default=True,
              help="Created if missing. Existing per-case outputs and results.csv are overwritten.")
@click.option('--skip-normalization', is_flag=True, help="NIfTI only: inputs are already Nyul-normalised. DICOM is always converted and normalised.")
@click.option('--skip-localization', is_flag=True, help="Skip tumour segmentation; centre-crop instead (no mask, no contour).")
@click.option('--dual-crop/--no-dual-crop', default=False, show_default=True, help="D1 Approach 1a: locked (0,0) score + 2-pass ±16 px replicate-padded Exact-RF attention.")
@click.option('--lr-merge/--no-lr-merge', default=False, show_default=True, help="Patient L<->R mirror merge (symmetric TTA): averages original & mirrored logits and flip-aligned attention maps. Works with both Original and D1.")
@click.option('--device', type=click.Choice(['auto', 'cpu', 'cuda', 'mps']), default='auto', show_default=True)
@click.option('--all-series', is_flag=True, help="Score every T2w-fs series of each DICOM input as its own case.")
@click.option('--series-uid', type=str, help="Score only this SeriesInstanceUID in each DICOM input.")
@click.option('--include-non-t2w-fs', is_flag=True, help="With --all-series: also score non-T2w-fs series (with a warning).")
@click.option('--no-cache', is_flag=True, help="Bypass the preprocessing/result caches (no read, no write).")
@click.option('--clear-cache', is_flag=True, help="Clear the preprocessing cache (~/.cache/npc-pipeline/preprocess) before running.")
@click.option('--contour/--no-contour', default=True, show_default=True, help="Draw the tumour contour on attention PNGs (when localisation ran).")
@click.option('--attention-reduce', type=click.Choice(['mean', 'max']), default='mean', show_default=True, help="How attention layers are combined for the PNGs.")
@click.option('--resume', is_flag=True, help="Resume from a previous interrupted run by inspecting output-dir and results.csv.")
def batch_cmd(
    inputs: Tuple[Path, ...],
    checkpoint: Path,
    models_dir: Optional[Path],
    output_dir: Path,
    skip_normalization: bool,
    skip_localization: bool,
    dual_crop: bool,
    lr_merge: bool,
    device: str,
    all_series: bool,
    series_uid: Optional[str],
    include_non_t2w_fs: bool,
    no_cache: bool,
    clear_cache: bool,
    contour: bool,
    attention_reduce: str,
    resume: bool,
) -> None:
    """Batch process multiple NPC screening cases with UI-parity features."""
    import inference_api as api

    # 1. Validation
    if series_uid and all_series:
        raise click.UsageError("--series-uid and --all-series are mutually exclusive.")
    if include_non_t2w_fs and not all_series:
        raise click.UsageError("--include-non-t2w-fs requires --all-series.")
    
    needs_models = not (skip_normalization and skip_localization)
    if needs_models and not models_dir:
        raise click.UsageError("--models-dir (e.g. models_weights/) is required unless both --skip-normalization and --skip-localization are set.")

    if models_dir:
        if not skip_localization:
            seg_cp = models_dir / 'checkpoints' / 'NPC_segment_T2WFS_v1.0.pt'
            if not seg_cp.exists():
                raise click.UsageError(f"Segmentation checkpoint not found at {seg_cp}. Pass --skip-localization to proceed without it.")
        if not skip_normalization:
            norm_dir = models_dir / 'Normalization-T2w-fs'
            if not norm_dir.is_dir():
                raise click.UsageError(f"Normalization states not found at {norm_dir}.")

    if clear_cache:
        api.clear_all_caches()

    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Input grouping
    # Groups: List[Tuple[label, List[Path], is_dicom]]
    groups = []
    nifti_group = []
    dicom_group = []
    
    for p in inputs:
        if p.is_dir():
            groups.append((p.name, [p], _is_dicom_dir(p))) # API detects kind
        elif p.suffix.lower() == '.zip':
            groups.append((p.stem, [p], False))
        elif p.name.lower().endswith(('.nii', '.nii.gz')):
            nifti_group.append(p)
        elif _is_dicom_file(p):
            dicom_group.append(p)
        else:
            groups.append((p.name, [p], False))

    if nifti_group:
        groups.append(("NIfTI files", nifti_group, False))
    if dicom_group:
        # Label by common parent
        label = dicom_group[0].parent.name if dicom_group else "DICOM files"
        groups.append((label, dicom_group, True))

    has_dicom_group = any(is_dicom for _, _, is_dicom in groups)
    if has_dicom_group:
        if not models_dir:
            raise click.UsageError(
                "DICOM input is always converted and normalised; pass --models-dir with Normalization-T2w-fs/."
            )
        norm_dir = models_dir / 'Normalization-T2w-fs'
        if not norm_dir.is_dir():
            raise click.UsageError(f"Normalization states not found at {norm_dir}.")

    # 3. Processing
    checkpoint_hash = api.get_file_hash(checkpoint)
    results_rows = []
    prior_rows: List[Dict[str, Any]] = []
    existing_rows_by_stem = {}
    results_csv_path = output_dir / 'results.csv'
    if resume and results_csv_path.exists():
        try:
            with open(results_csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for r in reader:
                    prior_rows.append(r)
                    if r.get('stem'):
                        existing_rows_by_stem[r['stem']] = r
        except Exception as e:
            click.echo(f"Warning: could not read existing results.csv for resume: {e}", err=True)

    def _flush_csv() -> None:
        rows_to_write = _merged_resume_rows(results_rows, prior_rows) if resume else results_rows
        _write_results_csv(rows_to_write, results_csv_path)

    used_stems = set()
    resumed_count = 0

    for label, paths, is_dicom in groups:
        click.echo(f"Processing group: {label}", err=True)
        
        # Handle DICOM validation for skips
        if is_dicom and (not models_dir or not (models_dir / 'Normalization-T2w-fs').is_dir()):
            row = {
                'case': label, 'status': 'failed', 'input': " ".join(str(p) for p in paths),
                'error': "DICOM input is always converted and normalised; pass --models-dir with Normalization-T2w-fs/"
            }
            results_rows.append(row)
            _flush_csv()
            continue

        try:
            # Discovery + streaming phase: keep tmp_dir alive while extracted zip files are processed
            tmp_dir = Path(tempfile.mkdtemp(prefix="npc_batch_scout_"))
            try:
                kind, files = api.detect_input(paths, tmp_dir / "expand")
                if kind == "dicom" and (not models_dir or not (models_dir / 'Normalization-T2w-fs').is_dir()):
                    row = {
                        'case': label, 'status': 'failed', 'input': " ".join(str(p) for p in paths),
                        'error': "DICOM input is always converted and normalised; pass --models-dir with Normalization-T2w-fs/"
                    }
                    results_rows.append(row)
                    _flush_csv()
                    continue

                cases = []
                skipped_series = []
                if kind == "dicom":
                    if all_series:
                        series = api.list_dicom_series(files, tmp_dir / "scan")
                        for s in series:
                            name = f"{s.description or 'series'} (#{s.series_number or '?'})"
                            if s.is_t2w_fs or include_non_t2w_fs:
                                cases.append((name, s.files, s.uid, not s.is_t2w_fs))
                            else:
                                skipped_series.append((name, "Skipped: series not identified as T2w-fs "
                                                             "(the model is trained on T2w-fs images)."))
                        if not cases:
                            raise api.InputError("No T2w-fs series found in the upload. Select a series explicitly or allow "
                                                 "non-T2w-fs series.")
                    else:
                        cases = [("DICOM series", files, series_uid, False)]
                else:
                    names = [f.name for f in files]
                    cases = [(f"{f.parent.name}/{f.name}" if names.count(f.name) > 1 else f.name, [f], None, False)
                             for f in files]

                effective_normalize = (kind == 'dicom') or (not skip_normalization)

                for name, case_files, uid, non_t2w in cases:
                    # Case naming
                    case_name = name
                    if all_series and kind == 'dicom':
                        case_name = f"{label}/{name}"
                    elif kind == 'dicom' and not all_series:
                        case_name = label
                    
                    # Stem sanitization (derive from case_name, never generic "DICOM series")
                    stem_base = case_name
                    lower_base = stem_base.lower()
                    if lower_base.endswith('.nii.gz'):
                        stem_base = stem_base[:-7]
                    elif lower_base.endswith('.nii'):
                        stem_base = stem_base[:-4]
                    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem_base).strip("._") or "case"
                    
                    # De-duplicate stem
                    orig_stem = stem
                    counter = 2
                    while stem in used_stems:
                        stem = f"{orig_stem}_{counter}"
                        counter += 1
                    used_stems.add(stem)

                    case_input_hash = (
                        api.get_series_hash(case_files) if kind == 'dicom'
                        else api.get_file_hash(case_files[0])
                    )

                    # Resume check
                    is_complete, needs_disc, precomputed_seg = False, True, None
                    if resume:
                        is_complete, needs_disc, precomputed_seg = _inspect_case_state(
                            stem, output_dir, not skip_localization, dual_crop, effective_normalize,
                            existing_rows_by_stem,
                            lr_merge=lr_merge,
                            input_hash=case_input_hash,
                            checkpoint_hash=checkpoint_hash,
                            attention_reduce=attention_reduce,
                            contour=contour,
                        )
                    
                    if is_complete:
                        resumed_count += 1
                        old_row = existing_rows_by_stem[stem]
                        row = {k: old_row.get(k, '') for k in old_row}
                        results_rows.append(row)
                        click.echo(f"Resumed case: {case_name} ({stem})", err=True)
                        continue

                    # Run inference for this single case
                    res = None
                    try:
                        res = api.run_inference(
                            case_files,
                            normalize=not skip_normalization,
                            localize=not skip_localization,
                            rai_dual_crop_inference=dual_crop,
                            lr_merge=lr_merge,
                            with_attention=True,
                            device=device,
                            checkpoint=checkpoint,
                            models_dir=models_dir,
                            series_uid=uid,
                            progress=lambda frac, msg: click.echo(f"[{frac:4.0%}] {case_name}: {msg}", err=True),
                            use_cache=not no_cache,
                            cache_results=False,
                            precomputed_seg=precomputed_seg
                        )
                        if non_t2w:
                            from dataclasses import replace
                            res = replace(res, warnings=list(res.warnings) + [
                                "This series was not identified as T2w-fs; the model is trained on T2w-fs images, so "
                                "the score may be unreliable."])
                        
                        row = {
                            'case': case_name,
                            'stem': stem,
                            'input': " ".join(str(p) for p in case_files),
                            'status': 'ok',
                            'normalized': res.normalized,
                            'localized': res.segmentation_image is not None,
                            'dual_crop': res.dual_crop,
                            'lr_merge': bool(getattr(res, 'lr_merge', lr_merge)),
                            'device': res.device,
                            'input_kind': res.input_kind,
                            'input_hash': res.input_hash,
                            'warnings': " | ".join(res.warnings) if res.warnings else "",
                            'score': res.score,
                            'prediction': res.label,
                            'decision_threshold': api.DECISION_THRESHOLD,
                            'elapsed_s': res.elapsed_s,
                        }

                        if dual_crop and not res.dual_crop:
                            row['warnings'] = (row['warnings'] + " | " if row['warnings'] else "") + "Dual-crop requested but not used by model"

                        # Write outputs atomically
                        case_dir = output_dir / stem
                        case_dir.mkdir(parents=True, exist_ok=True)
                        
                        if res.segmentation_image is not None:
                            seg_path = case_dir / 'segmentation.nii.gz'
                            with tempfile.NamedTemporaryFile(suffix=".nii.gz", dir=str(case_dir), delete=False) as tmp:
                                tmp_path = Path(tmp.name)
                            try:
                                api.export_segmentation(res, tmp_path)
                                os.replace(tmp_path, seg_path)
                            except BaseException:
                                tmp_path.unlink(missing_ok=True)
                                raise
                            row['segmentation_path'] = str(seg_path.relative_to(output_dir))
                        
                        from attention_render import save_attention_pngs
                        png_res = save_attention_pngs(
                            res.volume, res.attention, case_dir,
                            segmentation=res.segmentation,
                            reduce=attention_reduce,
                            contour=contour
                        )
                        row['attention_grid_path'] = str(png_res['grid'].relative_to(output_dir))
                        row['attention_slices_dir'] = str(Path(png_res['slices_dir']).relative_to(output_dir))

                        _write_case_meta(case_dir, {
                            'input_hash': case_input_hash,
                            'checkpoint_hash': checkpoint_hash,
                            'dual_crop': bool(res.dual_crop),
                            'lr_merge': bool(getattr(res, 'lr_merge', lr_merge)),
                            'localized': res.segmentation_image is not None,
                            'normalized': bool(res.normalized),
                            'attention_reduce': attention_reduce,
                            'contour': bool(contour),
                        })
                        
                    except api.ModelUnavailableError:
                        raise
                    except Exception as e:
                        row = {
                            'case': case_name, 'stem': stem, 'input': " ".join(str(p) for p in case_files),
                            'status': 'failed', 'error': str(e)
                        }
                    finally:
                        del res
                    results_rows.append(row)
                    _flush_csv()

                for skip_name, skip_msg in skipped_series:
                    case_name = f"{label}/{skip_name}"
                    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", case_name).strip("._") or "case"
                    orig_stem = stem
                    counter = 2
                    while stem in used_stems:
                        stem = f"{orig_stem}_{counter}"
                        counter += 1
                    used_stems.add(stem)
                    results_rows.append({
                        'case': case_name, 'stem': stem, 'input': " ".join(str(p) for p in paths),
                        'status': 'skipped', 'error': skip_msg,
                    })
                    _flush_csv()
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        except api.ModelUnavailableError as e:
            click.echo(f"Fatal error: {e}", err=True)
            _flush_csv()
            click.echo(_format_summary_table(results_rows))
            click.echo(f"Results: {results_csv_path}")
            sys.exit(3)
        except Exception as e:
            results_rows.append({
                'case': label, 'status': 'failed', 'input': " ".join(str(p) for p in paths),
                'error': str(e)
            })
            _flush_csv()
            continue

    # 4. Finalize
    summary = _format_summary_table(results_rows)
    if resumed_count > 0:
        summary = summary.replace(" ok,", f" ok ({resumed_count} resumed),")
    
    click.echo(summary)
    click.echo(f"Results: {results_csv_path}")
    
    if any(r.get('status') == 'failed' for r in results_rows):
        sys.exit(1)


# ---------------------------------------------------------------------------
# PACS subcommands (lazy imports keep CLI startup fast & heavy-stack-free)
# ---------------------------------------------------------------------------

def _pacs_client_for(profile_name: Optional[str], config_path: Optional[Path]):
    from pacs.adapters import create_pacs_client
    from pacs.config import get_pacs_profile

    prof = get_pacs_profile(name=profile_name, config_path=config_path)
    return prof, create_pacs_client(prof)


@cli.group("pacs")
def pacs_group() -> None:
    """Query, retrieve, listen, and screen studies via PACS (DICOMweb / DIMSE)."""


@pacs_group.command("echo")
@click.option("--profile", "profile_name", default=None, help="PACS profile name from config.")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None, help="Path to PACS YAML config.")
@click.option("--json", "as_json", is_flag=True, help="Output result as JSON.")
def pacs_echo(profile_name: Optional[str], config_path: Optional[Path], as_json: bool) -> None:
    """Verify PACS connectivity (C-ECHO / DICOMweb / Orthanc REST)."""
    from dataclasses import asdict
    from pacs.models import PacsError

    try:
        _prof, client = _pacs_client_for(profile_name, config_path)
        res = client.echo()
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(json.dumps(asdict(res), indent=2))
    else:
        status_label = "OK" if res.ok else "FAILED"
        click.echo(f"[{status_label}] profile={res.profile} protocol={res.protocol} latency={res.latency_ms:.1f}ms: {res.message}")

    if not res.ok:
        sys.exit(1)


@pacs_group.command("search")
@click.option("--profile", "profile_name", default=None, help="PACS profile name from config.")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None, help="Path to PACS YAML config.")
@click.option("--patient-id", default="", help="PatientID filter.")
@click.option("--patient-name", default="", help="PatientName filter.")
@click.option("--accession", "accession_number", default="", help="AccessionNumber filter.")
@click.option("--study-date", default="", help="StudyDate filter (YYYYMMDD or range).")
@click.option("--modality", default="MR", help="Modality filter (default: MR).")
@click.option("--scan-position", "--body-part", "body_part_examined", default="", help="Scan position / BodyPartExamined filter (e.g. NECK, HEAD, NASOPHARYNX).")
@click.option("--study-uid", default="", help="When given, list series inside this StudyInstanceUID.")
@click.option("--limit", default=50, show_default=True, type=int, help="Maximum studies to return.")
@click.option("--json", "as_json", is_flag=True, help="Output results as JSON.")
def pacs_search(
    profile_name: Optional[str],
    config_path: Optional[Path],
    patient_id: str,
    patient_name: str,
    accession_number: str,
    study_date: str,
    modality: str,
    body_part_examined: str,
    study_uid: str,
    limit: int,
    as_json: bool,
) -> None:
    """Search PACS studies, or list series for ``--study-uid`` with T2w-fs flags."""
    from dataclasses import asdict
    from pacs.models import PacsError

    try:
        _prof, client = _pacs_client_for(profile_name, config_path)
        if study_uid:
            series = client.find_series(study_uid)
            if as_json:
                click.echo(json.dumps([asdict(s) for s in series], indent=2))
            elif not series:
                click.echo(f"No series found for study {study_uid}.")
            else:
                for s in series:
                    t2_tag = "[T2w-fs]" if s.is_t2w_fs else "[      ]"
                    score_txt = f"{s.t2w_fs_score:>5.1f} {s.rank_tier:<11}"
                    plane_txt = f" | {s.plane}" if s.plane and s.plane != "unknown" else ""
                    contrast_txt = " | +C" if s.is_post_contrast else ""
                    bp_txt = f" | pos={s.body_part_examined}" if s.body_part_examined else ""
                    click.echo(
                        f"{t2_tag} {score_txt} | #{s.series_number or '?':>3} | {s.modality or '?':<4} | "
                        f"n={s.num_instances:>4}{plane_txt}{contrast_txt}{bp_txt} | "
                        f"{s.series_description or '(no description)'} | "
                        f"uid={s.series_instance_uid}"
                    )
            return

        studies = client.find_studies(
            patient_id=patient_id,
            patient_name=patient_name,
            accession_number=accession_number,
            study_date=study_date,
            modality=modality,
            body_part_examined=body_part_examined,
            limit=limit,
        )
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(json.dumps([asdict(st) for st in studies], indent=2))
    elif not studies:
        click.echo("No matching studies found.")
    else:
        for st in studies:
            mods = ",".join(st.modalities) if st.modalities else "?"
            pos = st.body_part_examined or "-"
            pname = st.patient_name or "-"
            click.echo(
                f"{st.study_date or '????????'} | {mods:<6} | pos={pos:<14} | "
                f"pid={st.patient_id or '-':<12} | name={pname:<18} | "
                f"series={st.num_series:>2} | acc={st.accession_number or '-':<12} | "
                f"{st.study_description or '(no description)'} | uid={st.study_instance_uid}"
            )


@pacs_group.command("pull")
@click.argument("study_uid")
@click.option("--series-uid", default="", help="Specific SeriesInstanceUID (defaults to highest-ranked axial non-contrast T2w-fs series).")
@click.option("--profile", "profile_name", default=None, help="PACS profile name from config.")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None, help="Path to PACS YAML config.")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None, help="Persist pulled DICOMs in DIR instead of an ephemeral temp dir.")
@click.option("--screen", is_flag=True, help="Run NPC screening on the pulled series.")
@click.option("--checkpoint", type=click.Path(path_type=Path), default=None, help="rAIdiologist checkpoint path.")
@click.option("--models-dir", type=click.Path(path_type=Path), default=None, help="Directory with Normalization-T2w-fs & segmentation checkpoints.")
@click.option("--dual-crop", is_flag=True, help="Enable D1 Approach 1a enhanced attention (locked (0,0) score + 2-pass ±16 px Exact-RF).")
@click.option("--lr-merge", is_flag=True, help="Enable patient L<->R mirror merge (symmetric TTA). Works with both Original and D1.")
@click.option("--export-dcm", type=click.Path(path_type=Path), default=None, help="Export DICOM Secondary Capture / SEG / PDF into DIR.")
@click.option("--push", is_flag=True, help="Push exported DICOM results back to PACS (requires profile allow_push=True).")
@click.option("--push-pdf", is_flag=True, help="Include Encapsulated PDF report in DICOM export/push.")
@click.option("--push-sc", is_flag=True, help="Include Secondary Capture in DICOM export/push.")
@click.option("--push-seg", is_flag=True, help="Include DICOM SEG in DICOM export/push.")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def pacs_pull(
    study_uid: str,
    series_uid: str,
    profile_name: Optional[str],
    config_path: Optional[Path],
    output_dir: Optional[Path],
    screen: bool,
    checkpoint: Optional[Path],
    models_dir: Optional[Path],
    dual_crop: bool,
    lr_merge: bool,
    export_dcm: Optional[Path],
    push: bool,
    push_pdf: bool,
    push_sc: bool,
    push_seg: bool,
    as_json: bool,
) -> None:
    """Pull a DICOM series from PACS and optionally run NPC screening / DICOM push-back."""
    from pacs.models import PacsError

    try:
        prof, client = _pacs_client_for(profile_name, config_path)
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc

    if push and not prof.allow_push:
        raise click.ClickException(
            f"Refusing --push: profile {prof.name!r} has allow_push=False. "
            "Set allow_push: true in PACS config to opt in."
        )

    if (export_dcm is not None or push) and not screen:
        raise click.ClickException("--export-dcm and --push require --screen.")

    pull_res = None
    try:
        target_series_uid = series_uid.strip()
        if not target_series_uid:
            series_list = client.find_series(study_uid)
            preferred = [
                s for s in series_list
                if s.is_t2w_fs and s.plane not in ("coronal", "sagittal") and not s.is_post_contrast
            ]
            t2_candidates = preferred or [s for s in series_list if s.is_t2w_fs]
            if not t2_candidates:
                raise click.ClickException(
                    f"No T2w-fs series found in study {study_uid}; pass --series-uid explicitly."
                )
            target_series_uid = t2_candidates[0].series_instance_uid

        pull_res = client.pull_series(study_uid, target_series_uid, dest_dir=output_dir)

        payload: dict[str, Any] = {
            "profile": prof.name,
            "study_instance_uid": pull_res.study_instance_uid,
            "series_instance_uid": pull_res.series_instance_uid,
            "num_files": len(pull_res.files),
            "ephemeral": pull_res.ephemeral,
            "dicom_dir": str(pull_res.dicom_dir) if not pull_res.ephemeral else None,
        }

        if screen:
            import inference_api as api

            res = api.run_inference(
                [pull_res.dicom_dir],
                normalize=True,
                localize=True,
                rai_dual_crop_inference=dual_crop,
                lr_merge=lr_merge,
                with_attention=True,
                checkpoint=checkpoint,
                models_dir=models_dir,
                series_uid=target_series_uid,
            )
            payload["screening"] = {
                "case_id": res.case_id,
                "score": res.score,
                "decision": res.decision,
                "label": res.label,
                "dual_crop": res.dual_crop,
                "lr_merge": bool(getattr(res, "lr_merge", lr_merge)),
                "device": res.device,
                "elapsed_s": res.elapsed_s,
            }

            if export_dcm is not None or push:
                try:
                    from pacs import dicom_export  # type: ignore[attr-defined]
                except (ImportError, AttributeError) as exc:
                    raise click.ClickException(
                        f"DICOM export/push requested but pacs.dicom_export is unavailable: {exc}"
                    ) from exc

                any_flag = push_pdf or push_sc or push_seg
                include_sc = push_sc or not any_flag
                include_seg = push_seg or not any_flag
                include_pdf = push_pdf

                with tempfile.TemporaryDirectory(prefix="npc_pacs_export_") as tmp_export:
                    export_dir = Path(export_dcm) if export_dcm is not None else Path(tmp_export)
                    export_dir.mkdir(parents=True, exist_ok=True)
                    pdf_bytes: Optional[bytes] = None
                    if include_pdf:
                        from utils.report_gen import generate_report

                        tmp_pdf = Path(tmp_export) / "report.pdf"
                        generate_report(res, str(tmp_pdf))
                        pdf_bytes = tmp_pdf.read_bytes()
                    exported_map = dicom_export.export_result_to_dicom_dir(
                        res,
                        pull_res.dicom_dir,
                        export_dir,
                        pdf_bytes=pdf_bytes,
                        include_pdf=include_pdf,
                        include_sc=include_sc,
                        include_seg=include_seg,
                        series_prefix=prof.push_series_prefix,
                    )
                    exported_files = [
                        Path(p)
                        for cat in ("pdf", "sc", "seg")
                        for p in exported_map.get(cat, [])
                    ]
                    if export_dcm is not None:
                        payload["exported_files"] = [str(p) for p in exported_files]
                    if push:
                        push_res = client.push_instances(exported_files, dry_run=False)
                        payload["push"] = {
                            "ok": push_res.ok,
                            "pushed_count": push_res.pushed_count,
                            "message": push_res.message,
                        }

        if as_json:
            click.echo(json.dumps(payload, indent=2))
        else:
            loc = str(pull_res.dicom_dir) if not pull_res.ephemeral else "(ephemeral, cleaned)"
            click.echo(
                f"Pulled {len(pull_res.files)} file(s) for series {pull_res.series_instance_uid} [{loc}]"
            )
            if "screening" in payload:
                sc = payload["screening"]
                click.echo(f"Screening: P(malignant)={sc['score']:.3f} -> {sc['label']}")
            if "push" in payload:
                click.echo(f"Push: {payload['push']['message']}")
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        if pull_res is not None:
            pull_res.cleanup()


@pacs_group.command("listen")
@click.option("--profile", "profile_name", default=None, help="PACS profile name from config.")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None, help="Path to PACS YAML config.")
@click.option("--port", type=int, default=None, help="SCP listen port (defaults to profile scp_port).")
@click.option("--ae-title", default=None, help="SCP AE Title (defaults to profile scp_ae_title).")
@click.option("--study-timeout", type=float, default=10.0, show_default=True, help="Seconds of quiet before marking an incoming study ready.")
@click.option("--auto-screen", is_flag=True, help="Automatically screen ready studies containing a T2w-fs series.")
@click.option("--checkpoint", type=click.Path(path_type=Path), default=None, help="rAIdiologist checkpoint path.")
@click.option("--models-dir", type=click.Path(path_type=Path), default=None, help="Directory with Normalization-T2w-fs & segmentation checkpoints.")
def pacs_listen(
    profile_name: Optional[str],
    config_path: Optional[Path],
    port: Optional[int],
    ae_title: Optional[str],
    study_timeout: float,
    auto_screen: bool,
    checkpoint: Optional[Path],
    models_dir: Optional[Path],
) -> None:
    """Start a DICOM C-STORE SCP listener for inbound studies."""
    from pacs.config import get_pacs_profile
    from pacs.models import PacsError
    from pacs.scp_listener import DicomReceiveSCP, ReceiveWorklist

    try:
        prof = get_pacs_profile(name=profile_name, config_path=config_path)
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc

    listen_port = port if port is not None else prof.scp_port
    listen_ae = ae_title if ae_title is not None else prof.scp_ae_title
    worklist = ReceiveWorklist()

    def _on_ready(item) -> None:
        click.echo(
            f"[READY] study={item.study_instance_uid} instances={item.received_instances} "
            f"has_t2w_fs={item.has_t2w_fs} patient={item.patient_id_redacted or '-'}"
        )
        if not auto_screen:
            return
        if not item.has_t2w_fs:
            worklist.mark_status(item.study_instance_uid, "completed", error="No T2w-fs series")
            return
        worklist.mark_status(item.study_instance_uid, "screening")
        try:
            import inference_api as api

            res = api.run_inference(
                [item.dicom_dir],
                normalize=True,
                localize=True,
                checkpoint=checkpoint,
                models_dir=models_dir,
            )
            worklist.mark_status(item.study_instance_uid, "completed")
            click.echo(f"[SCREENED] study={item.study_instance_uid} score={res.score:.3f} ({res.label})")
        except Exception as exc:
            worklist.mark_status(item.study_instance_uid, "failed", error=str(exc))
            click.echo(f"[FAILED] study={item.study_instance_uid}: {exc}", err=True)

    scp = DicomReceiveSCP(
        port=listen_port,
        ae_title=listen_ae,
        study_timeout_s=study_timeout,
        worklist=worklist,
        on_study_ready=_on_ready,
    )
    click.echo(f"Starting C-STORE SCP on port {listen_port} (AE={listen_ae}, timeout={study_timeout}s)...")
    try:
        scp.start(block=True)
    except PacsError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == '__main__':
    cli()
