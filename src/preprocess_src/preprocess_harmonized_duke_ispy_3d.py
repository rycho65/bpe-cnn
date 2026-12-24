#!/usr/bin/env python3
"""
HARMONIZED DUKE + I-SPY2 TRUE 3D PREPROCESSING

Purpose
-------
Create full-volume 3D PRE/POST/MASK NPY inputs from the same raw Duke and I-SPY2
NIfTI sources used by the supplied 10-slice preprocessing scripts.

The old 10-slice scripts are used as the source of truth for:
  - Duke / I-SPY raw paths and filenames
  - I-SPY 90-degree clockwise barrel roll in axes (0,1)
  - mask-based left/right half selection
  - mask-derived XY crop with X/Y buffers
  - 275 x 275 in-plane pad/center-crop without interpolation
  - joint patient-level PRE+POST min-max normalization to [0,1]
  - Duke 5-fold master CSV / I-SPY external master CSV conventions

3D-specific changes
-------------------
  1. BEFORE any historical preprocessing, resample PRE/POST/MASK to 1 x 1 x 1 mm
     on one PRE-derived physical grid.
       PRE/POST: linear interpolation (order=1)
       MASK:     nearest-neighbor interpolation (order=0)

  2. I-SPY2 only: perform the historical 90-degree clockwise rotation around
     array axis 2, implemented as np.rot90(..., k=-1, axes=(0,1)).

  3. Select the CONTRALATERAL breast using the same historical half-volume mapping:
       right breast -> lower-X half
       left breast  -> upper-X half
     Because metadata names the tumor/disease side, the opposite breast is retained
     (tumor L -> lower-X half, tumor R -> upper-X half).

  4. Use the contralateral breast mask to find the FIRST and LAST Z slices that
     contain valid breast pixels. Crop PRE/POST/MASK to that inclusive Z span.

  5. Across ALL valid Duke + I-SPY2 cases, determine the single largest
     contralateral-breast Z span after 1-mm resampling and I-SPY rotation.

  6. Center-pad each cropped PRE/POST/contralateral-MASK volume with zeros to that
     global breast-span maximum Z. This removes unused superior/inferior acquisition
     coverage instead of preserving the entire raw scan depth.

  7. Extrapolate the historical 2.5D XY crop to 3D:
       - for every Z containing contralateral-breast mask, keep that slice's
         largest 2D connected component
       - union those components across the ENTIRE breast Z extent
       - build one shared XY bbox from that union
       - add the same buffers: X=12, Y=8
       - apply that same XY crop to the full PRE/POST/MASK volume
       - pad/center-crop X/Y to 275 x 275 WITHOUT further interpolation
       - preserve the common breast-span-padded Z dimension

  8. Jointly min-max normalize the complete cropped PRE + POST 3D volumes per
     patient to [0,1]. The binary mask is excluded from intensity normalization.
     As in the old pipeline, zero padding participates in the min/max calculation.

Saved NPY
---------
  shape: (3, 275, 275, GLOBAL_Z)
  channel 0: PRE
  channel 1: POST
  channel 2: MASK

Outputs
-------
  OUT_ROOT/
    global_z_scan.csv
    global_z_summary.json
    harmonized_processing_summary_3d.csv
    harmonized_all_master_3d.csv

    duke/
      <patient>_3d.npy
      processing_results_3d.csv
      failures_3d.csv
      channel_manifest_3d.csv
      duke_folds_master_3d.csv

    ispy/
      <patient>_3d.npy
      processing_results_3d.csv
      failures_3d.csv
      channel_manifest_3d.csv
      ispy_external_master_3d.csv
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.affines import voxel_sizes
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedKFold


# =============================================================================
# PATHS / FILENAMES COPIED FROM THE SUPPLIED 10-SLICE SCRIPTS
# =============================================================================

DUKE_BASE_DIR = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/Duke/test_data"
DUKE_CSV_PATH = "/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/bpe_metadata_plzwork2.csv"

ISPY_BASE_DIR = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/data/bilateral"
ISPY_CSV_PATH = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/BPE_grading_post_contrast_1.csv"

DEFAULT_OUT_ROOT = "/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/data/harmonized_1mm_3d"

DUKE_MASK_NAME = "predicted_breast_mask.nii.gz"
DUKE_PRE_NAME = "d2n_pre.nii.gz"
DUKE_POST_NAME = "d2n_post.nii.gz"

ISPY_MASK_NAME = "breast_pre_contrast.nii.gz"
ISPY_PRE_NAME = "pre_contrast.nii.gz"
ISPY_POST_NAME = "post_contrast_1.nii.gz"

DEFAULT_TARGET_SPACING = (1.0, 1.0, 1.0)
DEFAULT_TARGET_HW = 275
DEFAULT_BUF_X = 12
DEFAULT_BUF_Y = 8
DEFAULT_N_FOLDS = 5
DEFAULT_FOLD_SEED = 1337

# Sanity guards for malformed NIfTI affines/spacings. Typical resampled breast MRI
# volumes are far smaller than these limits; the guard prevents a pathological
# header from requesting an enormous 1-mm array and appearing to hang forever.
MAX_RESAMPLED_DIM = 2048
MAX_RESAMPLED_VOXELS = 250_000_000


@dataclass(frozen=True)
class DatasetConfig:
    dataset: str
    base_dir: str
    out_dir: str
    mask_name: str
    pre_name: str
    post_name: str
    rotate_clockwise_xy: bool
    mask_threshold: float


@dataclass(frozen=True)
class WorkerConfig:
    dataset_cfg: DatasetConfig
    target_spacing: Tuple[float, float, float]
    global_target_z: int
    target_hw: int
    buf_x: int
    buf_y: int
    skip_if_exists: bool


# =============================================================================
# BASIC HELPERS
# =============================================================================

def parse_spacing(text: str) -> Tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    if len(vals) != 3 or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("target spacing must be three positive values, e.g. 1,1,1")
    return vals


def normalize_side(value) -> str:
    s = str(value).upper().strip()
    return {"LEFT": "L", "RIGHT": "R", "LT": "L", "RT": "R"}.get(s, s)


def normalize_ispy_id(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if re.fullmatch(r"ISPY2-\d+", s, flags=re.IGNORECASE):
        return f"ISPY2-{s.split('-')[1]}"
    m = re.fullmatch(r"(\d+)(?:\.0+)?", s)
    if m:
        return f"ISPY2-{int(m.group(1)):06d}"
    return s


def spacing_tuple(img: nib.spatialimages.SpatialImage) -> Tuple[float, float, float]:
    sp = voxel_sizes(img.affine)
    return float(sp[0]), float(sp[1]), float(sp[2])


def fmt_spacing(sp: Sequence[float]) -> str:
    return json.dumps([round(float(x), 6) for x in sp])


def keep_largest_cc_2d(binary_2d: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Historical per-slice LCC behavior, now applied across every breast-containing Z."""
    if binary_2d.sum() == 0:
        return binary_2d
    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else ndi.generate_binary_structure(2, 1)
    labeled, n = ndi.label(binary_2d, structure=structure)
    if n == 0:
        return binary_2d
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == counts.argmax()


def pad_or_center_crop_xy_3d(
    vol: np.ndarray,
    target_x: int,
    target_y: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Make axes 0/1 exactly target size while leaving Z untouched. No interpolation."""
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {vol.shape}")

    x, y, _ = vol.shape
    pad_x = max(0, target_x - x)
    pad_y = max(0, target_y - y)

    if pad_x > 0 or pad_y > 0:
        before_x = pad_x // 2
        after_x = pad_x - before_x
        before_y = pad_y // 2
        after_y = pad_y - before_y
        vol = np.pad(
            vol,
            ((before_x, after_x), (before_y, after_y), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )

    x, y, _ = vol.shape
    if x > target_x:
        start = (x - target_x) // 2
        vol = vol[start:start + target_x, :, :]
    if y > target_y:
        start = (y - target_y) // 2
        vol = vol[:, start:start + target_y, :]

    if vol.shape[0] != target_x or vol.shape[1] != target_y:
        raise ValueError(f"XY pad/crop produced {vol.shape}, expected ({target_x},{target_y},Z)")
    return vol


def center_pad_z_3d(vol: np.ndarray, target_z: int, pad_value: float = 0.0) -> Tuple[np.ndarray, int, int]:
    """Center-pad only array axis 2 to the combined-cohort maximum breast Z span."""
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {vol.shape}")
    z = int(vol.shape[2])
    if z > int(target_z):
        raise ValueError(f"Volume Z={z} exceeds global target Z={target_z}")
    total = int(target_z) - z
    before = total // 2
    after = total - before
    if total:
        vol = np.pad(vol, ((0, 0), (0, 0), (before, after)), mode="constant", constant_values=pad_value)
    return vol, before, after


# =============================================================================
# 1-MM RESAMPLING
# =============================================================================

def build_preserved_orientation_target(
    reference_img: nib.spatialimages.SpatialImage,
    target_spacing: Tuple[float, float, float],
) -> Tuple[Tuple[int, int, int], np.ndarray]:
    """
    Change physical voxel spacing while preserving the PRE image's native voxel-axis
    directions/orientation. This intentionally avoids canonical reorientation because
    the historical I-SPY np.rot90 is defined in native array axes and must remain intact.
    """
    if len(reference_img.shape) != 3:
        raise ValueError(f"Expected 3D reference image, got {reference_img.shape}")

    old_shape = np.asarray(reference_img.shape, dtype=float)
    old_affine = np.asarray(reference_img.affine, dtype=float)
    old_spacing = np.asarray(voxel_sizes(old_affine), dtype=float)
    target = np.asarray(target_spacing, dtype=float)

    if np.any(old_spacing <= 0) or not np.isfinite(old_spacing).all():
        raise ValueError(f"Invalid reference voxel spacing: {old_spacing}")

    new_shape = np.maximum(1, np.round(old_shape * old_spacing / target).astype(int))

    if np.any(new_shape > MAX_RESAMPLED_DIM):
        raise ValueError(
            f"Pathological resampled shape {tuple(int(x) for x in new_shape)}: "
            f"a dimension exceeds safety limit {MAX_RESAMPLED_DIM}. "
            f"Original shape={tuple(int(x) for x in reference_img.shape)}, "
            f"spacing={tuple(float(x) for x in old_spacing)}"
        )
    nvox = int(np.prod(new_shape, dtype=np.int64))
    if nvox > MAX_RESAMPLED_VOXELS:
        raise ValueError(
            f"Pathological resampled grid {tuple(int(x) for x in new_shape)} "
            f"({nvox:,} voxels) exceeds safety limit {MAX_RESAMPLED_VOXELS:,}. "
            f"Original shape={tuple(int(x) for x in reference_img.shape)}, "
            f"spacing={tuple(float(x) for x in old_spacing)}"
        )

    old_axes = old_affine[:3, :3]
    unit_axes = old_axes / old_spacing[np.newaxis, :]
    new_axes = unit_axes * target[np.newaxis, :]

    old_center_idx = (old_shape - 1.0) / 2.0
    old_center_world = old_axes @ old_center_idx + old_affine[:3, 3]
    new_center_idx = (new_shape.astype(float) - 1.0) / 2.0

    new_affine = old_affine.copy()
    new_affine[:3, :3] = new_axes
    new_affine[:3, 3] = old_center_world - new_axes @ new_center_idx
    return tuple(int(x) for x in new_shape), new_affine


def load_and_resample_triplet(
    mask_path: Path,
    pre_path: Path,
    post_path: Path,
    target_spacing: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """First image operation: PRE/POST/MASK -> one common 1-mm PRE-derived grid."""
    pre_img = nib.load(str(pre_path))
    post_img = nib.load(str(post_path))
    mask_img = nib.load(str(mask_path))

    for name, img in (("pre", pre_img), ("post", post_img), ("mask", mask_img)):
        if len(img.shape) != 3:
            raise ValueError(f"{name} is not 3D: {img.shape}")

    original = {
        "pre_original_shape": json.dumps([int(x) for x in pre_img.shape]),
        "post_original_shape": json.dumps([int(x) for x in post_img.shape]),
        "mask_original_shape": json.dumps([int(x) for x in mask_img.shape]),
        "pre_original_spacing_mm": fmt_spacing(spacing_tuple(pre_img)),
        "post_original_spacing_mm": fmt_spacing(spacing_tuple(post_img)),
        "mask_original_spacing_mm": fmt_spacing(spacing_tuple(mask_img)),
    }

    target_shape, target_affine = build_preserved_orientation_target(pre_img, target_spacing)
    target_spec = (target_shape, target_affine)

    pre_r = resample_from_to(pre_img, target_spec, order=1, mode="constant", cval=0.0)
    post_r = resample_from_to(post_img, target_spec, order=1, mode="constant", cval=0.0)
    mask_r = resample_from_to(mask_img, target_spec, order=0, mode="constant", cval=0.0)

    pre = pre_r.get_fdata(dtype=np.float32)
    post = post_r.get_fdata(dtype=np.float32)
    mask = mask_r.get_fdata(dtype=np.float32)

    if pre.shape != post.shape or pre.shape != mask.shape:
        raise RuntimeError(f"Resampled grid mismatch: pre={pre.shape}, post={post.shape}, mask={mask.shape}")

    actual_spacing = spacing_tuple(pre_r)
    if not np.allclose(np.asarray(actual_spacing), np.asarray(target_spacing), atol=1e-5, rtol=0):
        raise RuntimeError(f"Requested spacing {target_spacing}, got {actual_spacing}")

    info = {
        **original,
        "resampled_shape": json.dumps([int(x) for x in pre.shape]),
        "resampled_spacing_mm": fmt_spacing(actual_spacing),
    }
    return mask, pre, post, info


def load_and_resample_mask_for_z_scan(
    mask_path: Path,
    pre_path: Path,
    target_spacing: Tuple[float, float, float],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Fast Pass-1 loader. We only need the breast mask to measure the valid
    contralateral Z span, so do NOT resample PRE and POST here. PRE is loaded
    only as the physical reference grid, matching the full preprocessing pass.
    """
    pre_img = nib.load(str(pre_path))
    mask_img = nib.load(str(mask_path))

    if len(pre_img.shape) != 3:
        raise ValueError(f"pre is not 3D: {pre_img.shape}")
    if len(mask_img.shape) != 3:
        raise ValueError(f"mask is not 3D: {mask_img.shape}")

    original_spacing = spacing_tuple(pre_img)
    target_shape, target_affine = build_preserved_orientation_target(pre_img, target_spacing)
    target_spec = (target_shape, target_affine)

    mask_r = resample_from_to(mask_img, target_spec, order=0, mode="constant", cval=0.0)
    mask = mask_r.get_fdata(dtype=np.float32)

    actual_spacing = spacing_tuple(mask_r)
    if not np.allclose(np.asarray(actual_spacing), np.asarray(target_spacing), atol=1e-5, rtol=0):
        raise RuntimeError(f"Requested spacing {target_spacing}, got {actual_spacing}")

    info = {
        "pre_original_shape": json.dumps([int(x) for x in pre_img.shape]),
        "pre_original_spacing_mm": fmt_spacing(original_spacing),
        "resampled_shape": json.dumps([int(x) for x in mask.shape]),
        "resampled_spacing_mm": fmt_spacing(actual_spacing),
    }
    return mask, info


# =============================================================================
# DATASET / SIDE LOGIC
# =============================================================================

def build_patient_paths(patient_id: str, cfg: DatasetConfig) -> Tuple[Path, Path, Path]:
    pdir = Path(cfg.base_dir) / patient_id
    return pdir / cfg.mask_name, pdir / cfg.pre_name, pdir / cfg.post_name


def select_contralateral_breast(mask_binary: np.ndarray, tumor_side: str) -> Tuple[np.ndarray, int, str]:
    """
    Anatomical half-volume mapping:
      right breast -> lower-X half
      left breast  -> upper-X half

    Metadata names the tumor side, so we retain the opposite breast. This keeps
    the same half as the sparse-slice scripts (tumor L -> lower-X half).
    """
    side = normalize_side(tumor_side)
    if side not in ("L", "R"):
        raise ValueError(f"Bad tumor/disease side: {tumor_side}")

    x_mid = int(np.median(np.where(mask_binary)[0]))
    selected_side = "R" if side == "L" else "L"

    selector = np.zeros_like(mask_binary, dtype=bool)
    if selected_side == "L":
        selector[x_mid:, :, :] = True
    else:
        selector[:x_mid, :, :] = True

    return mask_binary & selector, x_mid, selected_side


# =============================================================================
# CONTRALATERAL Z-SPAN HELPERS
# =============================================================================

def rotate_triplet_if_needed(
    mask: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    dataset_cfg: DatasetConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Apply the historical I-SPY clockwise barrel roll; Duke is unchanged."""
    rotation = "none"
    if dataset_cfg.rotate_clockwise_xy:
        mask = np.rot90(mask, k=-1, axes=(0, 1)).copy()
        pre = np.rot90(pre, k=-1, axes=(0, 1)).copy()
        post = np.rot90(post, k=-1, axes=(0, 1)).copy()
        rotation = "90deg_clockwise_axes_0_1"
    return mask, pre, post, rotation


def contralateral_mask_and_z_span(
    mask: np.ndarray,
    tumor_side: str,
    dataset_cfg: DatasetConfig,
) -> Tuple[np.ndarray, int, str, np.ndarray, int, int, int]:
    """
    Threshold the mask, retain the contralateral breast using the historical
    X-half rule, and return its inclusive first-to-last mask-positive Z span.

    z_span = z_last - z_first + 1. Internal empty slices, if any, remain inside
    the span; only unused superior/inferior acquisition coverage is removed.
    """
    if mask.ndim != 3:
        raise ValueError(f"Mask is not 3D: {mask.shape}")

    m = mask > float(dataset_cfg.mask_threshold)
    if m.sum() == 0:
        raise ValueError("mask contains no positive voxels")

    m_side, x_mid, analysis_side = select_contralateral_breast(m, tumor_side)
    if m_side.sum() == 0:
        raise ValueError(f"contralateral mask is empty; x_mid={x_mid}")

    X, Y, Z = m_side.shape
    z_area = m_side.reshape(X * Y, Z).sum(axis=0)
    present_z = np.sort(np.where(z_area > 0)[0])
    if present_z.size == 0:
        raise ValueError("no contralateral mask-positive z slices")

    z_first = int(present_z[0])
    z_last = int(present_z[-1])
    z_span = int(z_last - z_first + 1)
    return m_side, x_mid, analysis_side, present_z, z_first, z_last, z_span


# =============================================================================
# PASS 1: COMBINED DUKE + I-SPY GLOBAL CONTRALATERAL BREAST Z DISCOVERY
# =============================================================================

def scan_one_breast_z(
    dataset_cfg: DatasetConfig,
    patient_id: str,
    tumor_side: str,
    target_spacing: Tuple[float, float, float],
) -> Dict[str, object]:
    """One bounded Pass-1 task for a single patient."""
    pid = str(patient_id)
    tumor_side = str(tumor_side)
    mask_path, pre_path, post_path = build_patient_paths(pid, dataset_cfg)

    # A case must be usable in Pass 2 to contribute to the global target Z.
    missing = [str(p) for p in (mask_path, pre_path, post_path) if not p.exists()]
    if missing:
        return {
            "dataset": dataset_cfg.dataset,
            "patient_id": pid,
            "tumor_side": normalize_side(tumor_side),
            "status": "MISSING_INPUTS",
            "pre_original_shape": None,
            "pre_original_spacing_mm": None,
            "resampled_shape": None,
            "resampled_full_z": None,
            "rotation": None,
            "analysis_side": None,
            "breast_z_first": None,
            "breast_z_last": None,
            "breast_z_positive_count": None,
            "breast_z_span": None,
            "info": repr(missing),
        }

    try:
        # Pass 1 needs only the mask. This uses the exact PRE-derived 1-mm grid
        # that Pass 2 will use, but avoids two unnecessary intensity resamples.
        mask, info = load_and_resample_mask_for_z_scan(mask_path, pre_path, target_spacing)

        if dataset_cfg.rotate_clockwise_xy:
            mask = np.rot90(mask, k=-1, axes=(0, 1)).copy()
            rotation = "90deg_clockwise_axes_0_1"
        else:
            rotation = "none"

        m_side, x_mid, analysis_side, present_z, z_first, z_last, z_span = contralateral_mask_and_z_span(
            mask, tumor_side, dataset_cfg
        )

        return {
            "dataset": dataset_cfg.dataset,
            "patient_id": pid,
            "tumor_side": normalize_side(tumor_side),
            "status": "OK",
            "pre_original_shape": info["pre_original_shape"],
            "pre_original_spacing_mm": info["pre_original_spacing_mm"],
            "resampled_shape": info["resampled_shape"],
            "resampled_full_z": int(mask.shape[2]),
            "rotation": rotation,
            "analysis_side": analysis_side,
            "breast_z_first": z_first,
            "breast_z_last": z_last,
            "breast_z_positive_count": int(present_z.size),
            "breast_z_span": z_span,
            "info": f"x_mid={x_mid}",
        }
    except Exception as e:
        return {
            "dataset": dataset_cfg.dataset,
            "patient_id": pid,
            "tumor_side": normalize_side(tumor_side),
            "status": "SCAN_ERROR",
            "pre_original_shape": None,
            "pre_original_spacing_mm": None,
            "resampled_shape": None,
            "resampled_full_z": None,
            "rotation": None,
            "analysis_side": None,
            "breast_z_first": None,
            "breast_z_last": None,
            "breast_z_positive_count": None,
            "breast_z_span": None,
            "info": repr(e),
        }


def scan_dataset_breast_z(
    dataset_cfg: DatasetConfig,
    metadata_df: pd.DataFrame,
    target_spacing: Tuple[float, float, float],
    requested_workers: int,
    print_every: int,
) -> List[Dict[str, object]]:
    """
    Parallel, progress-reporting Pass 1. The Z quantity is the inclusive
    first-to-last contralateral mask-positive span, not full acquisition depth.
    """
    tasks = [(str(r["patient_id"]), str(r["tumor_side"])) for _, r in metadata_df.iterrows()]
    workers = resolve_workers(requested_workers, len(tasks))
    print(
        f"Pass 1 {dataset_cfg.dataset}: {len(tasks)} cases, {workers} workers; "
        f"mask-only resampling for Z discovery",
        flush=True,
    )

    rows: List[Dict[str, object]] = []
    stats: Dict[str, int] = {}
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(scan_one_breast_z, dataset_cfg, pid, side, target_spacing): (pid, side)
            for pid, side in tasks
        }
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            pid, side = futures[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = {
                    "dataset": dataset_cfg.dataset, "patient_id": pid,
                    "tumor_side": normalize_side(side), "status": "SCAN_EXCEPTION",
                    "pre_original_shape": None, "pre_original_spacing_mm": None,
                    "resampled_shape": None, "resampled_full_z": None,
                    "rotation": None, "analysis_side": None,
                    "breast_z_first": None, "breast_z_last": None,
                    "breast_z_positive_count": None, "breast_z_span": None,
                    "info": repr(e),
                }
            rows.append(row)
            status = str(row["status"])
            stats[status] = stats.get(status, 0) + 1

            if status not in ("OK",):
                print(
                    f"[PASS1:{status}] {dataset_cfg.dataset} {pid} -> {row.get('info','')}",
                    flush=True,
                )
            if print_every > 0 and (done_idx % print_every == 0 or done_idx == len(tasks)):
                elapsed = time.time() - t0
                print(
                    f"Pass 1 {dataset_cfg.dataset}: {done_idx}/{len(tasks)} completed "
                    f"in {elapsed/60.0:.1f} min | {stats}",
                    flush=True,
                )

    return rows


def find_global_max_breast_z(
    duke_cfg: DatasetConfig,
    duke_meta: pd.DataFrame,
    ispy_cfg: DatasetConfig,
    ispy_meta: pd.DataFrame,
    target_spacing: Tuple[float, float, float],
    out_root: Path,
    max_cases: int = 0,
    requested_workers: int = 0,
    print_every: int = 10,
) -> int:
    if max_cases > 0:
        duke_scan = duke_meta.head(max_cases).copy()
        ispy_scan = ispy_meta.head(max_cases).copy()
    else:
        duke_scan = duke_meta
        ispy_scan = ispy_meta

    print("\n=== PASS 1: COMBINED CONTRALATERAL BREAST Z-SPAN SCAN ===", flush=True)
    print("Z target is first-to-last contralateral mask-positive slice after 1-mm resampling and I-SPY rotation.", flush=True)
    rows = scan_dataset_breast_z(
        duke_cfg, duke_scan, target_spacing, requested_workers, print_every
    )
    rows.extend(scan_dataset_breast_z(
        ispy_cfg, ispy_scan, target_spacing, requested_workers, print_every
    ))
    scan_df = pd.DataFrame(rows)
    scan_df.to_csv(out_root / "global_z_scan.csv", index=False)

    ok = scan_df[scan_df["status"] == "OK"].copy()
    if ok.empty:
        raise RuntimeError("No valid Duke/I-SPY cases were available for global breast-Z discovery")

    global_z = int(ok["breast_z_span"].max())
    winners = ok[ok["breast_z_span"] == global_z][
        ["dataset", "patient_id", "analysis_side", "resampled_shape", "breast_z_first", "breast_z_last", "breast_z_span"]
    ]

    summary = {
        "target_spacing_mm": [float(v) for v in target_spacing],
        "z_definition": "inclusive first-to-last contralateral breast-mask-positive slice after resampling/rotation",
        "global_max_breast_z_span": global_z,
        "global_max_breast_z_mm": float(global_z * target_spacing[2]),
        "n_scanned": int(len(scan_df)),
        "n_valid": int(len(ok)),
        "duke_valid": int((ok["dataset"] == "duke").sum()),
        "ispy_valid": int((ok["dataset"] == "ispy").sum()),
        "max_z_cases": winners.to_dict(orient="records"),
    }
    with open(out_root / "global_z_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Global maximum contralateral breast Z span: {global_z} voxels = "
        f"{global_z * target_spacing[2]:.1f} mm",
        flush=True,
    )
    for _, row in winners.iterrows():
        print(
            f"  max case: {row['dataset']} {row['patient_id']} "
            f"[{row['breast_z_first']}:{row['breast_z_last']}] -> span={row['breast_z_span']}",
            flush=True,
        )
    return global_z


# =============================================================================
# TRUE 3D PATIENT PROCESSING
# =============================================================================

def empty_result(dataset: str, patient_id: str, tumor_side: str, out_npy: Path, status: str, info: str) -> Dict:
    return {
        "dataset": dataset,
        "patient_id": patient_id,
        "tumor_side": normalize_side(tumor_side),
        "analysis_side": None,
        "status": status,
        "path_padded": str(out_npy),
        "global_target_z": None,
        "z_pad_before": None,
        "z_pad_after": None,
        "breast_z_first": None,
        "breast_z_last": None,
        "breast_z_count": None,
        "breast_z_span": None,
        "padded_breast_z_first": None,
        "padded_breast_z_last": None,
        "bbox_x0": None,
        "bbox_x1": None,
        "bbox_y0": None,
        "bbox_y1": None,
        "vmin": None,
        "vmax": None,
        "rotation": None,
        "output_shape": None,
        "info": info,
    }


def run_one_patient(patient_id: str, tumor_side: str, cfg: WorkerConfig) -> Dict:
    dcfg = cfg.dataset_cfg
    out_npy = Path(dcfg.out_dir) / f"{patient_id}_3d.npy"

    if cfg.skip_if_exists and out_npy.exists():
        return empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "SKIP_EXISTS", "existing output reused")

    mask_path, pre_path, post_path = build_patient_paths(patient_id, dcfg)
    missing = [str(p) for p in (mask_path, pre_path, post_path) if not p.exists()]
    if missing:
        return empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "MISSING_INPUTS", repr(missing))

    # 1) Resample FIRST to common physical 1-mm voxels.
    try:
        mask, pre, post, resample_info = load_and_resample_triplet(
            mask_path, pre_path, post_path, cfg.target_spacing
        )
    except Exception as e:
        return empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "RESAMPLE_ERROR", repr(e))

    # 2) Historical I-SPY barrel roll BEFORE laterality/Z-span analysis.
    mask, pre, post, rotation = rotate_triplet_if_needed(mask, pre, post, dcfg)

    if mask.shape != pre.shape or mask.shape != post.shape or mask.ndim != 3:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "SHAPE_ERROR", repr((mask.shape, pre.shape, post.shape)))
        result.update(resample_info)
        result["rotation"] = rotation
        return result

    # 3) Find the actual contralateral-breast Z span from the mask.
    try:
        m_side, x_mid, analysis_side, present_z_original, z_first, z_last, z_span = contralateral_mask_and_z_span(
            mask, tumor_side, dcfg
        )
    except Exception as e:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "BREAST_Z_ERROR", repr(e))
        result.update(resample_info)
        result["rotation"] = rotation
        return result

    # 4) Remove unused superior/inferior acquisition coverage by cropping all
    #    modalities to the same inclusive first:last contralateral-breast span.
    try:
        pre = pre[:, :, z_first:z_last + 1].astype(np.float32, copy=False)
        post = post[:, :, z_first:z_last + 1].astype(np.float32, copy=False)
        m_side = m_side[:, :, z_first:z_last + 1]

        if pre.shape[2] != z_span or post.shape[2] != z_span or m_side.shape[2] != z_span:
            raise RuntimeError(
                f"Breast-Z crop mismatch: pre={pre.shape}, post={post.shape}, "
                f"mask={m_side.shape}, expected_z={z_span}"
            )

        shape_after_breast_z_crop = json.dumps([int(x) for x in pre.shape])

        # Center-pad the BREAST-CROPPED volumes, not the raw acquisition depth.
        m_side, z_before, z_after = center_pad_z_3d(m_side, cfg.global_target_z, 0.0)
        pre, pre_before, pre_after = center_pad_z_3d(pre, cfg.global_target_z, 0.0)
        post, post_before, post_after = center_pad_z_3d(post, cfg.global_target_z, 0.0)
        if (pre_before, pre_after) != (z_before, z_after) or (post_before, post_after) != (z_before, z_after):
            raise RuntimeError("PRE/POST/MASK received inconsistent Z padding")

        resample_info.update({
            "global_target_z": int(cfg.global_target_z),
            "breast_z_first_original": int(z_first),
            "breast_z_last_original": int(z_last),
            "breast_z_positive_count_original": int(present_z_original.size),
            "breast_z_span": int(z_span),
            "shape_after_breast_z_crop": shape_after_breast_z_crop,
            "z_pad_before": int(z_before),
            "z_pad_after": int(z_after),
            "shape_after_global_z_pad": json.dumps([int(x) for x in pre.shape]),
        })
    except Exception as e:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "Z_CROP_PAD_ERROR", repr(e))
        result.update(resample_info)
        result.update({
            "analysis_side": analysis_side,
            "rotation": rotation,
            "breast_z_first": int(z_first),
            "breast_z_last": int(z_last),
            "breast_z_count": int(present_z_original.size),
            "breast_z_span": int(z_span),
        })
        return result

    X, Y, Z = m_side.shape
    z_area = m_side.reshape(X * Y, Z).sum(axis=0)
    present_z = np.sort(np.where(z_area > 0)[0])
    if present_z.size == 0:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "NO_BREAST_Z_AFTER_PAD", "contralateral mask lost after Z crop/pad")
        result.update(resample_info)
        result.update({"analysis_side": analysis_side, "rotation": rotation})
        return result

    # 5) 3D extrapolation of old shared bbox: union LCCs over ALL breast-containing Z.
    union2 = np.zeros((X, Y), dtype=bool)
    for z in present_z:
        union2 |= keep_largest_cc_2d(m_side[:, :, z], connectivity=8)

    if union2.sum() == 0:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "EMPTY_UNION_LCC", "all-z union of contralateral LCCs is empty")
        result.update(resample_info)
        result.update({
            "analysis_side": analysis_side,
            "breast_z_first": int(present_z[0]),
            "breast_z_last": int(present_z[-1]),
            "breast_z_count": int(present_z.size),
            "rotation": rotation,
        })
        return result

    xs, ys = np.where(union2)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())

    min_x = max(0, min_x - int(cfg.buf_x))
    max_x = min(X - 1, max_x + int(cfg.buf_x))
    min_y = max(0, min_y - int(cfg.buf_y))
    max_y = min(Y - 1, max_y + int(cfg.buf_y))

    # Same XY crop applies to the full Z volume.
    try:
        pre_crop = pre[min_x:max_x + 1, min_y:max_y + 1, :].astype(np.float32, copy=False)
        post_crop = post[min_x:max_x + 1, min_y:max_y + 1, :].astype(np.float32, copy=False)
        mask_crop = m_side[min_x:max_x + 1, min_y:max_y + 1, :].astype(np.float32)

        pre_crop = pad_or_center_crop_xy_3d(pre_crop, cfg.target_hw, cfg.target_hw, 0.0).astype(np.float32, copy=False)
        post_crop = pad_or_center_crop_xy_3d(post_crop, cfg.target_hw, cfg.target_hw, 0.0).astype(np.float32, copy=False)
        mask_crop = pad_or_center_crop_xy_3d(mask_crop, cfg.target_hw, cfg.target_hw, 0.0).astype(np.float32, copy=False)
    except Exception as e:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "CROP_ERROR", repr(e))
        result.update(resample_info)
        result.update({
            "analysis_side": analysis_side,
            "breast_z_first": int(present_z[0]),
            "breast_z_last": int(present_z[-1]),
            "breast_z_count": int(present_z.size),
            "rotation": rotation,
        })
        return result

    expected_vol_shape = (int(cfg.target_hw), int(cfg.target_hw), int(cfg.global_target_z))
    if pre_crop.shape != expected_vol_shape or post_crop.shape != expected_vol_shape or mask_crop.shape != expected_vol_shape:
        result = empty_result(
            dcfg.dataset, patient_id, tumor_side, out_npy, "BAD_CROP_SHAPE",
            f"pre={pre_crop.shape}, post={post_crop.shape}, mask={mask_crop.shape}, expected={expected_vol_shape}"
        )
        result.update(resample_info)
        result.update({"analysis_side": analysis_side, "rotation": rotation})
        return result

    # 6) Same joint patient-level min-max idea, now over the complete 3D PRE+POST volumes.
    if not np.isfinite(pre_crop).all() or not np.isfinite(post_crop).all():
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "NONFINITE_INTENSITY", "NaN/inf in cropped PRE or POST")
        result.update(resample_info)
        result.update({"analysis_side": analysis_side, "rotation": rotation})
        return result

    vmin = float(min(pre_crop.min(), post_crop.min()))
    vmax = float(max(pre_crop.max(), post_crop.max()))
    den = vmax - vmin

    if den < 1e-8:
        pre_norm = np.zeros_like(pre_crop, dtype=np.float32)
        post_norm = np.zeros_like(post_crop, dtype=np.float32)
    else:
        pre_norm = np.clip((pre_crop - vmin) / den, 0.0, 1.0).astype(np.float32)
        post_norm = np.clip((post_crop - vmin) / den, 0.0, 1.0).astype(np.float32)

    mask_crop = (mask_crop > 0.5).astype(np.float32)

    # channels-first, but preserve native array axis ordering within each 3D channel.
    out = np.stack([pre_norm, post_norm, mask_crop], axis=0).astype(np.float32)
    expected_out_shape = (3, int(cfg.target_hw), int(cfg.target_hw), int(cfg.global_target_z))
    if out.shape != expected_out_shape:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "BAD_OUTPUT_SHAPE", f"got {out.shape}, expected {expected_out_shape}")
        result.update(resample_info)
        result.update({"analysis_side": analysis_side, "rotation": rotation, "vmin": vmin, "vmax": vmax})
        return result

    try:
        np.save(out_npy, out)
    except Exception as e:
        result = empty_result(dcfg.dataset, patient_id, tumor_side, out_npy, "SAVE_ERROR", repr(e))
        result.update(resample_info)
        result.update({"analysis_side": analysis_side, "rotation": rotation, "vmin": vmin, "vmax": vmax})
        return result

    return {
        "dataset": dcfg.dataset,
        "patient_id": patient_id,
        "tumor_side": normalize_side(tumor_side),
        "analysis_side": analysis_side,
        "status": "OK",
        "path_padded": str(out_npy),
        "global_target_z": int(cfg.global_target_z),
        "z_pad_before": int(z_before),
        "z_pad_after": int(z_after),
        "breast_z_first": int(z_first),
        "breast_z_last": int(z_last),
        "breast_z_count": int(present_z_original.size),
        "breast_z_span": int(z_span),
        "padded_breast_z_first": int(present_z[0]),
        "padded_breast_z_last": int(present_z[-1]),
        "bbox_x0": min_x,
        "bbox_x1": max_x,
        "bbox_y0": min_y,
        "bbox_y1": max_y,
        "vmin": vmin,
        "vmax": vmax,
        "rotation": rotation,
        "output_shape": json.dumps([int(x) for x in out.shape]),
        **resample_info,
        "info": f"x_mid={x_mid}; breast_z_span={z_span}; padded_to_global_breast_z={cfg.global_target_z}",
    }


# =============================================================================
# METADATA / MASTER CSVS
# =============================================================================

def _find_first_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lower:
            return lower[key]
    raise ValueError(f"Could not identify {label} column. Available columns: {list(df.columns)}")


def validate_duke_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare Duke metadata using the SAME column names as the historical
    working 10-slice Duke preprocessing script:

        Patients
        disease side
        BPE Grading

    A few fallback aliases are retained only for portability, but the
    historical names are checked first.
    """
    pid_col = _find_first_column(
        df,
        ["Patients", "patient_id", "patient id", "subject", "patient"],
        "Duke patient ID",
    )
    side_col = _find_first_column(
        df,
        ["disease side", "tumor side", "side", "laterality"],
        "Duke side",
    )
    grade_col = _find_first_column(
        df,
        ["BPE Grading", "bpe_grade", "bpe grade", "bpe grading", "grade"],
        "Duke BPE grade",
    )

    out = pd.DataFrame({
        "patient_id": df[pid_col].astype(str).str.strip(),
        "tumor_side": df[side_col].map(normalize_side),
        "bpe_grade": pd.to_numeric(df[grade_col], errors="coerce"),
    })

    out = out[
        (out["patient_id"] != "")
        & out["tumor_side"].isin(["L", "R"])
        & out["bpe_grade"].isin([1, 2, 3, 4])
    ].copy()
    out["bpe_grade"] = out["bpe_grade"].astype(int)
    out["binary_label"] = (out["bpe_grade"] >= 3).astype(int)

    # Match the historical Duke script: do not silently collapse duplicate
    # patient IDs if their side or BPE grade conflicts.
    dup = out[out.duplicated("patient_id", keep=False)]
    if not dup.empty:
        conflicts = []
        for pid, g in dup.groupby("patient_id"):
            sides = g["tumor_side"].dropna().unique().tolist()
            grades = g["bpe_grade"].dropna().unique().tolist()
            if len(sides) > 1 or len(grades) > 1:
                conflicts.append((pid, sides, grades))
        if conflicts:
            raise ValueError(
                "Conflicting duplicate Duke patient rows found. "
                f"Example conflicts: {conflicts[:10]}"
            )
        out = out.drop_duplicates(subset=["patient_id"], keep="first").copy()

    return out.reset_index(drop=True)


def validate_ispy_metadata(df: pd.DataFrame, subject_col: str, side_col: str, grade_col: str) -> pd.DataFrame:
    for c in (subject_col, side_col, grade_col):
        if c not in df.columns:
            raise ValueError(f"I-SPY metadata missing column {c!r}. Available: {list(df.columns)}")

    out = pd.DataFrame({
        "patient_id": df[subject_col].map(normalize_ispy_id),
        "tumor_side": df[side_col].map(normalize_side),
        "bpe_grade": pd.to_numeric(df[grade_col], errors="coerce"),
    })
    out = out[(out["patient_id"] != "") & out["tumor_side"].isin(["L", "R"]) & out["bpe_grade"].isin([1, 2, 3, 4])].copy()
    out["bpe_grade"] = out["bpe_grade"].astype(int)
    out["binary_label"] = (out["bpe_grade"] >= 3).astype(int)
    out = out.drop_duplicates(subset=["patient_id"], keep="first").reset_index(drop=True)
    return out


def build_duke_master(
    metadata_df: pd.DataFrame,
    results_df: pd.DataFrame,
    out_dir: Path,
    n_folds: int,
    fold_seed: int,
) -> pd.DataFrame:
    good = results_df[results_df["status"].isin(["OK", "SKIP_EXISTS"])][["patient_id", "path_padded"]].copy()
    master = metadata_df.merge(good, on="patient_id", how="inner")
    master = master[["path_padded", "patient_id", "bpe_grade", "binary_label"]].copy()

    if len(master) < n_folds:
        raise ValueError(f"Only {len(master)} Duke cases available; cannot create {n_folds} folds")
    class_counts = master["binary_label"].value_counts()
    if class_counts.min() < n_folds:
        raise ValueError(f"Duke class count too small for {n_folds} stratified folds: {class_counts.to_dict()}")

    master["fold_id"] = 0
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=fold_seed)
    y = master["binary_label"].to_numpy()
    for fold_idx, (_, val_idx) in enumerate(splitter.split(np.zeros(len(master)), y), start=1):
        master.loc[master.index[val_idx], "fold_id"] = fold_idx
    master["fold_id"] = master["fold_id"].astype(int)
    master.to_csv(out_dir / "duke_folds_master_3d.csv", index=False)
    return master


def build_ispy_master(metadata_df: pd.DataFrame, results_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    good = results_df[results_df["status"].isin(["OK", "SKIP_EXISTS"])][["patient_id", "path_padded"]].copy()
    master = metadata_df.merge(good, on="patient_id", how="inner")
    master = master[["path_padded", "patient_id", "bpe_grade", "binary_label"]].copy()
    master["split"] = "external"
    master.to_csv(out_dir / "ispy_external_master_3d.csv", index=False)
    return master


def write_channel_manifest(out_dir: Path, global_target_z: int, target_hw: int) -> None:
    pd.DataFrame([
        {"channel": 0, "content": "pre", "shape": f"({target_hw},{target_hw},{global_target_z})"},
        {"channel": 1, "content": "post", "shape": f"({target_hw},{target_hw},{global_target_z})"},
        {"channel": 2, "content": "contralateral_mask", "shape": f"({target_hw},{target_hw},{global_target_z})"},
    ]).to_csv(out_dir / "channel_manifest_3d.csv", index=False)


def resolve_workers(requested: int, n_tasks: int) -> int:
    if requested > 0:
        workers = requested
    else:
        slurm = os.environ.get("SLURM_CPUS_PER_TASK")
        workers = int(slurm) if slurm else min(os.cpu_count() or 1, 8)
    return max(1, min(workers, max(n_tasks, 1)))


# =============================================================================
# ORCHESTRATION
# =============================================================================

def process_dataset(
    dataset_cfg: DatasetConfig,
    metadata_df: pd.DataFrame,
    args: argparse.Namespace,
    global_target_z: int,
) -> pd.DataFrame:
    out_dir = Path(dataset_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.max_cases > 0:
        metadata_df = metadata_df.head(args.max_cases).copy()

    tasks = [(str(r["patient_id"]), str(r["tumor_side"])) for _, r in metadata_df.iterrows()]
    cfg = WorkerConfig(
        dataset_cfg=dataset_cfg,
        target_spacing=tuple(args.target_spacing),
        global_target_z=int(global_target_z),
        target_hw=int(args.target_hw),
        buf_x=int(args.buf_x),
        buf_y=int(args.buf_y),
        skip_if_exists=not args.overwrite,
    )

    workers = resolve_workers(args.workers, len(tasks))
    print(f"\n=== PASS 2: {dataset_cfg.dataset.upper()} TRUE 3D PREPROCESSING ===", flush=True)
    print(f"Cases:             {len(tasks)}", flush=True)
    print(f"Workers:           {workers}", flush=True)
    print(f"Target spacing:    {cfg.target_spacing} mm", flush=True)
    print(f"Global target Z:   {cfg.global_target_z}", flush=True)
    print(f"I-SPY rotation:    {dataset_cfg.rotate_clockwise_xy}", flush=True)
    print(f"Breast:            contralateral", flush=True)
    print(f"Output shape:      (3, {cfg.target_hw}, {cfg.target_hw}, {cfg.global_target_z})", flush=True)
    print(f"Output directory:  {out_dir}", flush=True)

    results: List[Dict] = []
    stats: Dict[str, int] = {}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one_patient, pid, side, cfg): (pid, side) for pid, side in tasks}
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            pid, side = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                out_npy = out_dir / f"{pid}_3d.npy"
                result = empty_result(dataset_cfg.dataset, pid, side, out_npy, "EXCEPTION", repr(e))

            results.append(result)
            status = result["status"]
            stats[status] = stats.get(status, 0) + 1

            if status not in ("OK", "SKIP_EXISTS"):
                print(f"[FAIL:{status}] {dataset_cfg.dataset} {pid} ({side}) -> {result.get('info','')}", flush=True)
            elif args.print_every > 0 and (done_idx % args.print_every == 0 or done_idx == len(tasks)):
                print(f"{dataset_cfg.dataset}: {done_idx}/{len(tasks)} | {stats}", flush=True)

    results_df = pd.DataFrame(results).sort_values("patient_id").reset_index(drop=True)
    results_df.to_csv(out_dir / "processing_results_3d.csv", index=False)
    results_df[~results_df["status"].isin(["OK", "SKIP_EXISTS"])].to_csv(out_dir / "failures_3d.csv", index=False)
    write_channel_manifest(out_dir, global_target_z, int(args.target_hw))
    print(f"{dataset_cfg.dataset} summary: {stats}", flush=True)
    return results_df


def main():
    ap = argparse.ArgumentParser(description="Combined Duke + I-SPY2 1-mm true 3D preprocessing")

    ap.add_argument("--duke_base", default=DUKE_BASE_DIR)
    ap.add_argument("--duke_csv", default=DUKE_CSV_PATH)
    ap.add_argument("--ispy_base", default=ISPY_BASE_DIR)
    ap.add_argument("--ispy_csv", default=ISPY_CSV_PATH)
    ap.add_argument("--out_root", default=DEFAULT_OUT_ROOT)

    ap.add_argument("--duke_mask_name", default=DUKE_MASK_NAME)
    ap.add_argument("--duke_pre_name", default=DUKE_PRE_NAME)
    ap.add_argument("--duke_post_name", default=DUKE_POST_NAME)
    ap.add_argument("--ispy_mask_name", default=ISPY_MASK_NAME)
    ap.add_argument("--ispy_pre_name", default=ISPY_PRE_NAME)
    ap.add_argument("--ispy_post_name", default=ISPY_POST_NAME)

    ap.add_argument("--ispy_subject_col", default="subject")
    ap.add_argument("--ispy_side_col", default="tumor side")
    ap.add_argument("--ispy_grade_col", default="BPE Grading")

    ap.add_argument("--target_spacing", type=parse_spacing, default=DEFAULT_TARGET_SPACING)
    ap.add_argument("--target_hw", type=int, default=DEFAULT_TARGET_HW)
    ap.add_argument("--buf_x", type=int, default=DEFAULT_BUF_X)
    ap.add_argument("--buf_y", type=int, default=DEFAULT_BUF_Y)

    ap.add_argument("--n_folds", type=int, default=DEFAULT_N_FOLDS)
    ap.add_argument("--fold_seed", type=int, default=DEFAULT_FOLD_SEED)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max_cases", type=int, default=0, help="0 = all; otherwise limit each dataset for testing")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--print_every", type=int, default=10)
    args = ap.parse_args()

    duke_base = Path(args.duke_base).expanduser().resolve()
    duke_csv = Path(args.duke_csv).expanduser().resolve()
    ispy_base = Path(args.ispy_base).expanduser().resolve()
    ispy_csv = Path(args.ispy_csv).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()

    for label, p in (("Duke base", duke_base), ("Duke CSV", duke_csv), ("I-SPY base", ispy_base), ("I-SPY CSV", ispy_csv)):
        if not p.exists():
            raise FileNotFoundError(f"{label} does not exist: {p}")

    duke_out = out_root / "duke"
    ispy_out = out_root / "ispy"
    out_root.mkdir(parents=True, exist_ok=True)
    duke_out.mkdir(parents=True, exist_ok=True)
    ispy_out.mkdir(parents=True, exist_ok=True)

    duke_cfg = DatasetConfig(
        dataset="duke",
        base_dir=str(duke_base),
        out_dir=str(duke_out),
        mask_name=args.duke_mask_name,
        pre_name=args.duke_pre_name,
        post_name=args.duke_post_name,
        rotate_clockwise_xy=False,
        mask_threshold=0.0,
    )
    ispy_cfg = DatasetConfig(
        dataset="ispy",
        base_dir=str(ispy_base),
        out_dir=str(ispy_out),
        mask_name=args.ispy_mask_name,
        pre_name=args.ispy_pre_name,
        post_name=args.ispy_post_name,
        rotate_clockwise_xy=True,
        mask_threshold=0.5,
    )

    duke_meta = validate_duke_metadata(pd.read_csv(duke_csv))
    ispy_meta = validate_ispy_metadata(pd.read_csv(ispy_csv), args.ispy_subject_col, args.ispy_side_col, args.ispy_grade_col)

    print("=== HARMONIZED DUKE + I-SPY2 TRUE 3D PIPELINE ===", flush=True)
    print(f"Duke metadata cases:  {len(duke_meta)}", flush=True)
    print(f"I-SPY metadata cases: {len(ispy_meta)}", flush=True)
    print(f"Target voxel spacing: {tuple(args.target_spacing)} mm", flush=True)
    print("Order: 1-mm resample -> I-SPY rotate -> contralateral mask -> crop to breast Z span -> combined max breast-Z -> center-pad Z -> 275x275 XY -> joint normalize -> save full 3D", flush=True)

    global_target_z = find_global_max_breast_z(
        duke_cfg, duke_meta, ispy_cfg, ispy_meta,
        tuple(args.target_spacing), out_root, int(args.max_cases),
        int(args.workers), int(args.print_every)
    )

    duke_results = process_dataset(duke_cfg, duke_meta, args, global_target_z)
    duke_master = build_duke_master(
        duke_meta if args.max_cases <= 0 else duke_meta.head(args.max_cases).copy(),
        duke_results,
        duke_out,
        int(args.n_folds),
        int(args.fold_seed),
    )

    ispy_results = process_dataset(ispy_cfg, ispy_meta, args, global_target_z)
    ispy_master = build_ispy_master(
        ispy_meta if args.max_cases <= 0 else ispy_meta.head(args.max_cases).copy(),
        ispy_results,
        ispy_out,
    )

    combined_results = pd.concat([duke_results, ispy_results], ignore_index=True)
    combined_results.to_csv(out_root / "harmonized_processing_summary_3d.csv", index=False)

    duke_all = duke_master.copy()
    duke_all["dataset"] = "duke"
    duke_all["split"] = "cv"
    ispy_all = ispy_master.copy()
    ispy_all["dataset"] = "ispy"
    ispy_all["fold_id"] = np.nan

    combined_master = pd.concat([
        duke_all[["path_padded", "patient_id", "bpe_grade", "binary_label", "dataset", "split", "fold_id"]],
        ispy_all[["path_padded", "patient_id", "bpe_grade", "binary_label", "dataset", "split", "fold_id"]],
    ], ignore_index=True)
    combined_master.to_csv(out_root / "harmonized_all_master_3d.csv", index=False)

    print("\n=== DONE ===", flush=True)
    print(f"Global Z summary: {out_root / 'global_z_summary.json'}", flush=True)
    print(f"Duke master:      {duke_out / 'duke_folds_master_3d.csv'}", flush=True)
    print(f"I-SPY master:     {ispy_out / 'ispy_external_master_3d.csv'}", flush=True)
    print(f"Combined audit:   {out_root / 'harmonized_processing_summary_3d.csv'}", flush=True)
    print(f"Combined master:  {out_root / 'harmonized_all_master_3d.csv'}", flush=True)


if __name__ == "__main__":
    main()
