#!/usr/bin/env python3
"""
DUKE 15-SLICE 2.5D PREPROCESSING + MASTER CSV

Based directly on the earlier Duke 3-slice preprocessing pipeline.

For each patient:
  1. Load predicted_breast_mask.nii.gz, d2n_pre.nii.gz, d2n_post.nii.gz
  2. Select the requested breast side using the SAME x-midline logic as the old script
  3. Find axial slices where that side's mask is present
  4. Sample 15 percentile positions across that valid axial range
  5. Build one shared 2D bbox from the union of the largest CC at all selected slices
  6. Crop and pad/center-crop every PRE/POST/MASK image to 275 x 275 WITHOUT interpolation
  7. Jointly min-max normalize ALL 30 intensity images (15 PRE + 15 POST) per patient to [0,1]
     using the literal minimum and maximum pixel values after crop/pad. Masks are excluded.
  8. Save one float32 .npy with shape (45, 275, 275)

Channel order for percentiles [30,33,36,39,41,44,47,50,53,56,59,61,64,67,70]:
  0: pre@30,  1: post@30,  2: mask@30
  3: pre@33,  4: post@33,  5: mask@33
  ...
  42: pre@70, 43: post@70, 44: mask@70

After preprocessing, creates a Duke master CSV containing ONLY successfully available cases:
  path_padded,patient_id,bpe_grade,binary_label,fold_id

Binary label:
  BPE grades 1-2 -> 0 (low)
  BPE grades 3-4 -> 1 (high)

fold_id:
  Stratified 5-fold split on binary_label
  Fold IDs are 1,2,3,4,5 to match the training scripts.

Parallelism:
  --workers N explicitly sets worker processes.
  --workers 0 (default) uses SLURM_CPUS_PER_TASK when present; otherwise up to 8 local CPUs.

IMPORTANT:
  The old 3-slice script maps disease side L -> lower-x half and R -> upper-x half.
  This script intentionally PRESERVES that behavior rather than silently changing laterality semantics.
"""

# Prevent each worker from internally spawning a pile of BLAS/OpenMP threads.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedKFold


# -------------------- DEFAULTS FROM OLD PIPELINE --------------------
DEFAULT_BASE_DIR = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/Duke/test_data"
DEFAULT_CSV_PATH = "/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/bpe_metadata_plzwork2.csv"
DEFAULT_OUT_DIR = "/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/duke-2Dnpy_15slice"

MASK_NAME = "predicted_breast_mask.nii.gz"
PRE_NAME = "d2n_pre.nii.gz"
POST_NAME = "d2n_post.nii.gz"

# Fifteen approximately evenly spaced percentile positions across the central 30%-70% range.
# Avoiding 0 and 100 keeps us off the literal first/last mask-containing slices.
DEFAULT_Z_PERCENTS = [30, 33, 36, 39, 41, 44, 47, 50, 53, 56, 59, 61, 64, 67, 70]

N_SLICES = 15
N_CHANNELS = N_SLICES * 3

BUF_X = 12
BUF_Y = 8
TARGET_HW = 275
N_FOLDS = 5
FOLD_SEED = 1337
# -------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerConfig:
    base_dir: str
    out_dir: str
    z_percents: Tuple[float, ...]
    buf_x: int
    buf_y: int
    target_hw: int
    skip_if_exists: bool


def parse_percentiles(text: str) -> Tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    if len(vals) != N_SLICES:
        raise argparse.ArgumentTypeError(
            f"Expected exactly {N_SLICES} comma-separated percentiles, "
            f"got {len(vals)}: {vals}"
        )
    if any(p <= 0 or p >= 100 for p in vals):
        raise argparse.ArgumentTypeError("Percentiles must be strictly between 0 and 100.")
    if list(vals) != sorted(vals):
        raise argparse.ArgumentTypeError("Percentiles must be in ascending order.")
    return vals


def keep_largest_cc_2d(binary_2d: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Keep only the largest connected component on one 2D mask slice."""
    if binary_2d.sum() == 0:
        return binary_2d

    structure = (
        np.ones((3, 3), dtype=bool)
        if connectivity == 8
        else ndi.generate_binary_structure(2, 1)
    )
    labeled, n = ndi.label(binary_2d, structure=structure)
    if n == 0:
        return binary_2d

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == counts.argmax()


def pick_z_by_percentiles(present_z: np.ndarray, percents: Tuple[float, ...]) -> List[int]:
    """
    Same percentile-of-slice-count rule as the old script.

    For percentile p:
      index = round((p / 100) * (N - 1))
      z = present_z[index]
    """
    present_z = np.asarray(present_z, dtype=int)
    if present_z.size == 0:
        raise ValueError("present_z is empty")

    n = present_z.size
    return [
        int(present_z[int(np.round((p / 100.0) * (n - 1)))])
        for p in percents
    ]


def pad_or_center_crop_2d(
    img2d: np.ndarray,
    target_h: int,
    target_w: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Make image exactly target size WITHOUT interpolation."""
    h, w = img2d.shape

    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        img2d = np.pad(
            img2d,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_value,
        )

    h, w = img2d.shape

    if h > target_h:
        start = (h - target_h) // 2
        img2d = img2d[start:start + target_h, :]

    if w > target_w:
        start = (w - target_w) // 2
        img2d = img2d[:, start:start + target_w]

    if img2d.shape != (target_h, target_w):
        raise ValueError(
            f"pad_or_center_crop_2d failed: got {img2d.shape}, "
            f"expected {(target_h, target_w)}"
        )
    return img2d


def build_patient_paths(patient_id: str, cfg: WorkerConfig):
    pdir = os.path.join(cfg.base_dir, patient_id)
    return (
        os.path.join(pdir, MASK_NAME),
        os.path.join(pdir, PRE_NAME),
        os.path.join(pdir, POST_NAME),
    )


def run_one_patient(patient_id: str, side: str, cfg: WorkerConfig):
    """
    Returns a dict so the parent process can build processing metadata and the master CSV.
    """
    out_npy = os.path.join(cfg.out_dir, f"{patient_id}_{N_CHANNELS}ch_2Ds.npy")

    if cfg.skip_if_exists and os.path.exists(out_npy):
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "SKIP_EXISTS",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": "existing output reused",
        }

    mask_path, pre_path, post_path = build_patient_paths(patient_id, cfg)
    missing = [p for p in (mask_path, pre_path, post_path) if not os.path.exists(p)]
    if missing:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "MISSING_INPUTS",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": repr(missing),
        }

    try:
        mask = nib.load(mask_path).get_fdata().astype(np.float32)
        pre = nib.load(pre_path).get_fdata().astype(np.float32)
        post = nib.load(post_path).get_fdata().astype(np.float32)
    except Exception as e:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "LOAD_ERROR",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": repr(e),
        }

    if mask.shape != pre.shape or mask.shape != post.shape:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "SHAPE_MISMATCH",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": repr((mask.shape, pre.shape, post.shape)),
        }

    if mask.ndim != 3:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "BAD_NDIM",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": f"expected 3D volumes, got {mask.shape}",
        }

    X, Y, Z = mask.shape

    # Same robust binarization as the old script.
    m = mask > 0
    if m.sum() == 0:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "EMPTY_MASK",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": "mask contains no positive voxels",
        }

    side = str(side).upper().strip()
    if side not in ("L", "R"):
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "BAD_SIDE",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": side,
        }

    # IMPORTANT: intentionally identical to the old 3-slice script.
    x_mid = int(np.median(np.where(m)[0]))
    side_sel = np.zeros_like(m, dtype=bool)
    if side == "L":
        side_sel[:x_mid, :, :] = True
    else:
        side_sel[x_mid:, :, :] = True

    m_side = m & side_sel
    if m_side.sum() == 0:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "EMPTY_SIDE_MASK",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": f"x_mid={x_mid}",
        }

    # Valid axial range is defined ONLY by slices where selected-side mask exists.
    z_area = m_side.reshape(X * Y, Z).sum(axis=0)
    present_z = np.sort(np.where(z_area > 0)[0])

    try:
        z_list = pick_z_by_percentiles(present_z, cfg.z_percents)
    except Exception as e:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "BAD_Z_PICK",
            "path_padded": out_npy,
            "z_indices": None,
            "vmin": None,
            "vmax": None,
            "info": repr(e),
        }

    # Shared bbox from union of LCCs across ALL 15 selected slices.
    union2 = np.zeros((X, Y), dtype=bool)
    for z in z_list:
        union2 |= keep_largest_cc_2d(m_side[:, :, z], connectivity=8)

    if union2.sum() == 0:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "EMPTY_UNION_LCC",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": None,
            "vmax": None,
            "info": "union of selected-slice LCCs is empty",
        }

    xs = np.where(union2)[0]
    ys = np.where(union2)[1]
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())

    min_x = max(0, min_x - cfg.buf_x)
    max_x = min(X - 1, max_x + cfg.buf_x)
    min_y = max(0, min_y - cfg.buf_y)
    max_y = min(Y - 1, max_y + cfg.buf_y)

    pre_slices = []
    post_slices = []
    mask_slices = []

    try:
        for z in z_list:
            pre2 = pre[min_x:max_x + 1, min_y:max_y + 1, z]
            post2 = post[min_x:max_x + 1, min_y:max_y + 1, z]
            mask2 = m_side[min_x:max_x + 1, min_y:max_y + 1, z].astype(np.float32)

            pre2 = pad_or_center_crop_2d(
                pre2, cfg.target_hw, cfg.target_hw, pad_value=0.0
            ).astype(np.float32)
            post2 = pad_or_center_crop_2d(
                post2, cfg.target_hw, cfg.target_hw, pad_value=0.0
            ).astype(np.float32)
            mask2 = pad_or_center_crop_2d(
                mask2, cfg.target_hw, cfg.target_hw, pad_value=0.0
            ).astype(np.float32)

            pre_slices.append(pre2)
            post_slices.append(post2)
            mask_slices.append(mask2)
    except Exception as e:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "CROP_ERROR",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": None,
            "vmax": None,
            "info": repr(e),
        }

    n_slices = len(z_list)
    if n_slices != N_SLICES:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "WRONG_SLICE_COUNT",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": None,
            "vmax": None,
            "info": f"expected {N_SLICES}, got {n_slices}",
        }

    # EXACT normalization style from old script, expanded to 30 intensity images.
    # NOTE: because padding occurs before normalization, padded zeros are part of the min/max,
    # exactly as in the old pipeline.
    stack30 = np.stack(pre_slices + post_slices, axis=0).astype(np.float32)

    if not np.isfinite(stack30).all():
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "NONFINITE_INTENSITY",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": None,
            "vmax": None,
            "info": "NaN or inf found in cropped PRE/POST",
        }

    vmin = float(stack30.min())
    vmax = float(stack30.max())
    den = vmax - vmin

    if den < 1e-8:
        stack30_norm = np.zeros_like(stack30, dtype=np.float32)
    else:
        stack30_norm = (stack30 - vmin) / den

    stack30_norm = np.clip(stack30_norm, 0.0, 1.0).astype(np.float32)

    pre_norm = stack30_norm[:n_slices]
    post_norm = stack30_norm[n_slices:2 * n_slices]

    chs = []
    for i in range(n_slices):
        chs.append(pre_norm[i])
        chs.append(post_norm[i])
        chs.append(mask_slices[i])

    out = np.stack(chs, axis=0).astype(np.float32)
    expected_shape = (N_CHANNELS, cfg.target_hw, cfg.target_hw)
    if out.shape != expected_shape:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "BAD_OUTPUT_SHAPE",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": vmin,
            "vmax": vmax,
            "info": f"got {out.shape}, expected {expected_shape}",
        }

    try:
        np.save(out_npy, out)
    except Exception as e:
        return {
            "patient_id": patient_id,
            "side": side,
            "status": "SAVE_ERROR",
            "path_padded": out_npy,
            "z_indices": json.dumps(z_list),
            "vmin": vmin,
            "vmax": vmax,
            "info": repr(e),
        }

    return {
        "patient_id": patient_id,
        "side": side,
        "status": "OK",
        "path_padded": out_npy,
        "z_indices": json.dumps(z_list),
        "vmin": vmin,
        "vmax": vmax,
        "info": f"unique_z={len(set(z_list))}",
    }


def validate_and_prepare_metadata(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Patients", "disease side", "BPE Grading"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Patients"] = df["Patients"].astype(str).str.strip()
    df["disease side"] = df["disease side"].astype(str).str.upper().str.strip()
    df["BPE Grading"] = pd.to_numeric(df["BPE Grading"], errors="coerce")

    # Only cases usable for this classification task.
    df = df[df["disease side"].isin(["L", "R"])].copy()
    df = df[df["BPE Grading"].isin([1, 2, 3, 4])].copy()
    df["BPE Grading"] = df["BPE Grading"].astype(int)

    # There is one output path per patient ID. Do not silently collapse conflicting duplicates.
    dup = df[df.duplicated("Patients", keep=False)]
    if not dup.empty:
        conflicts = []
        for pid, g in dup.groupby("Patients"):
            sides = g["disease side"].dropna().unique().tolist()
            grades = g["BPE Grading"].dropna().unique().tolist()
            if len(sides) > 1 or len(grades) > 1:
                conflicts.append((pid, sides, grades))
        if conflicts:
            raise ValueError(
                "Conflicting duplicate patient rows found. Example conflicts: "
                + repr(conflicts[:10])
            )
        df = df.drop_duplicates(subset=["Patients"], keep="first").copy()

    return df.reset_index(drop=True)


def build_master_csv(
    metadata_df: pd.DataFrame,
    results_df: pd.DataFrame,
    out_dir: Path,
    n_folds: int,
    fold_seed: int,
) -> pd.DataFrame:
    usable = results_df[results_df["status"].isin(["OK", "SKIP_EXISTS"])].copy()
    usable = usable[usable["path_padded"].map(os.path.exists)].copy()

    path_map = dict(zip(usable["patient_id"].astype(str), usable["path_padded"].astype(str)))

    master = metadata_df[metadata_df["Patients"].isin(path_map.keys())].copy()
    master["patient_id"] = master["Patients"].astype(str)
    master["path_padded"] = master["patient_id"].map(path_map)
    master["bpe_grade"] = master["BPE Grading"].astype(int)
    master["binary_label"] = (master["bpe_grade"] >= 3).astype(int)

    master = master[["path_padded", "patient_id", "bpe_grade", "binary_label"]].copy()
    master = master.reset_index(drop=True)

    if master.empty:
        raise RuntimeError("No successfully processed cases are available for the master CSV.")

    class_counts = master["binary_label"].value_counts().sort_index()
    if len(class_counts) < 2:
        raise RuntimeError(f"Need both binary classes for stratified CV. Counts: {class_counts.to_dict()}")
    if int(class_counts.min()) < n_folds:
        raise RuntimeError(
            f"Smallest class has only {int(class_counts.min())} cases, "
            f"cannot create {n_folds} stratified folds. Counts: {class_counts.to_dict()}"
        )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=fold_seed)
    master["fold_id"] = -1
    y = master["binary_label"].to_numpy()

    for fold_id, (_, val_idx) in enumerate(skf.split(np.zeros(len(master)), y), start=1):
        master.loc[val_idx, "fold_id"] = fold_id

    master["fold_id"] = master["fold_id"].astype(int)

    if (master["fold_id"] < 1).any():
        raise RuntimeError("At least one case did not receive a fold_id.")

    master_path = out_dir / "duke_folds_master_15slice.csv"
    master.to_csv(master_path, index=False)

    return master


def write_channel_manifest(out_dir: Path, z_percents: Tuple[float, ...]):
    rows = []
    ch = 0
    for p in z_percents:
        rows.extend([
            {"channel": ch, "slice_percentile": p, "modality": "pre"},
            {"channel": ch + 1, "slice_percentile": p, "modality": "post"},
            {"channel": ch + 2, "slice_percentile": p, "modality": "mask"},
        ])
        ch += 3
    pd.DataFrame(rows).to_csv(out_dir / "channel_manifest_15slice.csv", index=False)


def resolve_workers(requested: int, n_tasks: int) -> int:
    if requested > 0:
        workers = requested
    else:
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus:
            workers = int(slurm_cpus)
        else:
            workers = min(os.cpu_count() or 1, 8)

    return max(1, min(workers, max(1, n_tasks)))


def main():
    ap = argparse.ArgumentParser(description="Create Duke 15-slice 2.5D NPY dataset + stratified master CSV")
    ap.add_argument("--base_dir", default=DEFAULT_BASE_DIR)
    ap.add_argument("--csv_path", default=DEFAULT_CSV_PATH)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--z_percents",
        type=parse_percentiles,
        default=tuple(DEFAULT_Z_PERCENTS),
        help="Exactly 15 comma-separated axial percentiles spanning 30 through 70",
    )
    ap.add_argument("--target_hw", type=int, default=TARGET_HW)
    ap.add_argument("--buf_x", type=int, default=BUF_X)
    ap.add_argument("--buf_y", type=int, default=BUF_Y)
    ap.add_argument("--workers", type=int, default=0, help="0 = SLURM_CPUS_PER_TASK or local auto")
    ap.add_argument("--max_cases", type=int, default=0, help="0 = all cases")
    ap.add_argument("--n_folds", type=int, default=N_FOLDS)
    ap.add_argument("--fold_seed", type=int, default=FOLD_SEED)
    ap.add_argument("--overwrite", action="store_true", help="Recompute NPYs even if output exists")
    ap.add_argument("--print_every", type=int, default=25)
    args = ap.parse_args()

    base_dir = Path(args.base_dir).expanduser().resolve()
    csv_path = Path(args.csv_path).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not base_dir.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"csv_path does not exist: {csv_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_df = validate_and_prepare_metadata(pd.read_csv(csv_path))
    if args.max_cases > 0:
        metadata_df = metadata_df.head(args.max_cases).copy()

    tasks = [
        (str(row["Patients"]), str(row["disease side"]))
        for _, row in metadata_df.iterrows()
    ]

    cfg = WorkerConfig(
        base_dir=str(base_dir),
        out_dir=str(out_dir),
        z_percents=tuple(args.z_percents),
        buf_x=int(args.buf_x),
        buf_y=int(args.buf_y),
        target_hw=int(args.target_hw),
        skip_if_exists=not args.overwrite,
    )

    workers = resolve_workers(args.workers, len(tasks))

    print("=== DUKE 15-SLICE PREPROCESSING ===", flush=True)
    print(f"Cases:       {len(tasks)}", flush=True)
    print(f"Workers:     {workers}", flush=True)
    print(f"Percentiles: {list(cfg.z_percents)}", flush=True)
    print(f"Output:      {out_dir}", flush=True)
    print(f"Shape:       ({N_CHANNELS}, {cfg.target_hw}, {cfg.target_hw})", flush=True)

    results = []
    stats = {}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(run_one_patient, pid, side, cfg): (pid, side)
            for pid, side in tasks
        }

        for done_idx, fut in enumerate(as_completed(futs), start=1):
            pid, side = futs[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {
                    "patient_id": pid,
                    "side": side,
                    "status": "EXCEPTION",
                    "path_padded": os.path.join(
                        str(out_dir), f"{pid}_{N_CHANNELS}ch_2Ds.npy"
                    ),
                    "z_indices": None,
                    "vmin": None,
                    "vmax": None,
                    "info": repr(e),
                }

            results.append(result)
            status = result["status"]
            stats[status] = stats.get(status, 0) + 1

            if status not in ("OK", "SKIP_EXISTS"):
                print(f"[FAIL:{status}] {pid} ({side}) -> {result['info']}", flush=True)
            elif args.print_every > 0 and (
                done_idx % args.print_every == 0 or done_idx == len(tasks)
            ):
                print(f"Progress: {done_idx}/{len(tasks)} | stats={stats}", flush=True)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("patient_id").reset_index(drop=True)
    results_df.to_csv(out_dir / "processing_results_15slice.csv", index=False)

    failures_df = results_df[~results_df["status"].isin(["OK", "SKIP_EXISTS"])].copy()
    failures_df.to_csv(out_dir / "failures_15slice.csv", index=False)

    write_channel_manifest(out_dir, cfg.z_percents)

    master = build_master_csv(
        metadata_df=metadata_df,
        results_df=results_df,
        out_dir=out_dir,
        n_folds=int(args.n_folds),
        fold_seed=int(args.fold_seed),
    )

    print("\n=== SUMMARY ===", flush=True)
    for k in sorted(stats):
        print(f"{k}: {stats[k]}", flush=True)

    print("\nMaster CSV class/fold counts:", flush=True)
    print(pd.crosstab(master["fold_id"], master["binary_label"]), flush=True)

    print(f"\nMaster CSV: {out_dir / 'duke_folds_master_15slice.csv'}", flush=True)
    print(f"Results CSV: {out_dir / 'processing_results_15slice.csv'}", flush=True)
    print(f"Failures CSV: {out_dir / 'failures_15slice.csv'}", flush=True)
    print(f"Channels CSV: {out_dir / 'channel_manifest_15slice.csv'}", flush=True)


if __name__ == "__main__":
    main()
