#!/usr/bin/env python3
"""
I-SPY2 15-SLICE 2.5D PREPROCESSING + EXTERNAL MASTER CSV

Matches the Duke 15-slice preprocessing as closely as possible.

I-SPY-specific orientation correction:
    PRE, POST, and MASK are physically rotated 90 degrees clockwise in the
    axis-0/axis-1 plane before side selection, cropping, slice extraction,
    normalization, and saving.

Pipeline:
    1. Match metadata subject to the ISPY2 patient folder.
    2. Load breast mask, PRE, and POST NIfTIs.
    3. Rotate all three volumes 90 degrees clockwise around axis 2.
    4. Select tumor side using the established L=lower-X, R=upper-X rule.
    5. Select 15 positions spanning the central 30%-70% mask-containing range:
          30,33,36,39,41,44,47,50,53,56,59,61,64,67,70
    6. Build one shared bbox from the union of selected-slice largest CCs.
    7. Apply X=12 and Y=8 bbox buffers.
    8. Crop and pad/center-crop to 275x275 without interpolation.
    9. Jointly min-max normalize all 30 intensity images (15 PRE + 15 POST)
       using one literal patient-level minimum and maximum. Masks are excluded.
   10. Save float32 arrays with shape (45,275,275), ordered as repeated
       [pre, post, mask] triplets.
   11. Create ispy_external_master_15slice.csv.

Master CSV columns:
    path_padded,patient_id,bpe_grade,binary_label,split

Grades 1-2 map to 0; grades 3-4 map to 1.
Existing NPY files are reused unless --overwrite is supplied.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


DEFAULT_BASE_DIR = (
    "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/data/bilateral"
)
DEFAULT_CSV_PATH = (
    "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/data/bilateral/BPE_grading_post_contrast_1.csv"
)
DEFAULT_OUT_DIR = (
    "/gs/gsfs0/shared-lab/duong-lab/bpe_runs/outputs/ispy-2dnpy_15slice"
)

MASK_NAME = "breast_pre_contrast.nii.gz"
PRE_NAME = "pre_contrast.nii.gz"
POST_NAME = "post_contrast_1.nii.gz"

SUBJECT_COL = "subject"
SIDE_COL = "tumor side"
GRADE_COL = "BPE Grading"

DEFAULT_Z_PERCENTS = [30, 33, 36, 39, 41, 44, 47, 50, 53, 56, 59, 61, 64, 67, 70]
N_SLICES = 15
CHANNELS_PER_SLICE = 3
N_CHANNELS = N_SLICES * CHANNELS_PER_SLICE

BUF_X = 12
BUF_Y = 8
TARGET_HW = 275


@dataclass(frozen=True)
class WorkerConfig:
    base_dir: str
    out_dir: str
    z_percents: Tuple[float, ...]
    buf_x: int
    buf_y: int
    target_hw: int
    mask_name: str
    pre_name: str
    post_name: str
    skip_if_exists: bool


def normalize_ispy_id(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()
    if re.fullmatch(r"ISPY2-\d+", text, flags=re.IGNORECASE):
        return f"ISPY2-{text.split('-')[1]}"

    match = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    if match:
        return f"ISPY2-{int(match.group(1)):06d}"

    return text


def parse_percentiles(text: str) -> Tuple[float, ...]:
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if len(values) != N_SLICES:
        raise argparse.ArgumentTypeError(
            f"Expected exactly {N_SLICES} percentiles, got {len(values)}: {values}"
        )
    if any(percent <= 0 or percent >= 100 for percent in values):
        raise argparse.ArgumentTypeError("Percentiles must be strictly between 0 and 100.")
    if list(values) != sorted(values):
        raise argparse.ArgumentTypeError("Percentiles must be ascending.")
    return values


def keep_largest_cc_2d(binary_2d: np.ndarray, connectivity: int = 8) -> np.ndarray:
    if binary_2d.sum() == 0:
        return binary_2d

    structure = (
        np.ones((3, 3), dtype=bool)
        if connectivity == 8
        else ndi.generate_binary_structure(2, 1)
    )
    labeled, count = ndi.label(binary_2d, structure=structure)
    if count == 0:
        return binary_2d

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == sizes.argmax()


def pick_z_by_percentiles(
    present_z: np.ndarray,
    percents: Tuple[float, ...],
) -> List[int]:
    present_z = np.asarray(present_z, dtype=int)
    if present_z.size == 0:
        raise ValueError("present_z is empty")

    last = present_z.size - 1
    return [
        int(present_z[int(np.round((percent / 100.0) * last))])
        for percent in percents
    ]


def pad_or_center_crop_2d(
    image: np.ndarray,
    target_h: int,
    target_w: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    height, width = image.shape
    pad_h = max(0, target_h - height)
    pad_w = max(0, target_w - width)

    if pad_h or pad_w:
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        image = np.pad(
            image,
            ((top, bottom), (left, right)),
            mode="constant",
            constant_values=pad_value,
        )

    height, width = image.shape
    if height > target_h:
        start = (height - target_h) // 2
        image = image[start:start + target_h, :]
    if width > target_w:
        start = (width - target_w) // 2
        image = image[:, start:start + target_w]

    if image.shape != (target_h, target_w):
        raise ValueError(
            f"Final shape {image.shape}; expected {(target_h, target_w)}"
        )
    return image


def build_patient_paths(patient_id: str, cfg: WorkerConfig):
    patient_dir = Path(cfg.base_dir) / patient_id
    return (
        patient_dir / cfg.mask_name,
        patient_dir / cfg.pre_name,
        patient_dir / cfg.post_name,
    )


def result_record(
    patient_id: str,
    tumor_side: str,
    status: str,
    out_npy: Path,
    info: str,
    z_indices=None,
    vmin=None,
    vmax=None,
    **extra,
) -> dict:
    record = {
        "patient_id": patient_id,
        "tumor_side": tumor_side,
        "status": status,
        "path_padded": str(out_npy),
        "z_indices": z_indices,
        "vmin": vmin,
        "vmax": vmax,
        "info": info,
    }
    record.update(extra)
    return record


def run_one_patient(patient_id: str, tumor_side: str, cfg: WorkerConfig) -> dict:
    out_npy = Path(cfg.out_dir) / f"{patient_id}_{N_CHANNELS}ch_2Ds.npy"

    if cfg.skip_if_exists and out_npy.exists():
        return result_record(
            patient_id, tumor_side, "SKIP_EXISTS", out_npy, "existing output reused"
        )

    mask_path, pre_path, post_path = build_patient_paths(patient_id, cfg)
    missing = [str(path) for path in (mask_path, pre_path, post_path) if not path.exists()]
    if missing:
        return result_record(
            patient_id, tumor_side, "MISSING_INPUTS", out_npy, repr(missing)
        )

    try:
        mask = nib.load(str(mask_path)).get_fdata().astype(np.float32)
        pre = nib.load(str(pre_path)).get_fdata().astype(np.float32)
        post = nib.load(str(post_path)).get_fdata().astype(np.float32)
    except Exception as exc:
        return result_record(
            patient_id, tumor_side, "LOAD_ERROR", out_npy, repr(exc)
        )

    if mask.shape != pre.shape or mask.shape != post.shape:
        return result_record(
            patient_id,
            tumor_side,
            "SHAPE_MISMATCH",
            out_npy,
            repr((mask.shape, pre.shape, post.shape)),
        )
    if mask.ndim != 3:
        return result_record(
            patient_id, tumor_side, "BAD_NDIM", out_npy, f"got {mask.shape}"
        )

    # Physical 90-degree clockwise barrel roll before every downstream operation.
    mask = np.rot90(mask, k=-1, axes=(0, 1)).copy()
    pre = np.rot90(pre, k=-1, axes=(0, 1)).copy()
    post = np.rot90(post, k=-1, axes=(0, 1)).copy()

    x_size, y_size, z_size = mask.shape
    selected_mask = mask > 0.5
    if selected_mask.sum() == 0:
        return result_record(
            patient_id, tumor_side, "EMPTY_MASK", out_npy, "empty mask"
        )

    tumor_side = str(tumor_side).upper().strip()
    if tumor_side not in ("L", "R"):
        return result_record(
            patient_id, tumor_side, "BAD_SIDE", out_npy, tumor_side
        )

    x_mid = int(np.median(np.where(selected_mask)[0]))
    side_selector = np.zeros_like(selected_mask, dtype=bool)
    if tumor_side == "L":
        side_selector[:x_mid, :, :] = True
    else:
        side_selector[x_mid:, :, :] = True

    side_mask = selected_mask & side_selector
    if side_mask.sum() == 0:
        return result_record(
            patient_id,
            tumor_side,
            "EMPTY_SIDE_MASK",
            out_npy,
            f"x_mid={x_mid}",
        )

    z_area = side_mask.reshape(x_size * y_size, z_size).sum(axis=0)
    present_z = np.sort(np.where(z_area > 0)[0])
    if present_z.size == 0:
        return result_record(
            patient_id, tumor_side, "NO_Z_MASK", out_npy, "no mask-containing z slices"
        )

    try:
        z_list = pick_z_by_percentiles(present_z, cfg.z_percents)
    except Exception as exc:
        return result_record(
            patient_id, tumor_side, "BAD_Z_PICK", out_npy, repr(exc)
        )

    union_mask = np.zeros((x_size, y_size), dtype=bool)
    for z_index in z_list:
        union_mask |= keep_largest_cc_2d(
            side_mask[:, :, z_index], connectivity=8
        )

    z_json = json.dumps(z_list)
    if union_mask.sum() == 0:
        return result_record(
            patient_id,
            tumor_side,
            "EMPTY_UNION_LCC",
            out_npy,
            "empty selected union",
            z_indices=z_json,
        )

    x_coords, y_coords = np.where(union_mask)
    min_x = max(0, int(x_coords.min()) - cfg.buf_x)
    max_x = min(x_size - 1, int(x_coords.max()) + cfg.buf_x)
    min_y = max(0, int(y_coords.min()) - cfg.buf_y)
    max_y = min(y_size - 1, int(y_coords.max()) + cfg.buf_y)

    pre_slices = []
    post_slices = []
    mask_slices = []
    try:
        for z_index in z_list:
            pre_slice = pre[min_x:max_x + 1, min_y:max_y + 1, z_index]
            post_slice = post[min_x:max_x + 1, min_y:max_y + 1, z_index]
            mask_slice = side_mask[
                min_x:max_x + 1, min_y:max_y + 1, z_index
            ].astype(np.float32)

            pre_slices.append(
                pad_or_center_crop_2d(
                    pre_slice, cfg.target_hw, cfg.target_hw
                ).astype(np.float32)
            )
            post_slices.append(
                pad_or_center_crop_2d(
                    post_slice, cfg.target_hw, cfg.target_hw
                ).astype(np.float32)
            )
            mask_slices.append(
                pad_or_center_crop_2d(
                    mask_slice, cfg.target_hw, cfg.target_hw
                ).astype(np.float32)
            )
    except Exception as exc:
        return result_record(
            patient_id,
            tumor_side,
            "CROP_ERROR",
            out_npy,
            repr(exc),
            z_indices=z_json,
        )

    if len(pre_slices) != N_SLICES:
        return result_record(
            patient_id,
            tumor_side,
            "WRONG_SLICE_COUNT",
            out_npy,
            f"expected {N_SLICES}, got {len(pre_slices)}",
            z_indices=z_json,
        )

    intensity_stack = np.stack(pre_slices + post_slices, axis=0).astype(np.float32)
    if not np.isfinite(intensity_stack).all():
        return result_record(
            patient_id,
            tumor_side,
            "NONFINITE_INTENSITY",
            out_npy,
            "NaN or Inf detected",
            z_indices=z_json,
        )

    vmin = float(intensity_stack.min())
    vmax = float(intensity_stack.max())
    denominator = vmax - vmin
    if denominator < 1e-8:
        normalized = np.zeros_like(intensity_stack, dtype=np.float32)
    else:
        normalized = (intensity_stack - vmin) / denominator
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)

    pre_norm = normalized[:N_SLICES]
    post_norm = normalized[N_SLICES:2 * N_SLICES]
    channels = []
    for index in range(N_SLICES):
        channels.extend((pre_norm[index], post_norm[index], mask_slices[index]))

    output = np.stack(channels, axis=0).astype(np.float32)
    expected_shape = (N_CHANNELS, cfg.target_hw, cfg.target_hw)
    if output.shape != expected_shape:
        return result_record(
            patient_id,
            tumor_side,
            "BAD_OUTPUT_SHAPE",
            out_npy,
            f"{output.shape} != {expected_shape}",
            z_indices=z_json,
            vmin=vmin,
            vmax=vmax,
        )

    try:
        np.save(out_npy, output)
    except Exception as exc:
        return result_record(
            patient_id,
            tumor_side,
            "SAVE_ERROR",
            out_npy,
            repr(exc),
            z_indices=z_json,
            vmin=vmin,
            vmax=vmax,
        )

    return result_record(
        patient_id,
        tumor_side,
        "OK",
        out_npy,
        f"unique_z={len(set(z_list))}",
        z_indices=z_json,
        vmin=vmin,
        vmax=vmax,
        z_first=int(present_z[0]),
        z_last=int(present_z[-1]),
        rotation="90deg_clockwise_before_crop",
    )


def validate_and_prepare_metadata(
    dataframe: pd.DataFrame,
    subject_col: str,
    side_col: str,
    grade_col: str,
) -> pd.DataFrame:
    required = {subject_col, side_col, grade_col}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"CSV missing columns: {sorted(missing)}\nAvailable columns: {list(dataframe.columns)}"
        )

    dataframe = dataframe.copy()
    dataframe["patient_id"] = dataframe[subject_col].apply(normalize_ispy_id)
    dataframe["tumor_side"] = (
        dataframe[side_col].astype(str).str.upper().str.strip().replace(
            {"LEFT": "L", "RIGHT": "R", "LT": "L", "RT": "R"}
        )
    )
    dataframe["bpe_grade"] = pd.to_numeric(dataframe[grade_col], errors="coerce")
    dataframe = dataframe[dataframe["tumor_side"].isin(["L", "R"])].copy()
    dataframe = dataframe[dataframe["bpe_grade"].isin([1, 2, 3, 4])].copy()
    dataframe["bpe_grade"] = dataframe["bpe_grade"].astype(int)
    dataframe["binary_label"] = (dataframe["bpe_grade"] >= 3).astype(int)

    duplicates = dataframe[dataframe.duplicated("patient_id", keep=False)]
    if not duplicates.empty:
        conflicts = []
        for patient_id, group in duplicates.groupby("patient_id"):
            sides = group["tumor_side"].unique().tolist()
            grades = group["bpe_grade"].unique().tolist()
            if len(sides) > 1 or len(grades) > 1:
                conflicts.append((patient_id, sides, grades))
        if conflicts:
            raise ValueError(f"Conflicting duplicate rows: {conflicts[:10]}")
        dataframe = dataframe.drop_duplicates("patient_id", keep="first")

    return dataframe.reset_index(drop=True)


def build_external_master(
    metadata_df: pd.DataFrame,
    results_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    usable = results_df[results_df["status"].isin(["OK", "SKIP_EXISTS"])].copy()
    usable = usable[usable["path_padded"].map(os.path.exists)].copy()
    path_map = dict(zip(usable["patient_id"].astype(str), usable["path_padded"].astype(str)))

    master = metadata_df[metadata_df["patient_id"].isin(path_map.keys())].copy()
    master["path_padded"] = master["patient_id"].map(path_map)
    master["split"] = "external"
    master = master[
        ["path_padded", "patient_id", "bpe_grade", "binary_label", "split"]
    ].reset_index(drop=True)
    if master.empty:
        raise RuntimeError("No successfully processed I-SPY patients.")

    master.to_csv(out_dir / "ispy_external_master_15slice.csv", index=False)
    return master


def write_channel_manifest(out_dir: Path, z_percents: Tuple[float, ...]):
    rows = []
    channel = 0
    for percent in z_percents:
        rows.extend(
            [
                {"channel": channel, "slice_percentile": percent, "modality": "pre"},
                {"channel": channel + 1, "slice_percentile": percent, "modality": "post"},
                {"channel": channel + 2, "slice_percentile": percent, "modality": "mask"},
            ]
        )
        channel += CHANNELS_PER_SLICE
    pd.DataFrame(rows).to_csv(
        out_dir / "channel_manifest_15slice.csv", index=False
    )


def resolve_workers(requested: int, n_tasks: int) -> int:
    if requested > 0:
        workers = requested
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        workers = min(os.cpu_count() or 1, 8)
    return max(1, min(workers, max(n_tasks, 1)))


def main():
    parser = argparse.ArgumentParser(
        description="Create I-SPY2 15-slice 2.5D NPYs and external master CSV"
    )
    parser.add_argument("--base_dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--csv_path", default=DEFAULT_CSV_PATH)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--subject_col", default=SUBJECT_COL)
    parser.add_argument("--side_col", default=SIDE_COL)
    parser.add_argument("--grade_col", default=GRADE_COL)
    parser.add_argument("--mask_name", default=MASK_NAME)
    parser.add_argument("--pre_name", default=PRE_NAME)
    parser.add_argument("--post_name", default=POST_NAME)
    parser.add_argument(
        "--z_percents",
        type=parse_percentiles,
        default=tuple(DEFAULT_Z_PERCENTS),
        help="Exactly 15 comma-separated axial percentiles spanning 30 through 70",
    )
    parser.add_argument("--target_hw", type=int, default=TARGET_HW)
    parser.add_argument("--buf_x", type=int, default=BUF_X)
    parser.add_argument("--buf_y", type=int, default=BUF_Y)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max_cases", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--print_every", type=int, default=25)
    args = parser.parse_args()

    base_dir = Path(args.base_dir).expanduser().resolve()
    csv_path = Path(args.csv_path).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not base_dir.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"csv_path does not exist: {csv_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_df = validate_and_prepare_metadata(
        pd.read_csv(csv_path), args.subject_col, args.side_col, args.grade_col
    )
    if args.max_cases > 0:
        metadata_df = metadata_df.head(args.max_cases).copy()

    tasks = [
        (str(row["patient_id"]), str(row["tumor_side"]))
        for _, row in metadata_df.iterrows()
    ]
    cfg = WorkerConfig(
        base_dir=str(base_dir),
        out_dir=str(out_dir),
        z_percents=tuple(args.z_percents),
        buf_x=int(args.buf_x),
        buf_y=int(args.buf_y),
        target_hw=int(args.target_hw),
        mask_name=str(args.mask_name),
        pre_name=str(args.pre_name),
        post_name=str(args.post_name),
        skip_if_exists=not args.overwrite,
    )
    workers = resolve_workers(args.workers, len(tasks))

    print("=== I-SPY2 15-SLICE PREPROCESSING ===", flush=True)
    print(f"Cases:       {len(tasks)}", flush=True)
    print(f"Workers:     {workers}", flush=True)
    print(f"Percentiles: {list(cfg.z_percents)}", flush=True)
    print("Rotation:    90 degrees CLOCKWISE BEFORE side/crop", flush=True)
    print(f"Output:      {out_dir}", flush=True)
    print(f"Shape:       ({N_CHANNELS},{cfg.target_hw},{cfg.target_hw})", flush=True)
    print(f"Overwrite:   {args.overwrite}", flush=True)

    results = []
    stats = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one_patient, patient_id, side, cfg): (patient_id, side)
            for patient_id, side in tasks
        }
        for done_index, future in enumerate(as_completed(futures), start=1):
            patient_id, side = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = result_record(
                    patient_id,
                    side,
                    "EXCEPTION",
                    out_dir / f"{patient_id}_{N_CHANNELS}ch_2Ds.npy",
                    repr(exc),
                )

            results.append(result)
            status = result["status"]
            stats[status] = stats.get(status, 0) + 1
            if status not in ("OK", "SKIP_EXISTS"):
                print(
                    f"[FAIL:{status}] {patient_id} ({side}) -> {result['info']}",
                    flush=True,
                )
            elif args.print_every > 0 and (
                done_index % args.print_every == 0 or done_index == len(tasks)
            ):
                print(f"Progress: {done_index}/{len(tasks)} | {stats}", flush=True)

    results_df = pd.DataFrame(results).sort_values("patient_id").reset_index(drop=True)
    results_df.to_csv(out_dir / "processing_results_15slice.csv", index=False)
    failures_df = results_df[
        ~results_df["status"].isin(["OK", "SKIP_EXISTS"])
    ].copy()
    failures_df.to_csv(out_dir / "failures_15slice.csv", index=False)
    write_channel_manifest(out_dir, cfg.z_percents)
    master = build_external_master(metadata_df, results_df, out_dir)

    print("\n=== SUMMARY ===", flush=True)
    for status in sorted(stats):
        print(f"{status}: {stats[status]}", flush=True)
    print("\nClass counts:", flush=True)
    print(master["binary_label"].value_counts().sort_index(), flush=True)
    print(f"\nMaster CSV: {out_dir / 'ispy_external_master_15slice.csv'}", flush=True)
    print(f"Results CSV: {out_dir / 'processing_results_15slice.csv'}", flush=True)
    print(f"Failures CSV: {out_dir / 'failures_15slice.csv'}", flush=True)
    print(f"Channels CSV: {out_dir / 'channel_manifest_15slice.csv'}", flush=True)


if __name__ == "__main__":
    main()
