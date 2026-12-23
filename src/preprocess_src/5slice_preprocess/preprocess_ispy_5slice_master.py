#!/usr/bin/env python3
"""
I-SPY2 5-SLICE 2.5D PREPROCESSING + EXTERNAL MASTER CSV

Designed to match the Duke preprocessing as closely as possible.

Main I-SPY-specific difference:
    PRE, POST, and MASK volumes are rotated 90 degrees CLOCKWISE
    in the axis-0 / axis-1 plane BEFORE side selection, cropping,
    slice extraction, and saving.

Pipeline:
    1. Read I-SPY metadata CSV.
    2. Match CSV subject -> ISPY2 patient folder.
    3. Load breast mask, PRE, POST NIfTIs.
    4. Rotate ALL THREE volumes 90° clockwise around axis 2.
    5. Select breast side using CSV laterality.
    6. Find axis-2 slices containing the selected breast mask.
    7. Sample five percentile positions:
          30,40,50,60,70
    8. Build shared bbox from union of selected-slice largest CCs.
    9. Add Duke-equivalent bbox buffer:
          X = 12
          Y = 8
   10. Crop + pad/center-crop to 275x275 WITHOUT interpolation.
   11. Joint patient-level min-max normalization across:
          5 PRE + 5 POST
       using literal min and max.
       MASK channels are NOT normalized.
   12. Save:
          (15,275,275)
       channel order:
          pre,post,mask repeated for each slice.
   13. Create:
          ispy_external_master_5slice.csv

Master CSV columns:
    path_padded
    patient_id
    bpe_grade
    binary_label
    split

Binary label:
    grades 1-2 -> 0
    grades 3-4 -> 1

Existing NPY files are skipped unless --overwrite is supplied.
"""


# ============================================================
# LIMIT INTERNAL THREADING
# ============================================================

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


# ============================================================
# IMPORTS
# ============================================================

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


# ============================================================
# EDIT THESE DEFAULT PATHS
# ============================================================

DEFAULT_BASE_DIR = (
    r"\\data2.einsteinmed.edu\users\Duong Lab\seenalabspace-lab\yihui\VScodeProject\BPE\data\bilateral"
)

DEFAULT_CSV_PATH = (
    r"\\data2.einsteinmed.edu\users\Duong Lab\seenalabspace-lab\yihui\VScodeProject\BPE\BPE_grading_post_contrast_1.csv"
)

DEFAULT_OUT_DIR = (
    "/gs/gsfs0/shared-lab/duong-lab/"
    "BPE_CNN/final/data/ispy-2dnpy_5slice"
)


# ============================================================
# I-SPY FILE NAMES
#
# CHANGE THESE IF YOUR I-SPY FILE NAMES ARE DIFFERENT.
# ============================================================

MASK_NAME = "breast_pre_contrast.nii.gz"

PRE_NAME = "pre_contrast.nii.gz"

POST_NAME = "post_contrast_1.nii.gz"


# ============================================================
# METADATA COLUMNS
#
# We already know I-SPY uses:
#
#     subject
#     BPE Grading
#
# Change SIDE_COL to the actual laterality column name.
# ============================================================

SUBJECT_COL = "subject"

SIDE_COL = "tumor side"

GRADE_COL = "BPE Grading"


# ============================================================
# CENTRAL 5-SLICE REGIME
# ============================================================

DEFAULT_Z_PERCENTS = [
    30,
    40,
    50,
    60,
    70,
]

SLICE_COUNT = 5

N_CHANNELS = 3 * SLICE_COUNT

DATASET_TAG = "5slice"


BUF_X = 12

BUF_Y = 8

TARGET_HW = 275


# ============================================================
# WORKER CONFIG
# ============================================================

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


# ============================================================
# NORMALIZE I-SPY PATIENT IDs
# ============================================================

def normalize_ispy_id(value):

    if pd.isna(value):
        return ""

    s = str(value).strip()

    # Already:
    # ISPY2-896939
    if re.fullmatch(
        r"ISPY2-\d+",
        s,
        flags=re.IGNORECASE,
    ):

        num = s.split("-")[1]

        return f"ISPY2-{num}"

    # CSV may store:
    # 896939
    # 896939.0
    m = re.fullmatch(
        r"(\d+)(?:\.0+)?",
        s,
    )

    if m:

        return (
            f"ISPY2-"
            f"{int(m.group(1)):06d}"
        )

    return s


# ============================================================
# PARSE PERCENTILES
# ============================================================

def parse_percentiles(text):

    vals = tuple(
        float(x.strip())
        for x in text.split(",")
        if x.strip()
    )

    if len(vals) != SLICE_COUNT:

        raise argparse.ArgumentTypeError(
            f"Expected exactly {SLICE_COUNT} percentiles."
        )

    if any(
        p <= 0 or p >= 100
        for p in vals
    ):

        raise argparse.ArgumentTypeError(
            "Percentiles must be between 0 and 100."
        )

    if list(vals) != sorted(vals):

        raise argparse.ArgumentTypeError(
            "Percentiles must be ascending."
        )

    return vals


# ============================================================
# LARGEST CONNECTED COMPONENT
# ============================================================

def keep_largest_cc_2d(
    binary_2d,
    connectivity=8,
):

    if binary_2d.sum() == 0:
        return binary_2d

    if connectivity == 8:

        structure = np.ones(
            (3, 3),
            dtype=bool,
        )

    else:

        structure = (
            ndi.generate_binary_structure(
                2,
                1,
            )
        )

    labeled, n = ndi.label(
        binary_2d,
        structure=structure,
    )

    if n == 0:
        return binary_2d

    counts = np.bincount(
        labeled.ravel()
    )

    counts[0] = 0

    return (
        labeled
        == counts.argmax()
    )


# ============================================================
# SELECT Z INDICES
# ============================================================

def pick_z_by_percentiles(
    present_z,
    percents,
):

    present_z = np.asarray(
        present_z,
        dtype=int,
    )

    if present_z.size == 0:

        raise ValueError(
            "present_z is empty"
        )

    n = present_z.size

    return [
        int(
            present_z[
                int(
                    np.round(
                        (p / 100.0)
                        * (n - 1)
                    )
                )
            ]
        )
        for p in percents
    ]


# ============================================================
# PAD OR CENTER-CROP
#
# NO INTERPOLATION.
# ============================================================

def pad_or_center_crop_2d(
    img2d,
    target_h,
    target_w,
    pad_value=0.0,
):

    h, w = img2d.shape


    # -------------------------
    # PAD
    # -------------------------

    pad_h = max(
        0,
        target_h - h,
    )

    pad_w = max(
        0,
        target_w - w,
    )


    if (
        pad_h > 0
        or pad_w > 0
    ):

        top = (
            pad_h // 2
        )

        bottom = (
            pad_h - top
        )

        left = (
            pad_w // 2
        )

        right = (
            pad_w - left
        )

        img2d = np.pad(
            img2d,
            (
                (top, bottom),
                (left, right),
            ),
            mode="constant",
            constant_values=pad_value,
        )


    # -------------------------
    # CENTER CROP
    # -------------------------

    h, w = img2d.shape


    if h > target_h:

        start = (
            h - target_h
        ) // 2

        img2d = img2d[
            start:
            start + target_h,
            :
        ]


    if w > target_w:

        start = (
            w - target_w
        ) // 2

        img2d = img2d[
            :,
            start:
            start + target_w
        ]


    if img2d.shape != (
        target_h,
        target_w,
    ):

        raise ValueError(
            f"Final shape {img2d.shape}; "
            f"expected "
            f"{(target_h, target_w)}"
        )


    return img2d


# ============================================================
# PATIENT PATHS
# ============================================================

def build_patient_paths(
    patient_id,
    cfg,
):

    patient_dir = (
        Path(cfg.base_dir)
        / patient_id
    )


    mask_path = (
        patient_dir
        / cfg.mask_name
    )


    pre_path = (
        patient_dir
        / cfg.pre_name
    )


    post_path = (
        patient_dir
        / cfg.post_name
    )


    return (
        mask_path,
        pre_path,
        post_path,
    )


# ============================================================
# PROCESS ONE I-SPY PATIENT
# ============================================================

def run_one_patient(
    patient_id,
    tumor_side,
    cfg,
):

    out_npy = (
        Path(cfg.out_dir)
        / f"{patient_id}_{N_CHANNELS}ch_2Ds.npy"
    )


    # ========================================================
    # SKIP EXISTING
    # ========================================================

    if (
        cfg.skip_if_exists
        and out_npy.exists()
    ):

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "SKIP_EXISTS",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                "existing output reused",
        }


    # ========================================================
    # INPUT PATHS
    # ========================================================

    (
        mask_path,
        pre_path,
        post_path,
    ) = build_patient_paths(
        patient_id,
        cfg,
    )


    missing = [
        str(p)
        for p in (
            mask_path,
            pre_path,
            post_path,
        )
        if not p.exists()
    ]


    if missing:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "MISSING_INPUTS",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                repr(missing),
        }


    # ========================================================
    # LOAD RAW VOLUMES
    # ========================================================

    try:

        mask = (
            nib.load(
                str(mask_path)
            )
            .get_fdata()
            .astype(
                np.float32
            )
        )


        pre = (
            nib.load(
                str(pre_path)
            )
            .get_fdata()
            .astype(
                np.float32
            )
        )


        post = (
            nib.load(
                str(post_path)
            )
            .get_fdata()
            .astype(
                np.float32
            )
        )


    except Exception as e:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "LOAD_ERROR",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                repr(e),
        }


    # ========================================================
    # SHAPE CHECK
    # ========================================================

    if (
        mask.shape != pre.shape
        or
        mask.shape != post.shape
    ):

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "SHAPE_MISMATCH",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                repr(
                    (
                        mask.shape,
                        pre.shape,
                        post.shape,
                    )
                ),
        }


    if mask.ndim != 3:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "BAD_NDIM",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                f"got {mask.shape}",
        }


    # ========================================================
    # I-SPY ORIENTATION CORRECTION
    #
    # 90 DEGREES CLOCKWISE AROUND AXIS 2.
    #
    # THIS IS ACTUAL DATA TRANSFORMATION.
    #
    # PRE / POST / MASK ARE ALL TRANSFORMED IDENTICALLY.
    #
    # No .T here.
    # .T is ONLY a future matplotlib viewer concern.
    # ========================================================

    mask = np.rot90(
        mask,
        k=-1,
        axes=(0, 1),
    ).copy()


    pre = np.rot90(
        pre,
        k=-1,
        axes=(0, 1),
    ).copy()


    post = np.rot90(
        post,
        k=-1,
        axes=(0, 1),
    ).copy()


    X, Y, Z = (
        mask.shape
    )


    # ========================================================
    # BINARIZE MASK
    # ========================================================

    m = (
        mask > 0.5
    )


    if m.sum() == 0:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "EMPTY_MASK",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                "empty mask",
        }


    # ========================================================
    # SELECT BREAST SIDE
    #
    # SAME LOGIC AS DUKE, AFTER I-SPY ROTATION.
    #
    # CSV tumor side:
    #
    #     L -> lower-X half
    #     R -> upper-X half
    #
    # This preserves the established Duke pipeline semantics.
    # ========================================================

    tumor_side = (
        str(tumor_side)
        .upper()
        .strip()
    )


    if tumor_side not in (
        "L",
        "R",
    ):

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "BAD_SIDE",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                tumor_side,
        }


    x_mid = int(
        np.median(
            np.where(m)[0]
        )
    )


    side_sel = np.zeros_like(
        m,
        dtype=bool,
    )


    if tumor_side == "L":

        side_sel[
            :x_mid,
            :,
            :
        ] = True

    else:

        side_sel[
            x_mid:,
            :,
            :
        ] = True


    m_side = (
        m
        & side_sel
    )


    if m_side.sum() == 0:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "EMPTY_SIDE_MASK",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                f"x_mid={x_mid}",
        }


    # ========================================================
    # MASK-CONTAINING Z RANGE
    # ========================================================

    z_area = (
        m_side
        .reshape(
            X * Y,
            Z,
        )
        .sum(
            axis=0
        )
    )


    present_z = np.sort(
        np.where(
            z_area > 0
        )[0]
    )


    if len(
        present_z
    ) == 0:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "NO_Z_MASK",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                "no mask-containing z slices",
        }


    # ========================================================
    # PICK CENTRAL SLICES
    # ========================================================

    try:

        z_list = (
            pick_z_by_percentiles(
                present_z,
                cfg.z_percents,
            )
        )


    except Exception as e:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "BAD_Z_PICK",

            "path_padded":
                str(out_npy),

            "z_indices":
                None,

            "vmin":
                None,

            "vmax":
                None,

            "info":
                repr(e),
        }


    # ========================================================
    # SHARED BBOX FROM ALL SELECTED MASK SLICES
    # ========================================================

    union2 = np.zeros(
        (
            X,
            Y,
        ),
        dtype=bool,
    )


    for z in z_list:

        union2 |= (
            keep_largest_cc_2d(
                m_side[
                    :,
                    :,
                    z,
                ],
                connectivity=8,
            )
        )


    if union2.sum() == 0:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "EMPTY_UNION_LCC",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                None,

            "vmax":
                None,

            "info":
                "empty selected union",
        }


    xs = np.where(
        union2
    )[0]


    ys = np.where(
        union2
    )[1]


    min_x = int(
        xs.min()
    )

    max_x = int(
        xs.max()
    )

    min_y = int(
        ys.min()
    )

    max_y = int(
        ys.max()
    )


    # ========================================================
    # SAME DUKE BBOX BUFFER
    # ========================================================

    min_x = max(
        0,
        min_x - cfg.buf_x,
    )


    max_x = min(
        X - 1,
        max_x + cfg.buf_x,
    )


    min_y = max(
        0,
        min_y - cfg.buf_y,
    )


    max_y = min(
        Y - 1,
        max_y + cfg.buf_y,
    )


    # ========================================================
    # EXTRACT
    # ========================================================

    pre_slices = []

    post_slices = []

    mask_slices = []


    try:

        for z in z_list:


            pre2 = pre[
                min_x:
                max_x + 1,

                min_y:
                max_y + 1,

                z,
            ]


            post2 = post[
                min_x:
                max_x + 1,

                min_y:
                max_y + 1,

                z,
            ]


            mask2 = (
                m_side[
                    min_x:
                    max_x + 1,

                    min_y:
                    max_y + 1,

                    z,
                ]
                .astype(
                    np.float32
                )
            )


            # ================================================
            # FIX SIZE WITHOUT INTERPOLATION
            # ================================================

            pre2 = (
                pad_or_center_crop_2d(
                    pre2,
                    cfg.target_hw,
                    cfg.target_hw,
                    0.0,
                )
                .astype(
                    np.float32
                )
            )


            post2 = (
                pad_or_center_crop_2d(
                    post2,
                    cfg.target_hw,
                    cfg.target_hw,
                    0.0,
                )
                .astype(
                    np.float32
                )
            )


            mask2 = (
                pad_or_center_crop_2d(
                    mask2,
                    cfg.target_hw,
                    cfg.target_hw,
                    0.0,
                )
                .astype(
                    np.float32
                )
            )


            pre_slices.append(
                pre2
            )

            post_slices.append(
                post2
            )

            mask_slices.append(
                mask2
            )


    except Exception as e:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "CROP_ERROR",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                None,

            "vmax":
                None,

            "info":
                repr(e),
        }


    # ========================================================
    # VERIFY SLICE COUNT
    # ========================================================

    if len(
        pre_slices
    ) != SLICE_COUNT:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "WRONG_SLICE_COUNT",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                None,

            "vmax":
                None,

            "info":
                f"got {len(pre_slices)}",
        }


    # ========================================================
    # SAME NORMALIZATION AS DUKE
    #
    # ONE MIN AND ONE MAX FOR THE ENTIRE PATIENT:
    #
    #     all selected PRE
    #     +
    #     all selected POST
    #
    # MASK NOT INCLUDED.
    # ========================================================

    stack20 = np.stack(
        pre_slices
        + post_slices,
        axis=0,
    ).astype(
        np.float32
    )


    if not np.isfinite(
        stack20
    ).all():

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "NONFINITE_INTENSITY",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                None,

            "vmax":
                None,

            "info":
                "NaN or Inf detected",
        }


    vmin = float(
        stack20.min()
    )


    vmax = float(
        stack20.max()
    )


    den = (
        vmax - vmin
    )


    if den < 1e-8:

        stack20_norm = (
            np.zeros_like(
                stack20,
                dtype=np.float32,
            )
        )

    else:

        stack20_norm = (
            stack20
            - vmin
        ) / den


    stack20_norm = np.clip(
        stack20_norm,
        0.0,
        1.0,
    ).astype(
        np.float32
    )


    pre_norm = (
        stack20_norm[
            :SLICE_COUNT
        ]
    )


    post_norm = (
        stack20_norm[
            SLICE_COUNT:2 * SLICE_COUNT
        ]
    )


    # ========================================================
    # INTERLEAVE CHANNELS
    # ========================================================

    channels = []


    for i in range(SLICE_COUNT):

        channels.append(
            pre_norm[i]
        )

        channels.append(
            post_norm[i]
        )

        channels.append(
            mask_slices[i]
        )


    out = np.stack(
        channels,
        axis=0,
    ).astype(
        np.float32
    )


    # ========================================================
    # FINAL SHAPE
    # ========================================================

    expected = (
        N_CHANNELS,
        cfg.target_hw,
        cfg.target_hw,
    )


    if out.shape != expected:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "BAD_OUTPUT_SHAPE",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                vmin,

            "vmax":
                vmax,

            "info":
                (
                    f"{out.shape} "
                    f"!= {expected}"
                ),
        }


    # ========================================================
    # SAVE
    #
    # NOTE:
    # The barrel roll has ALREADY been physically applied.
    # ========================================================

    try:

        np.save(
            out_npy,
            out,
        )


    except Exception as e:

        return {

            "patient_id":
                patient_id,

            "tumor_side":
                tumor_side,

            "status":
                "SAVE_ERROR",

            "path_padded":
                str(out_npy),

            "z_indices":
                json.dumps(
                    z_list
                ),

            "vmin":
                vmin,

            "vmax":
                vmax,

            "info":
                repr(e),
        }


    return {

        "patient_id":
            patient_id,

        "tumor_side":
            tumor_side,

        "status":
            "OK",

        "path_padded":
            str(out_npy),

        "z_indices":
            json.dumps(
                z_list
            ),

        "z_first":
            int(
                present_z[0]
            ),

        "z_last":
            int(
                present_z[-1]
            ),

        "vmin":
            vmin,

        "vmax":
            vmax,

        "rotation":
            "90deg_clockwise_before_crop",

        "info":
            (
                f"unique_z="
                f"{len(set(z_list))}"
            ),
    }


# ============================================================
# PREPARE I-SPY METADATA
# ============================================================

def validate_and_prepare_metadata(
    df,
    subject_col,
    side_col,
    grade_col,
):

    required = {
        subject_col,
        side_col,
        grade_col,
    }


    missing = (
        required
        - set(df.columns)
    )


    if missing:

        raise ValueError(
            "CSV missing columns: "
            f"{sorted(missing)}\n\n"
            "Available columns:\n"
            f"{list(df.columns)}"
        )


    df = df.copy()


    df["patient_id"] = (
        df[subject_col]
        .apply(
            normalize_ispy_id
        )
    )


    df["tumor_side"] = (
        df[side_col]
        .astype(str)
        .str.upper()
        .str.strip()
    )


    # Accept common formats
    df["tumor_side"] = (
        df["tumor_side"]
        .replace(
            {
                "LEFT": "L",
                "RIGHT": "R",
                "LT": "L",
                "RT": "R",
            }
        )
    )


    df["bpe_grade"] = (
        pd.to_numeric(
            df[grade_col],
            errors="coerce",
        )
    )


    df = df[
        df["tumor_side"]
        .isin(
            [
                "L",
                "R",
            ]
        )
    ].copy()


    df = df[
        df["bpe_grade"]
        .isin(
            [
                1,
                2,
                3,
                4,
            ]
        )
    ].copy()


    df["bpe_grade"] = (
        df["bpe_grade"]
        .astype(int)
    )


    df["binary_label"] = (
        df["bpe_grade"]
        >= 3
    ).astype(int)


    # ========================================================
    # HANDLE DUPLICATES
    # ========================================================

    dup = df[
        df.duplicated(
            "patient_id",
            keep=False,
        )
    ]


    if not dup.empty:

        conflicts = []


        for pid, group in (
            dup.groupby(
                "patient_id"
            )
        ):

            sides = (
                group[
                    "tumor_side"
                ]
                .unique()
                .tolist()
            )


            grades = (
                group[
                    "bpe_grade"
                ]
                .unique()
                .tolist()
            )


            if (
                len(sides) > 1
                or
                len(grades) > 1
            ):

                conflicts.append(
                    (
                        pid,
                        sides,
                        grades,
                    )
                )


        if conflicts:

            raise ValueError(
                "Conflicting duplicate rows:\n"
                f"{conflicts[:10]}"
            )


        df = (
            df.drop_duplicates(
                "patient_id",
                keep="first",
            )
        )


    return (
        df.reset_index(
            drop=True
        )
    )


# ============================================================
# BUILD I-SPY EXTERNAL MASTER CSV
# ============================================================

def build_external_master(
    metadata_df,
    results_df,
    out_dir,
):

    usable = results_df[
        results_df[
            "status"
        ].isin(
            [
                "OK",
                "SKIP_EXISTS",
            ]
        )
    ].copy()


    usable = usable[
        usable[
            "path_padded"
        ].map(
            os.path.exists
        )
    ].copy()


    path_map = dict(
        zip(
            usable[
                "patient_id"
            ].astype(str),

            usable[
                "path_padded"
            ].astype(str),
        )
    )


    master = metadata_df[
        metadata_df[
            "patient_id"
        ].isin(
            path_map.keys()
        )
    ].copy()


    master[
        "path_padded"
    ] = (
        master[
            "patient_id"
        ]
        .map(
            path_map
        )
    )


    master["split"] = (
        "external"
    )


    master = master[
        [
            "path_padded",
            "patient_id",
            "bpe_grade",
            "binary_label",
            "split",
        ]
    ].copy()


    master = (
        master
        .reset_index(
            drop=True
        )
    )


    if master.empty:

        raise RuntimeError(
            "No successfully processed "
            "I-SPY patients."
        )


    master_path = (
        out_dir
        / f"ispy_external_master_{DATASET_TAG}.csv"
    )


    master.to_csv(
        master_path,
        index=False,
    )


    return master


# ============================================================
# CHANNEL MANIFEST
# ============================================================

def write_channel_manifest(
    out_dir,
    z_percents,
):

    rows = []

    ch = 0


    for p in z_percents:

        rows.extend(
            [
                {
                    "channel":
                        ch,

                    "slice_percentile":
                        p,

                    "modality":
                        "pre",
                },

                {
                    "channel":
                        ch + 1,

                    "slice_percentile":
                        p,

                    "modality":
                        "post",
                },

                {
                    "channel":
                        ch + 2,

                    "slice_percentile":
                        p,

                    "modality":
                        "mask",
                },
            ]
        )


        ch += 3


    pd.DataFrame(
        rows
    ).to_csv(
        out_dir
        / f"channel_manifest_{DATASET_TAG}.csv",
        index=False,
    )


# ============================================================
# WORKER COUNT
# ============================================================

def resolve_workers(
    requested,
    n_tasks,
):

    if requested > 0:

        workers = requested


    else:

        slurm_cpus = (
            os.environ.get(
                "SLURM_CPUS_PER_TASK"
            )
        )


        if slurm_cpus:

            workers = int(
                slurm_cpus
            )


        else:

            workers = min(
                os.cpu_count()
                or 1,
                8,
            )


    return max(
        1,
        min(
            workers,
            max(
                n_tasks,
                1,
            ),
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()


    ap.add_argument(
        "--base_dir",
        default=DEFAULT_BASE_DIR,
    )


    ap.add_argument(
        "--csv_path",
        default=DEFAULT_CSV_PATH,
    )


    ap.add_argument(
        "--out_dir",
        default=DEFAULT_OUT_DIR,
    )


    ap.add_argument(
        "--subject_col",
        default=SUBJECT_COL,
    )


    ap.add_argument(
        "--side_col",
        default=SIDE_COL,
    )


    ap.add_argument(
        "--grade_col",
        default=GRADE_COL,
    )


    ap.add_argument(
        "--mask_name",
        default=MASK_NAME,
    )


    ap.add_argument(
        "--pre_name",
        default=PRE_NAME,
    )


    ap.add_argument(
        "--post_name",
        default=POST_NAME,
    )


    ap.add_argument(
        "--z_percents",
        type=parse_percentiles,
        default=tuple(
            DEFAULT_Z_PERCENTS
        ),
    )


    ap.add_argument(
        "--target_hw",
        type=int,
        default=TARGET_HW,
    )


    ap.add_argument(
        "--buf_x",
        type=int,
        default=BUF_X,
    )


    ap.add_argument(
        "--buf_y",
        type=int,
        default=BUF_Y,
    )


    ap.add_argument(
        "--workers",
        type=int,
        default=0,
    )


    ap.add_argument(
        "--max_cases",
        type=int,
        default=0,
    )


    ap.add_argument(
        "--overwrite",
        action="store_true",
    )


    ap.add_argument(
        "--print_every",
        type=int,
        default=25,
    )


    args = ap.parse_args()


    # ========================================================
    # PATHS
    # ========================================================

    base_dir = (
        Path(
            args.base_dir
        )
        .expanduser()
        .resolve()
    )


    csv_path = (
        Path(
            args.csv_path
        )
        .expanduser()
        .resolve()
    )


    out_dir = (
        Path(
            args.out_dir
        )
        .expanduser()
        .resolve()
    )


    if not base_dir.exists():

        raise FileNotFoundError(
            f"base_dir does not exist:\n"
            f"{base_dir}"
        )


    if not csv_path.exists():

        raise FileNotFoundError(
            f"csv_path does not exist:\n"
            f"{csv_path}"
        )


    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # METADATA
    # ========================================================

    raw_meta = (
        pd.read_csv(
            csv_path
        )
    )


    metadata_df = (
        validate_and_prepare_metadata(
            raw_meta,
            args.subject_col,
            args.side_col,
            args.grade_col,
        )
    )


    if args.max_cases > 0:

        metadata_df = (
            metadata_df
            .head(
                args.max_cases
            )
            .copy()
        )


    tasks = [
        (
            str(
                row["patient_id"]
            ),

            str(
                row["tumor_side"]
            ),
        )

        for _, row
        in metadata_df.iterrows()
    ]


    # ========================================================
    # CONFIG
    # ========================================================

    cfg = WorkerConfig(

        base_dir=str(
            base_dir
        ),

        out_dir=str(
            out_dir
        ),

        z_percents=tuple(
            args.z_percents
        ),

        buf_x=int(
            args.buf_x
        ),

        buf_y=int(
            args.buf_y
        ),

        target_hw=int(
            args.target_hw
        ),

        mask_name=str(
            args.mask_name
        ),

        pre_name=str(
            args.pre_name
        ),

        post_name=str(
            args.post_name
        ),

        skip_if_exists=(
            not args.overwrite
        ),
    )


    workers = (
        resolve_workers(
            args.workers,
            len(tasks),
        )
    )


    # ========================================================
    # HEADER
    # ========================================================

    print(
        "=== I-SPY2 5-SLICE PREPROCESSING ===",
        flush=True,
    )


    print(
        f"Cases:       {len(tasks)}",
        flush=True,
    )


    print(
        f"Workers:     {workers}",
        flush=True,
    )


    print(
        f"Percentiles: "
        f"{list(cfg.z_percents)}",
        flush=True,
    )


    print(
        "Rotation:    "
        "90 degrees CLOCKWISE "
        "BEFORE side/crop",
        flush=True,
    )


    print(
        f"Output:      {out_dir}",
        flush=True,
    )


    print(
        f"Shape:       "
        f"({N_CHANNELS},"
        f"{cfg.target_hw},"
        f"{cfg.target_hw})",
        flush=True,
    )


    print(
        f"Overwrite:   "
        f"{args.overwrite}",
        flush=True,
    )


    # ========================================================
    # RUN
    # ========================================================

    results = []

    stats = {}


    with ProcessPoolExecutor(
        max_workers=workers
    ) as ex:


        futures = {

            ex.submit(
                run_one_patient,
                pid,
                side,
                cfg,
            ):
            (
                pid,
                side,
            )

            for pid, side
            in tasks
        }


        for done_idx, fut in enumerate(
            as_completed(
                futures
            ),
            start=1,
        ):


            pid, side = (
                futures[
                    fut
                ]
            )


            try:

                result = (
                    fut.result()
                )


            except Exception as e:

                result = {

                    "patient_id":
                        pid,

                    "tumor_side":
                        side,

                    "status":
                        "EXCEPTION",

                    "path_padded":
                        str(
                            out_dir
                            / (
                                f"{pid}"
                                f"_{N_CHANNELS}ch_2Ds.npy"
                            )
                        ),

                    "z_indices":
                        None,

                    "vmin":
                        None,

                    "vmax":
                        None,

                    "info":
                        repr(e),
                }


            results.append(
                result
            )


            status = (
                result[
                    "status"
                ]
            )


            stats[
                status
            ] = (
                stats.get(
                    status,
                    0,
                )
                + 1
            )


            if status not in (
                "OK",
                "SKIP_EXISTS",
            ):

                print(
                    f"[FAIL:{status}] "
                    f"{pid} "
                    f"({side}) "
                    f"-> "
                    f"{result['info']}",
                    flush=True,
                )


            elif (
                args.print_every > 0
                and
                (
                    done_idx
                    % args.print_every
                    == 0

                    or

                    done_idx
                    == len(tasks)
                )
            ):

                print(
                    f"Progress: "
                    f"{done_idx}/"
                    f"{len(tasks)} "
                    f"| {stats}",
                    flush=True,
                )


    # ========================================================
    # RESULTS
    # ========================================================

    results_df = (
        pd.DataFrame(
            results
        )
    )


    results_df = (
        results_df
        .sort_values(
            "patient_id"
        )
        .reset_index(
            drop=True
        )
    )


    results_df.to_csv(
        out_dir
        / f"processing_results_{DATASET_TAG}.csv",
        index=False,
    )


    # ========================================================
    # FAILURES
    # ========================================================

    failures_df = (
        results_df[
            ~results_df[
                "status"
            ].isin(
                [
                    "OK",
                    "SKIP_EXISTS",
                ]
            )
        ]
        .copy()
    )


    failures_df.to_csv(
        out_dir
        / f"failures_{DATASET_TAG}.csv",
        index=False,
    )


    # ========================================================
    # CHANNEL MANIFEST
    # ========================================================

    write_channel_manifest(
        out_dir,
        cfg.z_percents,
    )


    # ========================================================
    # MASTER CSV
    # ========================================================

    master = (
        build_external_master(
            metadata_df,
            results_df,
            out_dir,
        )
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n=== SUMMARY ===",
        flush=True,
    )


    for k in sorted(
        stats
    ):

        print(
            f"{k}: "
            f"{stats[k]}",
            flush=True,
        )


    print(
        "\nClass counts:",
        flush=True,
    )


    print(
        master[
            "binary_label"
        ]
        .value_counts()
        .sort_index(),
        flush=True,
    )


    print(
        "\nMaster CSV:",
        out_dir
        / f"ispy_external_master_{DATASET_TAG}.csv",
        flush=True,
    )


    print(
        "Results CSV:",
        out_dir
        / f"processing_results_{DATASET_TAG}.csv",
        flush=True,
    )


    print(
        "Failures CSV:",
        out_dir
        / f"failures_{DATASET_TAG}.csv",
        flush=True,
    )


    print(
        "Channels CSV:",
        out_dir
        / f"channel_manifest_{DATASET_TAG}.csv",
        flush=True,
    )


if __name__ == "__main__":
    main()
