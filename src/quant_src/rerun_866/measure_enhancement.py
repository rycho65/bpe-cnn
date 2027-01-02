#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Measures quantitative BPE for the same 866 Duke and 145 I-SPY2 patients as the
CNNs, in the SAME BREAST. It replaces duke_script_quant.py and
ipsy_script_quant.py. Run score_quantitative.py afterwards.

    quantitative BPE (%) = 100 x (FGT volume enhancing by at least k %)
                               / (volume of the whole breast)
    enhancement (%)      = 100 x (post - pre) / pre

Step 1. Read patient_list.csv (the corrected tumor sides).
Step 2. For each patient, load pre, post, breast mask and FGT mask.
          Duke only: also load the tumor mask and take it out of the FGT.
          I-SPY2 only: check that the FGT file lines up with the scan.
Step 3. Keep the breast OPPOSITE the recorded tumor side. This calls the same
        function that made the CNN images, so the breast cannot differ.
Step 4. Get the enhancement of every FGT voxel in that breast.
Step 5. Work out quantitative BPE for every k from 0 to 300.
Step 6. Save one row per patient. If anyone failed, exit with an error.

WHAT CHANGED FROM THE OLD SCRIPTS
=================================
1. Duke side: from patient_list.csv. It used to be guessed from the tumor
   segmentation. That guess is still saved, to count how often they disagree.
2. Left and right are split where the CNN preprocessing splits them, and only
   the largest connected piece of breast is kept.
3. FGT outside that breast mask is not counted.
4. I-SPY2 goes up to k = 300 like Duke. It used to stop at 150.
5. Voxels that are 0 before contrast get the same tiny value in both datasets.
Scans are NOT resampled to 1 mm here. The answer is a ratio of two volumes, so
voxel size cancels out, and blending voxels would change their enhancement.

FUNCTION DICTIONARY
===================
load_i_spy2_fgt_mask(patient_folder, breast_mask)
    Purpose: load the I-SPY2 FGT mask and check that it lines up.
    Input:   patient folder; 3D True/False mask of both breasts.
    Output:  3D True/False mask. Raises an error if it does not line up.

measure_one_patient(patient)
    Purpose: steps 2-5 for one patient.
    Input:   one Patient (from build_3d_volumes.py).
    Output:  dictionary for the CSV, or an error message.

main()
    Runs steps 1-6 in order.
    Side effect: writes the CSV.

CLASS DICTIONARY
================
None defined here. Patient (dataset, patient_id, tumor_side) comes from
build_3d_volumes.py.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib  # Third-party library that reads NIfTI (.nii.gz) scans.
import numpy as np
import pandas as pd

# From this project (src/preprocess_src/rerun_866). The sbatch file adds that
# folder to PYTHONPATH, which is the list of places Python looks for imports.
from build_3d_volumes import DATASETS, YIHUI_FOLDER, Patient, find_breast_to_analyze

DUKE_TUMOR_FOLDER = Path(YIHUI_FOLDER) / "Duke/data_nnunet/output003_processed_intersecwbox"
ENHANCEMENT_THRESHOLDS = np.arange(0, 301)  # k = 0, 1, 2, ... 300 percent.
# A voxel that is 0 before contrast would mean dividing by 0. Use this fraction
# of the scan's brightness range instead (same value as the old Duke script).
ZERO_REPLACEMENT_FRACTION = 0.0001
# 1.0 means two masks are identical.
SMALLEST_MASK_OVERLAP = 0.99


def load_i_spy2_fgt_mask(patient_folder, breast_mask):
    """
    Purpose: load the I-SPY2 FGT mask and check that it lines up with the scan.
    Inputs:  patient_folder; breast_mask - both breasts, from the NIfTI file.
    Output:  3D True/False mask of the FGT.
    How:     the FGT is only stored as .npy, which has no position information.
             The same folder has a .npy breast mask. If that one matches the
             NIfTI breast mask, the FGT lines up too. A flipped file would not.
    """
    breast_from_npy = np.load(patient_folder / "temp/mask_breast/pre_contrast.npy") > 0.5
    # Channel 2 is the FGT, as in the old script.
    fgt_mask = np.load(patient_folder / "temp/mask_final/pre_contrast.npy")[2] > 0.5
    if breast_from_npy.shape != breast_mask.shape or fgt_mask.shape != breast_mask.shape:
        raise ValueError(f"Shapes differ: NIfTI {breast_mask.shape}, npy breast "
                         f"{breast_from_npy.shape}, npy FGT {fgt_mask.shape}")
    # Dice overlap: 2 x shared voxels / total voxels in both masks.
    overlap = 2 * (breast_from_npy & breast_mask).sum() / (breast_from_npy.sum() + breast_mask.sum())
    if overlap < SMALLEST_MASK_OVERLAP:
        raise ValueError(f"The npy and NIfTI breast masks only overlap by {overlap:.3f}")
    return fgt_mask


def measure_one_patient(patient):
    """
    Purpose: steps 2-5 of the File Description for one patient.
    Input:   one Patient.
    Output:  dictionary with quantitative BPE at every k, or an error message.
    """
    row = {"dataset": patient.dataset, "patient_id": patient.patient_id,
           "breast_used": "R" if patient.tumor_side == "L" else "L", "error": ""}
    try:
        # Step 2. DATASETS gives the same pre, post and breast files as the CNNs.
        files = DATASETS[patient.dataset]
        patient_folder = Path(files.folder) / patient.patient_id
        pre_scan = nib.load(patient_folder / files.pre_name).get_fdata()
        post_scan = nib.load(patient_folder / files.post_name).get_fdata()
        both_breasts = nib.load(patient_folder / files.mask_name).get_fdata() > files.mask_threshold
        if patient.dataset == "duke":
            fgt_mask = nib.load(patient_folder / "predicted_FGT_mask_2.nii.gz").get_fdata() >= 1
            tumor_mask = nib.load(DUKE_TUMOR_FOLDER / f"{patient.patient_id}.nii.gz").get_fdata() > 0
        else:
            fgt_mask = load_i_spy2_fgt_mask(patient_folder, both_breasts)
            tumor_mask = np.zeros_like(both_breasts)  # I-SPY2 has no tumor mask.

        volumes = [pre_scan, post_scan, both_breasts, fgt_mask, tumor_mask]
        if len({volume.shape for volume in volumes}) != 1:
            raise ValueError(f"Shapes differ: {[volume.shape for volume in volumes]}")

        # Turn I-SPY2 like the CNN preprocessing does, so left and right are correct.
        if files.rotate:
            pre_scan, post_scan, both_breasts, fgt_mask, tumor_mask = [
                np.rot90(volume, k=-1, axes=(0, 1)) for volume in volumes]

        # Step 3. Shared with the CNN preprocessing.
        breast = find_breast_to_analyze(both_breasts, patient.tumor_side)
        # "&" keeps voxels that are in both masks. "~" means NOT.
        fgt_in_breast = fgt_mask & breast & ~tumor_mask
        if not fgt_in_breast.any():
            raise ValueError("No FGT in the breast being analyzed")

        # Only for checking: which side has more segmented tumor? This repeats
        # the old rule. Right is at low X, so compare around the middle X.
        if tumor_mask.any():
            x_positions = np.flatnonzero(both_breasts.any(axis=(1, 2)))
            x_center = int(0.5 * (x_positions[0] + x_positions[-1]))
            left_tumor_is_bigger = tumor_mask[x_center:].sum() > tumor_mask[:x_center].sum()
            row["breast_old_script_used"] = "R" if left_tumor_is_bigger else "L"

        # Step 4. volume[mask] picks out only the voxels where the mask is True.
        pre_values, post_values = pre_scan[fgt_in_breast], post_scan[fgt_in_breast]
        zero_before_contrast = pre_values == 0
        pre_values[zero_before_contrast] = ZERO_REPLACEMENT_FRACTION * (pre_scan.max() - pre_scan.min())
        enhancement = 100 * (post_values - pre_values) / pre_values
        if not np.isfinite(enhancement).all():
            raise ValueError("Some enhancement values are not real numbers")

        # Step 5. Count FGT voxels at or above each k. Sorting once and using
        # np.searchsorted() is much faster than comparing every voxel 301 times.
        # It returns how many sorted values are below k, so the rest are >= k.
        enhancement.sort()
        voxels_at_or_above = len(enhancement) - np.searchsorted(enhancement, ENHANCEMENT_THRESHOLDS, side="left")
        breast_voxels = int(breast.sum())
        row.update({
            "breast_voxels": breast_voxels,
            "fgt_voxels": len(enhancement),
            "fgt_percent_of_breast": 100 * len(enhancement) / breast_voxels,
            "fgt_zero_before_contrast": int(zero_before_contrast.sum()),
            "tumor_voxels_in_breast": int((tumor_mask & breast).sum()),
            "median_fgt_enhancement": float(np.median(enhancement)),
        })
        for k, voxel_count in zip(ENHANCEMENT_THRESHOLDS, voxels_at_or_above):
            row[f"bpe_k{k}"] = 100 * voxel_count / breast_voxels
    except Exception as error:
        # Record the problem and move on, so one run lists every bad patient.
        row["error"] = repr(error)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test_patients", type=int, default=0,
                        help="Only run the first N patients of each dataset (0 = everyone)")
    arguments = parser.parse_args()

    # Step 1. itertuples() gives one row at a time.
    patient_table = pd.read_csv(arguments.patient_list)
    if arguments.test_patients > 0:
        patient_table = patient_table.groupby("dataset").head(arguments.test_patients)
    patients = [Patient(row.dataset, row.patient_id, row.tumor_side) for row in patient_table.itertuples()]

    # Steps 2-5. ProcessPoolExecutor (Python standard library) measures several
    # patients at once on different CPU cores. map() keeps them in order.
    rows = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        for row in pool.map(measure_one_patient, patients):
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(patients):
                print(f"Measured {len(rows)}/{len(patients)}", flush=True)

    # Step 6.
    results = pd.DataFrame(rows)
    Path(arguments.output_csv).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(arguments.output_csv, index=False)

    if "breast_old_script_used" in results:
        checked = results.dropna(subset=["breast_old_script_used"])
        different = (checked["breast_old_script_used"] != checked["breast_used"]).sum()
        print(f"Duke: the tumor segmentation picks a DIFFERENT breast in {different} of {len(checked)} patients")
    print(f"Saved {arguments.output_csv}")

    failed = results[results["error"] != ""]
    if len(failed) > 0:
        print(failed[["dataset", "patient_id", "error"]].to_string(index=False))
        sys.exit(f"{len(failed)} patients failed (listed above)")


# Worker processes import this file. This check stops them from running main().
if __name__ == "__main__":
    main()
