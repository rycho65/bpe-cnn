#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Works out which I-SPY2 scan best matches Duke's first scan after contrast,
without knowing the injection time. The breast is used as the clock: after
contrast it brightens, then levels off. So measure how much of the LATER
brightening is already there in an early scan. It only reads the scans.

Step 1. Read patient_list.csv. Take all I-SPY2 patients and a random set of Duke.
Step 2. For each patient, average the brightness of the breast opposite the
        tumor in the pre scan and in every scan after contrast.
Step 3. Turn each average into a percent increase over the pre scan.
Step 4. Divide by the increase in a later scan. Example: +10% early and +20%
        later means the early scan had reached 0.50 of the later level.
Step 5. Save one row per patient, then print the typical patient.

HOW TO READ THE RESULT
======================
Compare Duke "reached_1" with I-SPY2 "reached_1" and "reached_2". The closest
one is the best match in time. The later scan is Duke post 3 and I-SPY2 phase 4,
which both start roughly 190-290 seconds after the first post scan.

FUNCTION DICTIONARY
===================
load_scans(patient)
    Purpose: open the pre scan and the scans after contrast.
    Input:   one Patient (from build_3d_volumes.py).
    Output:  list of 3D arrays. Item 0 is pre, item 1 is the 1st post, ...

measure_one_patient(patient)
    Purpose: steps 2-4 for one patient.
    Output:  dictionary of measurements, or an error message.

main()
    Runs steps 1-5 in order.
    Side effect: writes the CSV and prints the summary.

CLASS DICTIONARY
================
None defined here. Patient comes from build_3d_volumes.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib  # Third-party library that reads NIfTI (.nii.gz) scans.
import numpy as np
import pandas as pd

# From this project. Using the same folders and the same breast as preprocessing.
from build_3d_volumes import DATASETS, Patient, find_breast_to_analyze

# Which scan counts as the "later" one that the early scans are compared with.
LATER_PHASE = {"duke": 3, "ispy": 4}
# If the breast barely brightens even later on, the division is meaningless.
SMALLEST_LATER_INCREASE = 5.0  # percent


def load_scans(patient):
    """
    Purpose: open the pre scan and every scan needed after contrast.
    Input:   one Patient.
    Output:  list of 3D arrays, in time order, starting with pre.
    """
    folder = Path(DATASETS[patient.dataset].folder) / patient.patient_id
    if patient.dataset == "duke":
        # Duke has one file per scan.
        names = ["d2n_pre", "d2n_post", "d2n_post_2", "d2n_post_3"]
        return [nib.load(folder / f"{name}.nii.gz").get_fdata(dtype=np.float32) for name in names]

    # I-SPY2 keeps every scan in one file with shape (X, Y, Z, phases).
    all_phases = nib.load(folder / "image.nii.gz")
    scan_count = LATER_PHASE["ispy"] + 1
    if len(all_phases.shape) != 4 or all_phases.shape[3] < scan_count:
        raise ValueError(f"image.nii.gz has shape {all_phases.shape}, need {scan_count} phases")
    # dataobj is from nibabel. Slicing it reads only the phases asked for.
    volumes = np.asarray(all_phases.dataobj[..., :scan_count], dtype=np.float32)
    return [volumes[..., phase] for phase in range(scan_count)]


def measure_one_patient(patient):
    """
    Purpose: measure how quickly one breast brightens after contrast.
    Input:   one Patient.
    Output:  dictionary with increase_N (percent over pre) and reached_N (the
             fraction of the later increase) for each scan N, or an error.
    """
    row = {"dataset": patient.dataset, "patient_id": patient.patient_id, "error": ""}
    try:
        files = DATASETS[patient.dataset]
        mask = nib.load(Path(files.folder) / patient.patient_id / files.mask_name).get_fdata()
        scans = load_scans(patient)
        if any(scan.shape != mask.shape for scan in scans):
            raise ValueError(f"Shapes differ: mask {mask.shape}, scans {[scan.shape for scan in scans]}")

        # Turn I-SPY2 like preprocessing does, so left and right are correct.
        if files.rotate:
            mask = np.rot90(mask, k=-1, axes=(0, 1))
            scans = [np.rot90(scan, k=-1, axes=(0, 1)) for scan in scans]
        breast = find_breast_to_analyze(mask > files.mask_threshold, patient.tumor_side)

        # scan[breast] picks out only the voxels where the mask is True.
        averages = [float(scan[breast].mean()) for scan in scans]
        increases = [100 * (average - averages[0]) / averages[0] for average in averages]
        later_increase = increases[LATER_PHASE[patient.dataset]]
        for phase in range(1, len(scans)):
            row[f"increase_{phase}"] = increases[phase]
            if later_increase >= SMALLEST_LATER_INCREASE:
                row[f"reached_{phase}"] = increases[phase] / later_increase
    except Exception as error:
        # Record the problem and move on, so one bad patient does not stop the rest.
        row["error"] = repr(error)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--duke_patients", type=int, default=150,
                        help="How many random Duke patients to measure (866 = everyone)")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    # Step 1. random_state makes the "random" choice the same every time.
    table = pd.read_csv(arguments.patient_list)
    duke = table[table["dataset"] == "duke"]
    duke = duke.sample(min(arguments.duke_patients, len(duke)), random_state=0)
    chosen = pd.concat([duke, table[table["dataset"] == "ispy"]])
    patients = [Patient(row.dataset, row.patient_id, row.tumor_side) for row in chosen.itertuples()]

    # Steps 2-4. ProcessPoolExecutor (Python standard library) measures several
    # patients at once on different CPU cores. map() keeps them in order.
    rows = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        for row in pool.map(measure_one_patient, patients):
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(patients):
                print(f"Measured {len(rows)}/{len(patients)}", flush=True)

    # Step 5. Save everyone, then summarize.
    results = pd.DataFrame(rows)
    results.to_csv(arguments.output_csv, index=False)
    for dataset, group in results.groupby("dataset"):
        measured = group[group["error"] == ""]
        print(f"\n===== {dataset}: {len(measured)} measured, {len(group) - len(measured)} failed =====")
        # Keep columns this dataset has. Duke has 3 scans after contrast, I-SPY2 has 4.
        columns = [name for name in measured.columns if name.startswith(("increase", "reached"))]
        numbers = measured[columns].dropna(axis="columns", how="all")
        # quantile() gives the value below which 25%, 50% or 75% of patients fall.
        summary = numbers.quantile([0.25, 0.5, 0.75]).T
        summary["patients"] = numbers.count()
        print(summary.round(2).to_string())
        for failed in group[group["error"] != ""].head(5).itertuples():
            print(f"FAILED {failed.patient_id}: {failed.error}")
    print(f"\nSaved {arguments.output_csv}")


# Worker processes import this file. This check stops them from running main().
if __name__ == "__main__":
    main()
