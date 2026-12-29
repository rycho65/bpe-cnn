#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Plucks the 1, 3, 5, 10 and 15 slice datasets out of the finished 3D files, and
writes the CSVs that the training scripts read. Run build_3d_volumes.py first.

    <patient>_3d.npy  ->  cut_slices_from_3d.py  ->  slice files + CSVs

Nothing is resampled, cropped or rescaled here. The slices are exact copies of
the 3D file, so all models see the same pixel size, brightness and breast.

Step 1. Read patient_list.csv.
Step 2. For each patient, open the 3D file and find the Z planes with breast.
Step 3. For each slice count, pick planes between 30% and 70% of the way
        through the breast (same percentages as the original scripts).
Step 4. Save each set as (3 x slices, 275, 275), in the order the training
        scripts expect: pre, post, mask, pre, post, mask, ...
Step 5. Write the CSVs. Every model gets the same patients and same folds:
          duke_<model>_12v34.csv    ispy_<model>_12v34.csv    (main task)
          duke_<model>_123v4.csv    ispy_<model>_123v4.csv    (Grade 4 task)
        where <model> is 1slice, 3slice, 5slice, 10slice, 15slice or 3d.

FUNCTION DICTIONARY
===================
get_file_path(data_folder, model_name, dataset, patient_id)
    Purpose: the one place that decides where each file lives.
    Output:  Path.

cut_one_patient(dataset, patient_id, data_folder)
    Purpose: steps 2-4 for one patient.
    Output:  dictionary listing which Z planes were used.
    Side effect: writes five .npy files.

write_training_csvs(patient_table, data_folder)
    Purpose: step 5.
    Output:  none.
    Side effect: writes 24 CSV files (12 with --only_dataset).

main()
    Runs steps 1-5 in order.

CLASS DICTIONARY
================
None. Each patient only needs an ID and a dataset name.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# How far through the breast each slice is taken from, in percent.
# Copied from the original 1, 3, 5, 10 and 15 slice scripts.
SLICE_PERCENTS = {
    1: [50],
    3: [30, 50, 70],
    5: [30, 40, 50, 60, 70],
    10: [30, 34, 39, 43, 48, 52, 57, 61, 66, 70],
    15: [30, 33, 36, 39, 41, 44, 47, 50, 53, 56, 59, 61, 64, 67, 70],
}


def get_file_path(data_folder, model_name, dataset, patient_id):
    """
    Purpose: the one place that decides where each file lives.
    Inputs:  model_name is "3d", "1slice", "5slice", and so on.
    Output:  for example <data_folder>/5slice/duke/Breast_MRI_001_5slice.npy
             The 3D files are directly in <data_folder>/duke and /ispy.
    """
    if model_name == "3d":
        return Path(data_folder) / dataset / f"{patient_id}_3d.npy"
    return Path(data_folder) / model_name / dataset / f"{patient_id}_{model_name}.npy"


def cut_one_patient(dataset, patient_id, data_folder):
    """
    Purpose: pluck all five slice sets out of one 3D file.
    Inputs:  dataset ("duke" or "ispy"), patient_id, data_folder.
    Output:  dictionary listing which Z planes were used.
    """
    # np.load() reads the whole file. Its shape is (3, X, Y, Z).
    volume = np.load(get_file_path(data_folder, "3d", dataset, patient_id))

    # Channel 2 is the mask. Keep the Z planes that contain any breast, which
    # skips the empty padding at both ends.
    breast_planes = np.flatnonzero(volume[2].any(axis=(0, 1)))

    row = {"dataset": dataset, "patient_id": patient_id}
    for slice_count, percents in SLICE_PERCENTS.items():
        # Turn each percentage into a plane number. With 101 breast planes,
        # 30% is the plane at position 30.
        positions = [int(np.round(percent / 100 * (len(breast_planes) - 1))) for percent in percents]
        chosen_planes = breast_planes[positions]

        # Pick those planes: (3, X, Y, slices).
        chosen_slices = volume[:, :, :, chosen_planes]
        # Put slices first: (slices, 3, X, Y).
        chosen_slices = chosen_slices.transpose(3, 0, 1, 2)
        # Merge the first two axes: (slices x 3, X, Y). This gives the order
        # pre, post, mask of slice 1, then pre, post, mask of slice 2, ...
        chosen_slices = chosen_slices.reshape(slice_count * 3, *volume.shape[1:3])

        # transpose() only changes how memory is viewed, so copy it into one
        # continuous block before saving. This keeps np.load() fast in training.
        output_path = get_file_path(data_folder, f"{slice_count}slice", dataset, patient_id)
        np.save(output_path, np.ascontiguousarray(chosen_slices))
        row[f"planes_{slice_count}slice"] = str(chosen_planes.tolist())
    return row


def write_training_csvs(patient_table, data_folder):
    """
    Purpose: write the CSVs in the format the training scripts already read.
    Inputs:  patient_table (patient_list.csv) and data_folder.
    Output:  none. Files go in <data_folder>/csv.
    """
    csv_folder = Path(data_folder) / "csv"
    csv_folder.mkdir(exist_ok=True)

    model_names = ["3d"] + [f"{slice_count}slice" for slice_count in SLICE_PERCENTS]
    # The lowest grade that counts as "high" (label 1) in each task.
    lowest_high_grade = {"12v34": 3, "123v4": 4}

    for model_name in model_names:
        for task_name, lowest_grade in lowest_high_grade.items():
            for dataset in ("duke", "ispy"):
                patients = patient_table[patient_table["dataset"] == dataset]
                if patients.empty:
                    continue  # Left out by --only_dataset, so write no CSV.
                training_csv = pd.DataFrame({
                    "path_padded": [
                        str(get_file_path(data_folder, model_name, dataset, patient_id))
                        for patient_id in patients["patient_id"]
                    ],
                    "patient_id": patients["patient_id"].to_numpy(),
                    "bpe_grade": patients["bpe_grade"].to_numpy(),
                    "binary_label": (patients["bpe_grade"] >= lowest_grade).astype(int).to_numpy(),
                })
                # Duke is split into five folds. I-SPY2 is only for testing.
                if dataset == "duke":
                    training_csv["fold_id"] = patients["fold_id"].astype(int).to_numpy()
                else:
                    training_csv["split"] = "external"
                training_csv.to_csv(csv_folder / f"{dataset}_{model_name}_{task_name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--data_folder", required=True, help="output_folder of build_3d_volumes.py")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test_patients", type=int, default=0,
                        help="Only run the first N patients of each dataset (0 = everyone)")
    parser.add_argument("--only_dataset", choices=["duke", "ispy"],
                        help="Only use this dataset (default: both)")
    arguments = parser.parse_args()

    # Step 1. Read the patient list.
    patient_table = pd.read_csv(arguments.patient_list)
    if arguments.only_dataset:
        patient_table = patient_table[patient_table["dataset"] == arguments.only_dataset]
    if arguments.test_patients > 0:
        patient_table = patient_table.groupby("dataset").head(arguments.test_patients)

    data_folder = Path(arguments.data_folder)
    for slice_count in SLICE_PERCENTS:
        for dataset in ("duke", "ispy"):
            (data_folder / f"{slice_count}slice" / dataset).mkdir(parents=True, exist_ok=True)

    # Steps 2-4. ProcessPoolExecutor (Python standard library) runs patients on
    # several CPU cores. job.result() re-raises any error from the worker, so a
    # missing 3D file stops the script instead of being skipped.
    rows = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        jobs = [
            pool.submit(cut_one_patient, patient.dataset, patient.patient_id, str(data_folder))
            for patient in patient_table.itertuples()
        ]
        for finished_count, job in enumerate(as_completed(jobs), start=1):
            rows.append(job.result())
            if finished_count % 25 == 0 or finished_count == len(jobs):
                print(f"Cut slices: {finished_count}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).sort_values(["dataset", "patient_id"]).to_csv(data_folder / "slice_log.csv", index=False)

    # Step 5. Write the CSVs only after every patient has succeeded.
    write_training_csvs(patient_table, data_folder)
    print(f"DONE: {len(rows)} patients. Training CSVs are in {data_folder / 'csv'}")


# Worker processes import this file. This check stops them from running main().
if __name__ == "__main__":
    main()
