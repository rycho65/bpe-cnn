#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Measures three things that could hide the BPE signal from the model. It only
reads the finished 5-slice files and changes nothing. CPU only, no GPU.

  Question 1. DILUTION: how much of each image is breast? The model averages
              over the whole image, so background waters the breast down.
  Question 2. BRIGHT DOTS: does a handful of very bright breast pixels use up
              most of the 0-1 brightness range and squash everything else?
  Question 3. BRIGHT CHEST WALL: how much of the pre-to-post change in the
              image happens OUTSIDE the breast (heart, vessels, chest wall)?

Step 1. Read patient_list.csv.
Step 2. For each patient, load the 5-slice file and measure the numbers above.
Step 3. Save one row per patient to signal_check.csv.
Step 4. Print a summary, the most squashed patients, and how well each simple
        number separates high BPE (grades 3-4) from low BPE by itself.

HOW TO READ STEP 4
==================
AUROC 0.5 = useless, 1.0 = perfect. Below 0.5 = lower values mean higher BPE.
"enhancement_relative" ignores the brightness scale. "enhancement_scaled" is
what the model is given. If relative is clearly better than scaled, then the
0-1 scaling is damaging the signal.

FUNCTION DICTIONARY
===================
measure_one_patient(dataset, patient_id, bpe_grade, data_folder)
    Purpose: step 2 for one patient.
    Input:   three values from patient_list.csv; the preprocessing folder.
    Output:  dictionary of measurements.

main()
    Runs steps 1-4 in order.
    Side effect: writes signal_check.csv and prints the summary.

CLASS DICTIONARY
================
None. Each patient is one dictionary, which becomes one row of the CSV.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MEASUREMENTS = [
    "breast_fraction", "typical_brightness", "brightness_p999",
    "range_used_by_dots", "change_outside_breast",
    "enhancement_scaled", "enhancement_relative",
]


def measure_one_patient(dataset, patient_id, bpe_grade, data_folder):
    """
    Purpose: measure dilution, bright dots and outside signal for one patient.
    Inputs:  dataset ("duke" or "ispy"), patient_id, bpe_grade, data_folder.
    Output:  dictionary of measurements.
    How:     compare breast pixels (mask = 1) with everything else.
    """
    # The file is (15, X, Y): pre, post, mask of slice 1, then slice 2, ...
    # reshape() turns it into (5 slices, 3 channels, X, Y).
    file_path = Path(data_folder) / "5slice" / dataset / f"{patient_id}_5slice.npy"
    image = np.load(file_path)
    image = image.reshape(-1, 3, *image.shape[1:])
    pre, post, breast = image[:, 0], image[:, 1], image[:, 2] > 0.5

    # pre[breast] picks out only the pixels where the mask is True.
    pre_breast, post_breast = pre[breast], post[breast]
    all_breast_brightness = np.concatenate([pre_breast, post_breast])

    # 99.9% of breast pixels are darker than this. Preprocessing maps the single
    # brightest pixel of the whole 3D breast to 1.0, so a value of 0.4 here
    # means the brightest 0.1% of pixels take up the top 60% of the range.
    brightness_p999 = float(np.percentile(all_breast_brightness, 99.9))

    # Total size of the pre-to-post change, inside the breast and everywhere.
    change = np.abs(post - pre)
    total_change = float(change.sum())

    average_enhancement = float(post_breast.mean() - pre_breast.mean())
    return {
        "dataset": dataset,
        "patient_id": patient_id,
        "high_bpe": int(bpe_grade >= 3),
        "breast_fraction": float(breast.mean()),
        "typical_brightness": float(np.median(all_breast_brightness)),
        "brightness_p999": brightness_p999,
        "range_used_by_dots": 1 - brightness_p999,
        "change_outside_breast": 1 - float(change[breast].sum()) / max(total_change, 1e-6),
        "enhancement_scaled": average_enhancement,
        # Dividing by the pre brightness cancels out the 0-1 scale.
        "enhancement_relative": average_enhancement / max(float(pre_breast.mean()), 1e-6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--data_folder", required=True, help="output folder of the preprocessing job")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only_dataset", choices=["duke", "ispy"],
                        help="Only use this dataset (default: both)")
    arguments = parser.parse_args()

    # Step 1. Read the patient list.
    patients = pd.read_csv(arguments.patient_list)
    if arguments.only_dataset:
        patients = patients[patients["dataset"] == arguments.only_dataset]

    # Step 2. ProcessPoolExecutor (Python standard library) measures patients on
    # several CPU cores. map() keeps them in order, and stops the script if any
    # file is missing.
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        rows = list(pool.map(
            measure_one_patient, patients["dataset"], patients["patient_id"], patients["bpe_grade"],
            [arguments.data_folder] * len(patients), chunksize=8))

    # Step 3. Save every patient.
    table = pd.DataFrame(rows)
    output_path = Path(arguments.data_folder) / "signal_check.csv"
    table.to_csv(output_path, index=False)

    # Step 4. Summarize each dataset separately.
    for dataset, group in table.groupby("dataset"):
        print(f"\n===== {dataset}: {len(group)} patients =====")
        # quantile() gives the value below which 5%, 50% or 95% of patients fall.
        print(group[MEASUREMENTS].quantile([0.05, 0.5, 0.95]).T.round(3).to_string())

        print("\nHow well does each number alone separate high from low BPE?")
        for name in MEASUREMENTS:
            # roc_auc_score() is from scikit-learn.
            print(f"  {name:24s} AUROC {roc_auc_score(group['high_bpe'], group[name]):.3f}")

        print("\nMost squashed by bright dots (look at these by eye):")
        worst = group.nlargest(5, "range_used_by_dots")
        print(worst[["patient_id", "range_used_by_dots", "typical_brightness"]].round(3).to_string(index=False))
    print(f"\nSaved {output_path}")


# Worker processes import this file. This check stops them from running main().
if __name__ == "__main__":
    main()
