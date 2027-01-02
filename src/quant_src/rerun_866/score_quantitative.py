#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Scores quantitative BPE on the same folds as the CNNs, then compares them on
the same patients. Run measure_enhancement.py first.

Two different numbers have to be chosen, and both come from Duke only:
    k       how much a VOXEL must enhance to count (percent)
    cutoff  how much enhancing FGT makes a PATIENT high BPE (% of the breast)

Step 1. Read the measurements. Stop unless everyone in patient_list.csv is there.
Step 2. DUKE. For each of the 5 folds:
          a. On the other 4 folds, choose the k with the highest Spearman
             correlation with BPE grade, then the cutoff with the best F1.
          b. Score the held-out fold once.
        The CNNs also learn from those 4 folds (training + picking groups).
Step 3. I-SPY2. Choose k and the cutoff on all of Duke. Apply them unchanged.
Step 4. Repeat steps 2-3 with k fixed at 55, the value from Zhu et al.
Step 5. Read the CNN predictions and average the 3 seeds for each patient.
Step 6. Compare AUROCs with paired DeLong tests: every CNN against the
        quantitative method, and every slice model against 3D.
Step 7. Save and print everything.

What is saved in the output folder:
    duke_results.csv        k, cutoff and scores for each fold
    duke_predictions.csv    every Duke patient, scored by the fold that held it out
    ispy_predictions.csv    every I-SPY2 patient
    ispy_results.json       external scores with 95% confidence intervals
    comparisons.csv         every AUROC difference, 95% interval and p-value

FUNCTION DICTIONARY
===================
load_measurements(measurements_csv, patient_list_csv)
    Purpose: step 1.
    Output:  (duke_table, ispy_table).

choose_k(table)
    Purpose: find the k that tracks BPE grade best.
    Input:   Duke patients that may be used for choosing.
    Output:  (k, its Spearman correlation).

choose_cutoff(labels, scores)
    Purpose: find the patient cutoff with the best F1 score.
    Output:  float.

score_predictions(labels, scores, cutoff)
    Output:  dictionary: AUROC, sensitivity, specificity, PPV.

bootstrap_intervals(labels, scores, cutoff)
    Purpose: 95% confidence intervals, by resampling patients.
    Output:  dictionary of [low, high] for the same four scores.

score_both_datasets(duke_table, ispy_table, fixed_k)
    Purpose: steps 2 and 3. fixed_k=None means choose k on Duke.
    Output:  (fold results, Duke predictions, I-SPY2 predictions, I-SPY2 results).

load_cnn_predictions(cnn_folder, run_suffix, model)
    Purpose: step 5 for one CNN.
    Output:  (Duke table, I-SPY2 table), each with patient_id and score.

compare_aurocs(labels, scores_a, scores_b)
    Purpose: paired DeLong test.
    Output:  (difference in AUROC, its standard error).

compare_two_methods(name_a, name_b, duke_scores, ispy_scores)
    Purpose: step 6 for one pair.
    Output:  list of two dictionaries, one for Duke and one for I-SPY2.

holm_adjust(p_values)
    Purpose: correct p-values for doing several tests.
    Output:  list, in the same order.

main()
    Runs steps 1-7 in order.

CLASS DICTIONARY
================
None. Tables (pandas DataFrames) hold all the data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_auc_score

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [1, 2, 3]
SLICE_MODELS = ["1slice", "3slice", "5slice", "10slice", "15slice"]
PUBLISHED_K = 55  # Zhu et al.
LOWEST_HIGH_GRADE = 3  # Grades 3-4 are high BPE.


def load_measurements(measurements_csv, patient_list_csv):
    """
    Purpose: read the measurements and add each patient's grade and fold.
    Output:  (duke_table, ispy_table).
    How:     merge() matches rows by patient. It stops if anyone is missing,
             failed, or was measured in the wrong breast.
    """
    measurements = pd.read_csv(measurements_csv)
    patient_list = pd.read_csv(patient_list_csv)
    table = patient_list.merge(measurements, on=["dataset", "patient_id"], how="left", validate="one_to_one")
    if len(measurements) != len(patient_list) or table["breast_used"].isna().any():
        raise SystemExit("The measurements and patient_list.csv do not have the same patients")
    if table["error"].notna().any():
        raise SystemExit("Some patients failed in measure_enhancement.py. Fix those first.")
    if (table["breast_used"] == table["tumor_side"]).any():
        raise SystemExit("Some patients were measured in the tumor breast")
    # copy() stores the 300+ columns in one block, which pandas handles faster.
    table = table.copy()
    table["binary_label"] = (table["bpe_grade"] >= LOWEST_HIGH_GRADE).astype(int)
    return (table[table["dataset"] == "duke"].reset_index(drop=True),
            table[table["dataset"] == "ispy"].reset_index(drop=True))


def choose_k(table):
    """
    Purpose: find the k whose quantitative BPE best follows the BPE grade.
    Output:  (k, its correlation). The lowest k wins a tie.
    How:     Spearman correlation only looks at patient ORDER. It is 1 if a
             higher grade always means a higher score. spearmanr() is from SciPy.
    """
    best_k, best_correlation = None, -np.inf
    for k in range(0, 301):
        scores = table[f"bpe_k{k}"]
        if scores.nunique() < 2:
            continue  # Everyone has the same score, so there is no order.
        correlation = stats.spearmanr(scores, table["bpe_grade"]).statistic
        if correlation > best_correlation:
            best_k, best_correlation = k, float(correlation)
    return best_k, best_correlation


def choose_cutoff(labels, scores):
    """
    Purpose: find the cutoff with the best F1. Same rule as the CNNs.
    Output:  float. Patients at or above it are called high BPE.
    How:     precision_recall_curve() is from scikit-learn. It tries every
             score as a cutoff. Its last entry has no cutoff, so skip it.
    """
    precision, recall, cutoffs = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-9)
    return float(cutoffs[np.argmax(f1)])


def score_predictions(labels, scores, cutoff):
    """Output: dictionary with AUROC, sensitivity, specificity and PPV."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    called_high = scores >= cutoff
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        # The average of True/False values is the fraction that are True.
        "sensitivity": float(called_high[labels == 1].mean()),
        "specificity": float((~called_high[labels == 0]).mean()),
        "ppv": float(labels[called_high].mean()) if called_high.any() else float("nan"),
    }


def bootstrap_intervals(labels, scores, cutoff):
    """
    Purpose: 95% confidence intervals, by resampling patients.
    Output:  dictionary, for example {"auroc": [0.68, 0.84], ...}.
    How:     draw the same number of patients at random WITH repeats, 2000
             times, and score each draw. Keep the middle 95%.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    random_numbers = np.random.default_rng(0)
    draws = []
    while len(draws) < 2000:
        chosen = random_numbers.integers(0, len(labels), len(labels))
        # AUROC needs at least one high and one low patient.
        if labels[chosen].min() != labels[chosen].max():
            draws.append(score_predictions(labels[chosen], scores[chosen], cutoff))
    draws = pd.DataFrame(draws)
    # nanpercentile() skips draws where nobody was called high (no PPV).
    return {name: [float(value) for value in np.nanpercentile(draws[name], [2.5, 97.5])] for name in draws}


def score_both_datasets(duke_table, ispy_table, fixed_k=None):
    """
    Purpose: steps 2 and 3 of the File Description.
    Inputs:  both tables; fixed_k - use this k instead of choosing one.
    Output:  (fold_results, duke_predictions, ispy_predictions, ispy_results).
    """
    columns = ["patient_id", "bpe_grade", "binary_label"]

    # Step 2. Each fold takes one turn as the held-out test fold.
    fold_rows, duke_predictions = [], []
    for fold in FOLDS:
        choosing = duke_table[duke_table["fold_id"] != fold]
        testing = duke_table[duke_table["fold_id"] == fold]
        k = choose_k(choosing)[0] if fixed_k is None else fixed_k
        cutoff = choose_cutoff(choosing["binary_label"], choosing[f"bpe_k{k}"])
        scores = testing[f"bpe_k{k}"]
        fold_rows.append({"fold": fold, "k": k, "cutoff": cutoff,
                          **score_predictions(testing["binary_label"], scores, cutoff)})
        duke_predictions.append(testing[columns + ["fold_id"]].assign(
            score=scores, called_high=(scores >= cutoff).astype(int)))

    # Step 3. I-SPY2 is scored with numbers chosen on Duke only.
    k, correlation = choose_k(duke_table)
    if fixed_k is not None:
        k = fixed_k
        correlation = float(stats.spearmanr(duke_table[f"bpe_k{k}"], duke_table["bpe_grade"]).statistic)
    cutoff = choose_cutoff(duke_table["binary_label"], duke_table[f"bpe_k{k}"])
    scores = ispy_table[f"bpe_k{k}"]
    ispy_predictions = ispy_table[columns].assign(score=scores, called_high=(scores >= cutoff).astype(int))
    ispy_results = {
        "k": k, "cutoff": cutoff, "duke_spearman": correlation,
        "ispy_spearman": float(stats.spearmanr(scores, ispy_table["bpe_grade"]).statistic),
        "duke_median_score": float(duke_table[f"bpe_k{k}"].median()),
        "ispy_median_score": float(scores.median()),
        **score_predictions(ispy_table["binary_label"], scores, cutoff),
        "intervals_95": bootstrap_intervals(ispy_table["binary_label"], scores, cutoff),
    }
    return pd.DataFrame(fold_rows), pd.concat(duke_predictions), ispy_predictions, ispy_results


def load_cnn_predictions(cnn_folder, run_suffix, model):
    """
    Purpose: average one CNN's 3 seeds, so each patient has one score.
    Output:  (duke_scores, ispy_scores), tables with patient_id and score.
    """
    duke_tables, ispy_tables = [], []
    for seed in SEEDS:
        seed_folder = Path(cnn_folder) / f"{model}{run_suffix}" / f"seed_{seed}"
        ispy_tables.append(pd.read_csv(seed_folder / "ispy_predictions.csv"))
        for fold in FOLDS:
            duke_tables.append(pd.read_csv(seed_folder / f"fold_{fold}" / "duke_test_predictions.csv"))
    averages = []
    for tables in (duke_tables, ispy_tables):
        # groupby() collects each patient's rows, one from each seed.
        by_patient = pd.concat(tables).groupby("patient_id")["probability"]
        if (by_patient.size() != len(SEEDS)).any():
            raise SystemExit(f"{model}: some patients do not have exactly {len(SEEDS)} predictions")
        averages.append(by_patient.mean().rename("score").reset_index())
    return averages[0], averages[1]


def compare_aurocs(labels, scores_a, scores_b):
    """
    Purpose: paired DeLong test for two methods on the SAME patients.
    Output:  (AUROC of a minus AUROC of b, standard error of that difference).
    How:     AUROC is the chance that a high patient scores above a low one.
             So give every high patient the share of low patients it beats, and
             every low patient the share of high patients that beat it. How
             much those shares vary tells us how uncertain the AUROC is.
             Subtracting a and b patient by patient is what makes it paired.
    """
    labels = np.asarray(labels)
    shares = []
    for scores in (np.asarray(scores_a), np.asarray(scores_b)):
        # [:, None] turns the high scores into a column, so NumPy compares
        # every high patient with every low patient. A tie counts as half.
        high, low = scores[labels == 1][:, None], scores[labels == 0]
        wins = (high > low) + 0.5 * (high == low)
        shares.append((wins.mean(axis=1), wins.mean(axis=0)))
    high_difference = shares[0][0] - shares[1][0]
    low_difference = shares[0][1] - shares[1][1]
    variance = high_difference.var(ddof=1) / len(high_difference) + low_difference.var(ddof=1) / len(low_difference)
    return float(high_difference.mean()), float(np.sqrt(variance))


def compare_two_methods(name_a, name_b, duke_scores, ispy_scores):
    """
    Purpose: compare two methods on Duke and on I-SPY2.
    Inputs:  two names; duke_scores and ispy_scores - tables with the labels
             and one column of scores per method.
    Output:  list of two dictionaries.
    Concept: on Duke, every fold has its own model (or k), so scores from
             different folds are not on one scale. Compare within each fold,
             then average the 5 differences.
    """
    fold_differences, fold_errors = [], []
    for _, fold_table in duke_scores.groupby("fold_id"):
        difference, error = compare_aurocs(fold_table["binary_label"], fold_table[name_a], fold_table[name_b])
        fold_differences.append(difference)
        fold_errors.append(error)
    # Folds hold different patients, so their variances add up.
    duke_result = (np.mean(fold_differences), np.sqrt(np.sum(np.square(fold_errors))) / len(FOLDS))
    ispy_result = compare_aurocs(ispy_scores["binary_label"], ispy_scores[name_a], ispy_scores[name_b])

    rows = []
    for dataset, (difference, error) in (("duke", duke_result), ("ispy", ispy_result)):
        # norm.sf() is from SciPy: the chance of a value this far from 0.
        # Identical scores give an error of 0, so there is nothing to test.
        p_value = 2 * stats.norm.sf(abs(difference) / error) if error > 0 else 1.0
        rows.append({"dataset": dataset, "method_a": name_a, "method_b": name_b,
                     "auroc_a_minus_b": difference, "low_95": difference - 1.96 * error,
                     "high_95": difference + 1.96 * error, "p_value": p_value})
    return rows


def holm_adjust(p_values):
    """
    Purpose: correct p-values for doing several tests (Holm's method).
    How:     go from smallest to largest. Multiply the smallest by the number
             of tests, the next by one less, and so on. Never let it go down.
    """
    p_values = np.asarray(p_values)
    adjusted = np.empty(len(p_values))
    largest_so_far = 0.0
    for position, index in enumerate(np.argsort(p_values)):
        largest_so_far = max(largest_so_far, min(1.0, p_values[index] * (len(p_values) - position)))
        adjusted[index] = largest_so_far
    return adjusted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements_csv", required=True)
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--cnn_folder", required=True, help="results/rerun_866/12v34")
    parser.add_argument("--cnn_run_suffix", default="_breast_only_norm_augment")
    parser.add_argument("--output_folder", required=True)
    arguments = parser.parse_args()
    output_folder = Path(arguments.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # Steps 1-4.
    duke_table, ispy_table = load_measurements(arguments.measurements_csv, arguments.patient_list)
    fold_results, duke_predictions, ispy_predictions, ispy_results = score_both_datasets(duke_table, ispy_table)
    published_folds, _, _, published_ispy = score_both_datasets(duke_table, ispy_table, fixed_k=PUBLISHED_K)
    all_results = {"k_chosen_on_duke": ispy_results, f"k_fixed_at_{PUBLISHED_K}": published_ispy}

    # Step 5. Start with the labels and the quantitative scores, then add one
    # column for each CNN. validate stops the script if a patient repeats.
    duke_scores = duke_predictions.rename(columns={"score": "quantitative"})
    ispy_scores = ispy_predictions.rename(columns={"score": "quantitative"})
    for model in SLICE_MODELS + ["3d"]:
        duke_cnn, ispy_cnn = load_cnn_predictions(arguments.cnn_folder, arguments.cnn_run_suffix, model)
        duke_scores = duke_scores.merge(duke_cnn.rename(columns={"score": model}), on="patient_id",
                                        how="outer", validate="one_to_one")
        ispy_scores = ispy_scores.merge(ispy_cnn.rename(columns={"score": model}), on="patient_id",
                                        how="outer", validate="one_to_one")
    # how="outer" keeps unmatched patients and leaves their gaps empty.
    if duke_scores.isna().any().any() or ispy_scores.isna().any().any():
        raise SystemExit("The CNNs and the quantitative method do not have the same patients")

    # Step 6. Two families of questions, each corrected for its own tests.
    comparison_rows = []
    for model in SLICE_MODELS + ["3d"]:
        comparison_rows += compare_two_methods(model, "quantitative", duke_scores, ispy_scores)
    for model in SLICE_MODELS:
        comparison_rows += compare_two_methods(model, "3d", duke_scores, ispy_scores)
    comparisons = pd.DataFrame(comparison_rows)
    comparisons["holm_p_value"] = comparisons.groupby(["dataset", "method_b"])["p_value"].transform(holm_adjust)
    comparisons = comparisons.sort_values(["method_b", "dataset"], kind="stable")

    # Step 7.
    fold_results.to_csv(output_folder / "duke_results.csv", index=False)
    duke_predictions.sort_values("patient_id").to_csv(output_folder / "duke_predictions.csv", index=False)
    ispy_predictions.to_csv(output_folder / "ispy_predictions.csv", index=False)
    (output_folder / "ispy_results.json").write_text(json.dumps(all_results, indent=2))
    comparisons.to_csv(output_folder / "comparisons.csv", index=False)

    print("===== Duke, held-out folds =====")
    print(fold_results.round(3).to_string(index=False))
    print(f"Mean AUROC {fold_results['auroc'].mean():.3f}  (k = {PUBLISHED_K}: {published_folds['auroc'].mean():.3f})")
    print("\n===== I-SPY2 =====")
    print(json.dumps(all_results, indent=2))
    print("\n===== AUROC differences (a minus b) =====")
    print(comparisons.round(3).to_string(index=False))
    print(f"\nSaved in {output_folder}")


if __name__ == "__main__":
    main()
