#!/bin/bash
#SBATCH --job-name=quant_866
#SBATCH --output=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.out
#SBATCH --error=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

# Quantitative BPE on the same patients, breasts and folds as the CNNs.
# CPU only, no GPU. Activate your Python environment before running sbatch.
#
# Quick test (3 patients per dataset, measuring only):  sbatch run_quantitative.sbatch 3
# Everyone, then score and compare with the CNNs:       sbatch run_quantitative.sbatch

# Stop at the first error, so unfinished measurements are never scored.
set -euo pipefail

PROJECT_ROOT="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root"
CODE_FOLDER="$PROJECT_ROOT/src/quant_src/rerun_866"
PATIENT_LIST="$PROJECT_ROOT/data_csv/rerun_866/patient_list.csv"
CNN_FOLDER="$PROJECT_ROOT/results/rerun_866/12v34"
OUTPUT_FOLDER="$CNN_FOLDER/quantitative"

# Lets Python import build_3d_volumes.py, which picks the breast for the CNNs.
export PYTHONPATH="$PROJECT_ROOT/src/preprocess_src/rerun_866"
# One thread per worker. Otherwise 8 workers would each try to use every core.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# First word after the script name, or 0 (everyone) if there is none.
TEST_PATIENTS="${1:-0}"
MEASUREMENTS="$OUTPUT_FOLDER/measurements.csv"
# A test gets its own file, so it never replaces the real one.
if [[ "$TEST_PATIENTS" != "0" ]]; then
    MEASUREMENTS="$OUTPUT_FOLDER/measurements_test.csv"
fi

python -u "$CODE_FOLDER/measure_enhancement.py" \
    --patient_list "$PATIENT_LIST" \
    --output_csv "$MEASUREMENTS" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --test_patients "$TEST_PATIENTS"

# A few test patients are not enough to choose k or a cutoff.
if [[ "$TEST_PATIENTS" == "0" ]]; then
    python -u "$CODE_FOLDER/score_quantitative.py" \
        --measurements_csv "$MEASUREMENTS" \
        --patient_list "$PATIENT_LIST" \
        --cnn_folder "$CNN_FOLDER" \
        --output_folder "$OUTPUT_FOLDER"
fi
