#!/bin/bash
#SBATCH --job-name=build_866_ispy2
#SBATCH --output=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.out
#SBATCH --error=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Builds the 3D files, then cuts the slices out of them. CPU only, no GPU.
# Activate your Python environment before running sbatch.
#
# Quick test (3 patients per dataset):  sbatch run_preprocessing.sbatch 3
# Everyone:                             sbatch run_preprocessing.sbatch
#
# I-SPY2 only, with the 2nd scan after contrast as "post" (saved in its own folder):
#   sbatch --export=ALL,ISPY_POST_PHASE=2 run_preprocessing.sbatch 3     (quick test)
#   sbatch --export=ALL,ISPY_POST_PHASE=2 run_preprocessing.sbatch       (all 145)

# Stop at the first error, so slices are never cut from unfinished 3D files.
set -euo pipefail

# Root of the repo. Every project path below is built from this.
PROJECT_ROOT="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root"

# Where the two .py files live.
CODE_FOLDER="$PROJECT_ROOT/src/preprocess_src/rerun_866"
# The patient list is kept with the other CSVs, not next to the code.
PATIENT_LIST="$PROJECT_ROOT/data_csv/rerun_866/patient_list.csv"
# Generated .npy files and training CSVs (gitignored).
OUTPUT_FOLDER="$PROJECT_ROOT/data/rerun_866"

# Another I-SPY2 phase gets its own folder and skips Duke, which does not change.
# ${NAME:-1} means: use NAME if it was given in --export, otherwise 1.
ISPY_POST_PHASE="${ISPY_POST_PHASE:-1}"
ONLY_DATASET=""
if [[ "$ISPY_POST_PHASE" != "1" ]]; then
    OUTPUT_FOLDER="${OUTPUT_FOLDER}_ispy_phase${ISPY_POST_PHASE}"
    ONLY_DATASET="--only_dataset ispy"
fi

# First word after the script name, or 0 (everyone) if there is none.
TEST_PATIENTS="${1:-0}"
# Tests go in their own folder, so they never mix with the real files.
if [[ "$TEST_PATIENTS" != "0" ]]; then
    OUTPUT_FOLDER="${OUTPUT_FOLDER}_test"
fi

# One thread per worker. Otherwise 8 workers would each try to use every core.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u "$CODE_FOLDER/build_3d_volumes.py" \
    --patient_list "$PATIENT_LIST" \
    --output_folder "$OUTPUT_FOLDER" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --test_patients "$TEST_PATIENTS" \
    --ispy_post_phase "$ISPY_POST_PHASE" \
    $ONLY_DATASET

python -u "$CODE_FOLDER/cut_slices_from_3d.py" \
    --patient_list "$PATIENT_LIST" \
    --data_folder "$OUTPUT_FOLDER" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --test_patients "$TEST_PATIENTS" \
    $ONLY_DATASET

# For a new phase, print the enhancement summary at the end of the log.
# A test has too few patients for it.
if [[ "$ISPY_POST_PHASE" != "1" && "$TEST_PATIENTS" == "0" ]]; then
    python -u "$CODE_FOLDER/check_signal.py" \
        --patient_list "$PATIENT_LIST" \
        --data_folder "$OUTPUT_FOLDER" \
        --workers "$SLURM_CPUS_PER_TASK" \
        $ONLY_DATASET
fi
