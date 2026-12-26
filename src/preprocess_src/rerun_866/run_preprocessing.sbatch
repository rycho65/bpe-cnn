#!/bin/bash
#SBATCH --job-name=build_866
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

# Stop at the first error, so slices are never cut from unfinished 3D files.
set -euo pipefail

# The two .py files and patient_list.csv must be in this folder.
CODE_FOLDER="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/rerun_866"
OUTPUT_FOLDER="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/data/rerun_866"

# First word after the script name, or 0 (everyone) if there is none.
TEST_PATIENTS="${1:-0}"
# Tests go in their own folder, so they never mix with the real files.
if [[ "$TEST_PATIENTS" != "0" ]]; then
    OUTPUT_FOLDER="${OUTPUT_FOLDER}_test"
fi

# One thread per worker. Otherwise 8 workers would each try to use every core.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u "$CODE_FOLDER/build_3d_volumes.py" \
    --patient_list "$CODE_FOLDER/patient_list.csv" \
    --output_folder "$OUTPUT_FOLDER" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --test_patients "$TEST_PATIENTS"

python -u "$CODE_FOLDER/cut_slices_from_3d.py" \
    --patient_list "$CODE_FOLDER/patient_list.csv" \
    --data_folder "$OUTPUT_FOLDER" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --test_patients "$TEST_PATIENTS"
