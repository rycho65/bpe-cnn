#!/bin/bash
#SBATCH --job-name=ispy2_15slice
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail

SCRIPT="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/15_slice_ipsy.py"
BASE_DIR="/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/data/bilateral"
CSV_PATH="/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/BPE_grading_post_contrast_1.csv"
OUT_DIR="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/data15/ispy-2dnpy_15slice"

for required_file in "$SCRIPT" "$CSV_PATH"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: Required file does not exist: $required_file" >&2
        exit 1
    fi
done

if [[ ! -d "$BASE_DIR" ]]; then
    echo "ERROR: I-SPY2 base directory does not exist: $BASE_DIR" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

python -u "$SCRIPT" \
    --base_dir "$BASE_DIR" \
    --csv_path "$CSV_PATH" \
    --out_dir "$OUT_DIR" \
    --z_percents "30,33,36,39,41,44,47,50,53,56,59,61,64,67,70" \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --target_hw 275 \
    --buf_x 12 \
    --buf_y 8

# Add --overwrite above only when intentionally replacing existing NPYs.