#!/bin/bash
#SBATCH --job-name=changed_dataset_1vs4
#SBATCH --output=/gs/gsfs0/shared-lab/duong-lab/bpe_runs/outside/logs2/%x_%j.out
#SBATCH --error=/gs/gsfs0/shared-lab/duong-lab/bpe_runs/outside/logs2/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

# -----------------------------------------------------------------------------
# EDIT THESE FOUR PATHS.
# Both master CSVs must use path_padded values that point to the new
# 3-channel (3,H,W,Z) .npy volumes, typically (3,275,275,270).
# -----------------------------------------------------------------------------
TRAIN_SCRIPT="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/3d_partial_resnet.py"
DUKE_CSV="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/data/one_more_try/duke_3d_grades123_vs4.csv"
ISPY_CSV="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/data/one_more_try/ispy_3d_grades123_vs4.csv"
RUN_DIR="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/outputs/one_vs_four_updated_dataset_3d"

# If your cluster needs conda activation, uncomment and edit these lines.
# source /path/to/miniconda3/etc/profile.d/conda.sh
# conda activate YOUR_ENVIRONMENT

PYTHON_BIN="python"

# Same training settings as the supplied 10-slice SBATCH, except batch size
# and worker count reduced for full-volume memory use. AdamW is unchanged.
# Full-resolution 3D may still require a high-memory GPU at batch size 1.
TARGET_HW="275"
TARGET_Z="0"  # preserve native Z; set positive to center-pad/crop (e.g. 270)
LR="3e-5"
WEIGHT_DECAY="1e-4"
BATCH_SIZE="8"
MAX_EPOCHS="60"
PATIENCE="16"
POS_WEIGHT="2.0"
GRAD_CLIP="5.0"

BASE_CH="32"
GN_GROUPS="8"
HIDDEN_DIM="128"
ENC_DROPOUT="0.0"
HEAD_DROPOUT="0.00"

AUG_PROB="0.35"
GAMMA_MIN="0.95"
GAMMA_MAX="1.05"
CONTRAST_MIN="0.9"
CONTRAST_MAX="1.1"
BRIGHTNESS_DELTA="0.02"
NOISE_STD="0.01"
BLUR_PROB="0.05"
BLUR_SIGMA_MIN="0.3"
BLUR_SIGMA_MAX="0.7"
INTENSITY_SCALE_MIN="0.9"
INTENSITY_SCALE_MAX="1.1"

NUM_WORKERS="8"
SEED="13"
FOLDS="1,2,3,4,5"

for required_file in "$TRAIN_SCRIPT" "$DUKE_CSV" "$ISPY_CSV"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: Required file does not exist: $required_file" >&2
        exit 1
    fi
done

mkdir -p "$RUN_DIR"

echo "===== 3D BPE TRAINING ====="
echo "Host: $(hostname)"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-assigned by SLURM}"
echo "Duke CSV: $DUKE_CSV"
echo "ISPY CSV: $ISPY_CSV"
echo "Run directory: $RUN_DIR"
echo "Hidden dimension: $HIDDEN_DIM"

"$PYTHON_BIN" -u "$TRAIN_SCRIPT" \
    --duke_csv "$DUKE_CSV" \
    --ispy_csv "$ISPY_CSV" \
    --run_dir "$RUN_DIR" \
    --target_hw "$TARGET_HW" \
    --target_z "$TARGET_Z" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --batch_size "$BATCH_SIZE" \
    --max_epochs "$MAX_EPOCHS" \
    --patience "$PATIENCE" \
    --pos_weight "$POS_WEIGHT" \
    --grad_clip "$GRAD_CLIP" \
    --base_ch "$BASE_CH" \
    --gn_groups "$GN_GROUPS" \
    --hidden_dim "$HIDDEN_DIM" \
    --enc_dropout "$ENC_DROPOUT" \
    --head_dropout "$HEAD_DROPOUT" \
    --aug_prob "$AUG_PROB" \
    --gamma_min "$GAMMA_MIN" \
    --gamma_max "$GAMMA_MAX" \
    --contrast_min "$CONTRAST_MIN" \
    --contrast_max "$CONTRAST_MAX" \
    --brightness_delta "$BRIGHTNESS_DELTA" \
    --noise_std "$NOISE_STD" \
    --blur_prob "$BLUR_PROB" \
    --blur_sigma_min "$BLUR_SIGMA_MIN" \
    --blur_sigma_max "$BLUR_SIGMA_MAX" \
    --intensity_scale_min "$INTENSITY_SCALE_MIN" \
    --intensity_scale_max "$INTENSITY_SCALE_MAX" \
    --num_workers "$NUM_WORKERS" \
    --seed "$SEED" \
    --device cuda \
    --folds "$FOLDS"

echo "Finished successfully: $RUN_DIR"
