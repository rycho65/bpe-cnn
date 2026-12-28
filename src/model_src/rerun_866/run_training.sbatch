#!/bin/bash
#SBATCH --job-name=5slice_2+3
#SBATCH --output=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.out
#SBATCH --error=/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root/logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Trains one model with one seed: 5 Duke folds, then the I-SPY2 test.
# Activate your Python environment first. The logs folder above must already
# exist, or the job dies with no message.
#
#   sbatch run_training.sbatch MODEL SEED TASK
#   sbatch run_training.sbatch 5slice 1 12v34     (main task)
#   sbatch run_training.sbatch 3d 1 123v4         (Grade 4 task)
#
# If a job runs out of time, submit the same line again. Finished folds are kept.
#
# Faster: run the 5 folds as 5 jobs, one GPU each. The last to finish does I-SPY2.
#   for FOLD in 1 2 3 4 5; do sbatch --export=ALL,FOLDS=$FOLD run_training.sbatch 3d 1 12v34; done
#
# Optional extras go in --export. RUN_NAME keeps a test out of the real folder:
#   sbatch --export=ALL,LEARNING_RATE=1e-4,FOLDS=1,RUN_NAME=3d_lr1e-4 run_training.sbatch 3d 1 12v34
#   sbatch --export=ALL,BREAST_ONLY=yes,RUN_NAME=5slice_breast_only run_training.sbatch 5slice 1 12v34
#   sbatch --export=ALL,BREAST_ONLY=yes,FINAL_NORM=yes,RUN_NAME=5slice_breast_only_norm run_training.sbatch 5slice 1 12v34
#   sbatch --export=ALL,BREAST_ONLY=yes,STRONG_AUGMENT=yes,RUN_NAME=5slice_breast_only_augment run_training.sbatch 5slice 1 12v34

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: sbatch run_training.sbatch MODEL SEED TASK   (example: 5slice 1 12v34)" >&2
    exit 1
fi
MODEL="$1"
SEED="$2"
TASK="$3"

PROJECT="/gs/gsfs0/shared-lab/duong-lab/BPE_CNN/final/BPE-proj-root"
TRAIN_SCRIPT="$PROJECT/src/model_src/rerun_866/train_bpe_model.py"
PATIENT_LIST="$PROJECT/data_csv/rerun_866/patient_list.csv"
DATA_FOLDER="$PROJECT/data/rerun_866"

# The only two settings that differ between slices and 3D.
# ${NAME:-value} means: use NAME if it was given in --export, otherwise value.
if [[ "$MODEL" == "3d" ]]; then
    BATCH_SIZE=8
    LEARNING_RATE="${LEARNING_RATE:-3e-5}"
else
    BATCH_SIZE=20
    LEARNING_RATE="${LEARNING_RATE:-3e-4}"
fi

FOLDS="${FOLDS:-1,2,3,4,5}"
OUTPUT_FOLDER="$PROJECT/results/rerun_866/$TASK/${RUN_NAME:-$MODEL}/seed_$SEED"

EXTRA_OPTION=""
if [[ "${BREAST_ONLY:-no}" == "yes" ]]; then
    EXTRA_OPTION="--breast_only_average"
fi
# BatchNorm in front of the classifier, so patients are compared to each other.
if [[ "${FINAL_NORM:-no}" == "yes" ]]; then
    EXTRA_OPTION="$EXTRA_OPTION --final_norm"
fi
# Wider brightness changes, plus random shift, rotation and zoom.
if [[ "${STRONG_AUGMENT:-no}" == "yes" ]]; then
    EXTRA_OPTION="$EXTRA_OPTION --strong_augment"
fi

echo "$MODEL | seed $SEED | $TASK | batch $BATCH_SIZE | learning rate $LEARNING_RATE | folds $FOLDS | extras:${EXTRA_OPTION:- none}"
echo "Saving to $OUTPUT_FOLDER"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u "$TRAIN_SCRIPT" \
    --model "$MODEL" \
    --task "$TASK" \
    --seed "$SEED" \
    --batch_size "$BATCH_SIZE" \
    --learning_rate "$LEARNING_RATE" \
    --data_folder "$DATA_FOLDER" \
    --patient_list "$PATIENT_LIST" \
    --output_folder "$OUTPUT_FOLDER" \
    --folds "$FOLDS" \
    --workers "$SLURM_CPUS_PER_TASK" \
    $EXTRA_OPTION
