#!/bin/bash

# Available datasets: CLEVRER, videoMME, TempCompass, STAR, NExTQA, MVBench, MMVU
# Default: CLEVRER

# Path configuration
export PRIVATE_DATA_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/outputs"
export DATASET_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/data"
export PROJECT_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main"
export VALIDATION_DATASET_ROOT="/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/PG-GRPO-validation"

cd "$PROJECT_ROOT"

# Setup Python path
export PYTHONPATH="${PROJECT_ROOT}/src:$PYTHONPATH"

# Get dataset name from command line argument, default to CLEVRER
DATASET_NAME="${1:-CLEVRER}"
echo "Selected dataset: $DATASET_NAME"

# Clean up old temporary evaluation files to free space
echo "Cleaning up old temporary files..."
find ./logs -name "*_temp.json" -type f -delete 2>/dev/null || true
find ./logs -name "*_metrics.json" -type f -mtime +7 -delete 2>/dev/null || true

# Check disk space
DISK_AVAILABLE=$(df "$PROJECT_ROOT" | awk 'NR==2 {print $4}')
echo "Available disk space: $(numfmt --to=iec $((DISK_AVAILABLE * 1024)) 2>/dev/null || echo $DISK_AVAILABLE KB)"

# Configuration
export MODEL_NAME=Qwen2.5-VL-7B-Instruct_clevrer_physics_grpo_without_pinn
export CHECKPOINT=checkpoint-334  
export BATCH_SIZE=32
# export TEST_SAMPLES=500

export CUDA_VISIBLE_DEVICES=3
export NUM_GPUS=1

# Physics reward configuration
export ACC_WEIGHT=1.0
export FMT_WEIGHT=1.0
export PHYSICS_WEIGHT=1.0
export BALANCED_K=1.0

# PINN device configuration
export PINN_DEVICE=cuda

echo "=========================================="
echo "Evaluating PG-GRPO Model with Physics Reward"
echo "PRIVATE_DATA_ROOT: ${PRIVATE_DATA_ROOT}"
echo "DATASET_ROOT: ${DATASET_ROOT}"
echo "VALIDATION_DATASET_ROOT: ${VALIDATION_DATASET_ROOT}"
echo "Model: ${MODEL_NAME}/${CHECKPOINT}"
echo "Dataset: ${DATASET_NAME}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Physics Weight: ${PHYSICS_WEIGHT}"
if [ -n "$TEST_SAMPLES" ]; then
    echo "Test Samples: ${TEST_SAMPLES} (via environment variable)"
fi
echo "=========================================="

# Determine dataset path based on dataset name
case "$DATASET_NAME" in
    CLEVRER)
        EVAL_SCRIPT="pg_eval_clevrer.py"
        echo ""
        echo "[1/1] Evaluating on CLEVRER dataset..."
        python ${PROJECT_ROOT}/src/eval/${EVAL_SCRIPT} \
            --model_name "${MODEL_NAME}/${CHECKPOINT}" \
            --batch_size ${BATCH_SIZE} \
            --acc_weight ${ACC_WEIGHT} \
            --fmt_weight ${FMT_WEIGHT} \
            --physics_weight ${PHYSICS_WEIGHT} \
            --balanced_k ${BALANCED_K} \
            --pinn_device ${PINN_DEVICE}
        ;;
    videoMME|TempCompass|STAR|NExTQA|MVBench|MMVU)
        EVAL_SCRIPT="pg_eval_general_videor1.py"
        echo ""
        echo "[1/1] Evaluating on ${DATASET_NAME} dataset..."
        python ${PROJECT_ROOT}/src/eval/${EVAL_SCRIPT} \
            --model_name "${MODEL_NAME}/${CHECKPOINT}" \
            --dataset_name "eval_${DATASET_NAME,,}" \
            --batch_size ${BATCH_SIZE} \
            --acc_weight ${ACC_WEIGHT} \
            --fmt_weight ${FMT_WEIGHT} \
            --physics_weight ${PHYSICS_WEIGHT} \
            --balanced_k ${BALANCED_K} \
            --pinn_device ${PINN_DEVICE}
        ;;
    *)
        echo "Unknown dataset: $DATASET_NAME"
        echo "Available datasets: CLEVRER, videoMME, TempCompass, STAR, NExTQA, MVBench, MMVU"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "Evaluation completed!"
echo "=========================================="