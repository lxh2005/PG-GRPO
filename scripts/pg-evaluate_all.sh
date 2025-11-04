#!/bin/bash

export PRIVATE_DATA_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/outputs"
export DATASET_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/data"
export PROJECT_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main"
export VALIDATION_DATASET_ROOT="/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/PG-GRPO-validation"

cd "$PROJECT_ROOT"

export PYTHONPATH="${PROJECT_ROOT}/src:$PYTHONPATH"

export MODEL_NAME=Qwen2.5-VL-7B-Instruct_pg_grpo_without_linear
export CHECKPOINT=checkpoint-500  
export BATCH_SIZE=32
# export TEST_SAMPLES=500

export ACC_WEIGHT=1.0
export FMT_WEIGHT=1.0
export PHYSICS_WEIGHT=1.0
export BALANCED_K=1.0
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NUM_GPUS=4
export PINN_DEVICE=cuda
echo "Model: ${MODEL_NAME}/${CHECKPOINT}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Physics Weight: ${PHYSICS_WEIGHT}"
echo "Test Samples: ${TEST_SAMPLES}"

# Evaluate each dataset
echo ""
echo "[1/6] Evaluating videoMME..."
python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --dataset_name "eval_videomme" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}

echo ""
echo "[2/6] Evaluating TempCompass..."
python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --dataset_name "eval_tempcompass" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}



echo ""
echo "[3/6] Evaluating NExTQA..."
python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --dataset_name "eval_nextqa" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}

echo ""
echo "[4/6] Evaluating MVBench..."
python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --dataset_name "eval_mvbench" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}

echo ""
echo "[1/6] Evaluating CLEVRER..."
python ${PROJECT_ROOT}/src/eval/pg_eval_clevrer.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}

echo ""
echo "[6/6] Evaluating MMVU..."
python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
    --dataset_name "eval_mmvu" \
    --batch_size ${BATCH_SIZE} \
    --acc_weight ${ACC_WEIGHT} \
    --fmt_weight ${FMT_WEIGHT} \
    --physics_weight ${PHYSICS_WEIGHT} \
    --balanced_k ${BALANCED_K} \
    --pinn_device ${PINN_DEVICE}

#echo ""
#echo "[7/7] Evaluating STAR..."
#python ${PROJECT_ROOT}/src/eval/pg_eval_general_videor1.py \
#    --model_name "${MODEL_NAME}/${CHECKPOINT}" \
#    --dataset_name "eval_star" \
#    --batch_size ${BATCH_SIZE} \
#    --acc_weight ${ACC_WEIGHT} \
#    --fmt_weight ${FMT_WEIGHT} \
#    --physics_weight ${PHYSICS_WEIGHT} \
#    --balanced_k ${BALANCED_K} \
#    --pinn_device ${PINN_DEVICE}

echo "FINISHED"
