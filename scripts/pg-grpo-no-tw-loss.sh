#!/bin/bash

# Environment Setup
export PYTHONPATH=./src:$PYTHONPATH

# CUDA Configuration
export CUDA_HOME=/home/work/cuda-12.2
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Parallel Processing Configuration
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Weights & Biases Configuration
export WANDB_MODE=offline
export WANDB_PROJECT=Qwen2.5-VL-7B-Video-GRPO
export WANDB_NAME=Qwen2.5-VL-7B-Instruct_pg_grpo_without_pinn_new

# Debug Mode
export DEBUG_MODE=false

# Path Configuration
export PRIVATE_DATA_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/outputs"
export DATASET_ROOT="/desay120T/ct/dev/uids1103/data/TW-GRPO-main/data"

MODEL_NAME="Qwen2.5-VL-7B-Instruct_pg_grpo_without_pinn_new"
PRETRAINED_MODEL_PATH="/desay120T/ct/dev/uidq8661/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5/"
TRAIN_JSONL_PATH="${DATASET_ROOT}/CLEVRER/clevrer_counterfactual_train.json"
OUTPUT_DIR="${PRIVATE_DATA_ROOT}/${MODEL_NAME}"
DS_CONFIG_PATH="scripts/zero3_offload.json"

# GPU Configuration 
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NPROC_PER_NODE=4

# Distributed Training Configuration
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29625  # 避免端口冲突，可根据需要修改

# Training Hyperparameters

export GENERATE_TEMPERATURE=1.0       # 生成温度 (0.7~1.2 建议区间)
export TRAIN_SAMPLES=2000             # 每轮训练样本数
export QUESTION_TYPE="mixed"          # single|multiple|mixed
export BALANCED_REWARD_START_STEP=0   # n步后再启用PINN (0=立即启用)

# Change to project root directory
cd "$(dirname "$0")/.."

#   
# Launch Training
torchrun --nproc_per_node=${NPROC_PER_NODE} \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    src/open_r1/pg_grpo.py \
    --model_name_or_path "${PRETRAINED_MODEL_PATH}" \
    --jsonl_path "${TRAIN_JSONL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --dataset_name xxx \
    --reward_funcs accuracy format physics \
    --loss_type grpo \
    --beta 0.00 \
    --alpha 1.70 \
    --balanced_reward_init_weight 0.0 \
    --balanced_reward_final_weight 0.0 \
    --num_train_epochs 1 \
    --max_steps 500 \
    --max_prompt_length 4096 \
    --max_completion_length 768 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_generations 4 \
    --train_samples ${TRAIN_SAMPLES} \
    --question_type ${QUESTION_TYPE} \
    --generate_temperature ${GENERATE_TEMPERATURE} \
    --learning_rate 1e-6 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-8 \
    --weight_decay 0.1 \
    --warmup_steps 0 \
    --max_grad_norm 20 \
    --logging_steps 1 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --save_only_model true \
    --report_to wandb \
    --run_name ${WANDB_NAME} \
    --bf16 true \
    --torch_dtype bfloat16 \
    --attn_implementation flash_attention_2 \
    --gradient_checkpointing true \
    --freeze_vision_modules true \
    --deepspeed "${DS_CONFIG_PATH}" \
    --use_peft false \
    --data_seed 42 \
    --trust_remote_code true \
    --remove_unused_columns false \
    --use_epsilon false \
    --use_dynamic_sampling false 

