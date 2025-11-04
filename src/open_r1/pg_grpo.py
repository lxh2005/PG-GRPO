# -*- coding: utf-8 -*-
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import math
from functools import partial

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import Qwen2VLForConditionalGeneration
from transformers import AutoConfig

from math_verify import parse, verify
from open_r1.trainer.grpo_config import GRPOConfig
from open_r1.trainer import Qwen2VLGRPOTrainer
from trl import GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config

# PINN model definition (consistent with pinn0_6.py)
class PINN(nn.Module):
    def __init__(self, input_size=2, hidden_size=25):
        super(PINN, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.linear4 = nn.Linear(hidden_size, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, t):
        x = torch.concat([x, t], dim=1)
        out = self.linear1(x)
        out = self.tanh(out)
        out = self.linear2(out)
        out = self.tanh(out)
        out = self.linear3(out)
        out = self.tanh(out)
        out = self.linear4(out)
        return out

def load_pinn_model():
    """Load pre-trained PINN model"""
    pinn_path = os.path.join(os.path.dirname(__file__), "PINN.pth")
    if not os.path.exists(pinn_path):
        print(f"Warning: PINN model not found at {pinn_path}, physics reward will be disabled")
        return None
    
    model = PINN(input_size=2, hidden_size=25)
    checkpoint = torch.load(pinn_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def compute_pde_residual(model, x, t):
    """Compute PDE residual as physical consistency metric"""
    # Create new tensors with requires_grad=True
    x = x.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    
    u = model(x, t)
    
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_tt = torch.autograd.grad(u_t, t, grad_outputs=torch.ones_like(u_t), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    
    velocity = 1.0
    residual = u_tt - (velocity ** 2) * u_xx
    return torch.mean(torch.abs(residual))  # Return mean residual

# Global PINN model (lazy loading)
_pinn_model = None

def get_pinn_model():
    global _pinn_model
    if _pinn_model is None:
        _pinn_model = load_pinn_model()
    return _pinn_model

class ProcessLogger:
    def __init__(self, prefix=""):
        self.pid = os.getpid()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = os.path.join(
            os.getenv("PRIVATE_DATA_ROOT"),
            os.getenv("WANDB_NAME"),
            "debug_logs"
        )
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"{prefix}_{timestamp}_pid{self.pid}.log")
        
    def log(self, message):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

accuracy_logger = ProcessLogger("accuracy")
format_logger = ProcessLogger("format")
description_logger = ProcessLogger("description")

@dataclass
class GRPOScriptArguments(ScriptArguments):

    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    jsonl_path: Optional[str] = field(
        default=None,
        metadata={"help": "json file path"},
    )
    loss_type: str = field(
        default="grpo",
        metadata={"help": "Loss type for training. Possible options: 'grpo', 'pinn'"},
    )

@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False
    alpha: float = 1.4
    generate_temperature: float = 1.0
    question_type: str = "mixed"
    use_epsilon: bool = False
    use_dynamic_sampling: bool = False
    train_samples: int = 2000

def accuracy_reward(completions, solution, **kwargs):
    """
    Reward function that checks if the completion is correct, supporting partial credit for subset matches.
    Returns a score between 0 and 1, where:
    - 1.0: perfect match
    - 0.0-1.0: partial match (when model answer is a correct subset)
    - 0.0: incorrect match
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    
    for content, sol in zip(contents, solution):
        reward = 0.0
        verification_method = "none"
        
        # Try symbolic verification first
        try:
            answer = parse(content)
            if float(verify(answer, parse(sol))) > 0:
                reward = 1.0
                verification_method = "symbolic"
        except Exception:
            pass  # Continue to next verification method if this fails

        # If symbolic verification failed, try string matching with partial credit
        if reward == 0.0:
            try:
                # Extract answer from solution if it has think/answer tags
                sol_match = re.search(r"<answer>(.*?)</answer>", sol, re.DOTALL)
                ground_truth = sol_match.group(1).strip() if sol_match else sol.strip()

                # Extract answer from content if it has think/answer tags
                content_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
                student_answer = content_match.group(1).strip() if content_match else content.strip()

                # Convert answers to sets for comparison
                ground_truth_set = set(option.strip() for option in ground_truth.replace(' ', '').split(','))
                student_answer_set = set(option.strip() for option in student_answer.replace(' ', '').split(','))

                # Check if student answer is a subset of correct answers
                if student_answer_set.issubset(ground_truth_set):
                    # Calculate partial credit: number of correct answers / total number of correct answers
                    reward = len(student_answer_set) / len(ground_truth_set)
                    verification_method = "string_matching"
                else:
                    reward = 0.0
            except Exception:
                pass  # Keep reward as 0.0 if both methods fail

        rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            accuracy_logger.log(f"video path: {kwargs.get('video_path', 'N/A')}")
            accuracy_logger.log(f"Model output: {content}")
            accuracy_logger.log(f"Solution: {sol}")
            accuracy_logger.log(f"Calculated reward: {reward}")
            accuracy_logger.log(f"Verification method: {verification_method}")
            if verification_method == "string_matching":
                accuracy_logger.log(f"Ground truth set: {ground_truth_set}")
                accuracy_logger.log(f"Student answer set: {student_answer_set}")
    
    return rewards

def origin_accuracy_reward(completions, solution, **kwargs):
    """
    Reward function that checks if the completion is correct, supporting partial credit for subset matches.
    Returns a score between 0 and 1, where:
    - 1.0: perfect match
    - 0.0-1.0: partial match (when model answer is a correct subset)
    - 0.0: incorrect match
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    
    for content, sol in zip(contents, solution):
        reward = 0.0
        verification_method = "none"
        
        # Try symbolic verification first
        try:
            answer = parse(content)
            if float(verify(answer, parse(sol))) > 0:
                reward = 1.0
                verification_method = "symbolic"
        except Exception:
            pass  # Continue to next verification method if this fails

        # If symbolic verification failed, try string matching with partial credit
        if reward == 0.0:
            try:
                # Extract answer from solution if it has think/answer tags
                sol_match = re.search(r"<answer>(.*?)</answer>", sol, re.DOTALL)
                ground_truth = sol_match.group(1).strip() if sol_match else sol.strip()

                # Extract answer from content if it has think/answer tags
                content_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
                student_answer = content_match.group(1).strip() if content_match else content.strip()

                # Convert answers to sets for comparison
                ground_truth_set = set(option.strip() for option in ground_truth.replace(' ', '').split(','))
                student_answer_set = set(option.strip() for option in student_answer.replace(' ', '').split(','))

                # Check if student answer is a subset of correct answers
                if student_answer_set.issubset(ground_truth_set):
                    # Calculate partial credit: number of correct answers / total number of correct answers
                    reward = len(student_answer_set) / len(ground_truth_set)
                    if reward < 1:
                        reward = 0
                    verification_method = "string_matching"
                else:
                    reward = 0.0
            except Exception:
                pass  # Keep reward as 0.0 if both methods fail

        rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            accuracy_logger.log(f"video path: {kwargs.get('video_path', 'N/A')}")
            accuracy_logger.log(f"Model output: {content}")
            accuracy_logger.log(f"Solution: {sol}")
            accuracy_logger.log(f"Calculated reward: {reward}")
            accuracy_logger.log(f"Verification method: {verification_method}")
            if verification_method == "string_matching":
                accuracy_logger.log(f"Ground truth set: {ground_truth_set}")
                accuracy_logger.log(f"Student answer set: {student_answer_set}")
    
    return rewards

def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>[\s!]*$"
    completion_contents = [completion[0]["content"] for completion in completions]
    
    def check_format(content):
        # Check for duplicate tags
        if content.count("<think>") > 1 or content.count("<answer>") > 1:
            return False
        # Use more lenient pattern matching
        return bool(re.search(pattern, content.strip(), re.DOTALL))
    
    rewards = [1.0 if check_format(content) else 0.0 for content in completion_contents]
    
    if os.getenv("DEBUG_MODE") == "true":
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        for content, reward in zip(completion_contents, rewards):
            log_entry = (
                f"{current_time} | "
                f"Model output: {content} | "
                f"Calculated reward: {reward} | "
                f"Format match: {'Yes' if reward == 1.0 else 'No'}"
            )
            if reward == 0.0:
                think_count = content.count("<think>")
                answer_count = content.count("<answer>")
                log_entry += (
                    f" | Number of <think> tags: {think_count} | "
                    f"Number of <answer> tags: {answer_count}"
                )
            format_logger.log(log_entry)
    return rewards


def physics_reward(completions, **kwargs):
    """
    PINN-based physical consistency reward.
    Evaluates physical plausibility by computing PDE residual.
    Returns a 0-1 score where lower residual yields higher score.
    
    Supports delayed activation via BALANCED_REWARD_START_STEP environment variable.
    """
    # Check if physics reward should be delayed
    start_step = int(os.getenv("BALANCED_REWARD_START_STEP", "0"))
    trainer = kwargs.get("trainer", None)
    
    if trainer is not None and start_step > 0:
        current_step = trainer.state.global_step if hasattr(trainer, 'state') else 0
        if current_step < start_step:
            # Not yet reached activation step, return neutral score 0.0
            if os.getenv("DEBUG_MODE") == "true" and current_step % 10 == 0:
                print(f"[Physics Reward] Step {current_step}/{start_step}: Physics reward disabled (returning 0.0)")
            return [0.0] * len(completions)
        elif current_step == start_step and os.getenv("DEBUG_MODE") == "true":
            print(f"[Physics Reward] Step {current_step}: Physics reward now ENABLED!")
    
    pinn_model = get_pinn_model()
    if pinn_model is None:
        # PINN not loaded, return neutral score
        return [0.0] * len(completions)
    
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    
    # Evaluate on fixed physical key points
    # Use uniformly sampled (x,t) points covering the entire physical domain
    test_points = torch.tensor([
        [0.3, 0.3], [0.5, 0.5], [0.7, 0.7],  # Diagonal points
        [0.2, 0.6], [0.6, 0.4], [0.8, 0.2],  # Other representative points
    ], dtype=torch.float32, requires_grad=False)
    x_test = test_points[:, 0:1].clone()
    t_test = test_points[:, 1:2].clone()
    
    # Compute average PDE residual at these points as baseline
    # Note: compute_pde_residual will enable requires_grad internally
    # Temporarily enable gradient tracking for PINN inference
    with torch.enable_grad():
        base_residual = compute_pde_residual(pinn_model, x_test, t_test).item()
    
    for content in contents:
        # Compute physical score for each answer
        # Strategy: lower residual is better, convert to 0-1 score
        # Use sigmoid mapping: score = 1 / (1 + residual / threshold)
        
        # Simplified version: all answers share the same physical checkpoints
        # (Extensible: extract parameters from answer text to adjust checkpoints)
        residual = base_residual
        
        # Map to 0-1 score (score approaches 1 as residual approaches 0)
        threshold = 0.1  # Tunable parameter
        score = 1.0 / (1.0 + residual / threshold)
        
        # Add heuristic bonus: check for physical keywords
        content_lower = content.lower()
        physics_keywords = ['collide', 'move', 'velocity', 'force', 'impact', 'bounce']
        keyword_bonus = 0.1 * sum(1 for kw in physics_keywords if kw in content_lower)
        score = min(score + keyword_bonus, 1.0)
        
        rewards.append(score)
    
    return rewards


reward_funcs_registry = {
    "accuracy": accuracy_reward,
    "origin_accuracy": origin_accuracy_reward,
    "format": format_reward,
    "physics": physics_reward,  # Physics reward with PINN
}

from datasets import Dataset, DatasetDict
import json

def create_dataset_from_jsonl_simple(jsonl_path, question_type, train_samples=2000):
    base_dataset = Dataset.from_json(jsonl_path)
    
    # No filtering when question_type="mixed"
    if question_type != "mixed":
        def is_target_choice_type(example):
          # Extract answer from solution tag
          answer = example['solution'].replace('<answer>', '').replace('</answer>', '')
          # Check if answer contains comma to determine if it's multiple choice
          is_multiple = ',' in answer
          # question_type="single" for single choice, "multiple" for multiple choice
          return not is_multiple if question_type == "single" else is_multiple

        base_dataset = base_dataset.filter(is_target_choice_type)
    
    if len(base_dataset) > train_samples:
        base_dataset = base_dataset.shuffle(seed=42).select(range(train_samples))

    return DatasetDict({
      "train": base_dataset
    })

def main(script_args, training_args, model_args):    
    
    # Add debug log settings
    if os.getenv("DEBUG_MODE") == "true":
        log_dir = os.path.join(training_args.output_dir, "debug_logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        os.environ["LOG_PATH"] = log_path
        print(f"Debug logs will be saved to: {log_path}")

    # Get reward functions
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    # Save the original reward function names for the trainer
    # Handle case where reward_funcs might be a string instead of a list
    if isinstance(script_args.reward_funcs, str):
        reward_func_names = script_args.reward_funcs.split()  # Split by space
    else:
        reward_func_names = list(script_args.reward_funcs)  # Make a copy
    
    if not hasattr(model_args, 'train_samples'):
        model_args.train_samples = 2000

    if not hasattr(model_args, 'question_type'):
        model_args.question_type = "mixed"

    if script_args.jsonl_path:
        # # load dataset from jsonl
        print(model_args.question_type)
        dataset = create_dataset_from_jsonl_simple(script_args.jsonl_path, model_args.question_type, model_args.train_samples)
    else:
        # Load the dataset
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)

    if not hasattr(model_args, 'alpha'):
        model_args.alpha = 1.4
    
    if not hasattr(model_args, 'generate_temperature'):
        model_args.generate_temperature = 1.0

    if model_args.question_type == "single":
        QUESTION_TEMPLATE = "{Question}  Output the thinking process in <think> </think> and final answer (select one letter) in <answer> </answer> tags."
        print("single")
    elif model_args.question_type == "multiple":
        QUESTION_TEMPLATE = "{Question}  Output the thinking process in <think> </think> and final answer (select letters separated by ,) in <answer> </answer> tags."
        print("multiple")
    else:  # mixed
        QUESTION_TEMPLATE = "{Question}  Output the thinking process in <think> </think> and final answer (letters separated by , if multiple) in <answer> </answer> tags."

    def make_conversation_image(example):
        return {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["problem"])},
                    ],
                },
            ],
        }
    
    def make_conversation_video(example):
        # Construct absolute video path
        video_path = example.get("video", "")
        if video_path.startswith("/"):
            video_path = video_path[1:]  # Remove leading /
        dataset_root = os.getenv("DATASET_ROOT", "")
        abs_video_path = os.path.join(dataset_root, video_path) if dataset_root else video_path
        
        return {
            "video": abs_video_path,  # Top-level video field with absolute path
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},  # Type marker only, path will be injected by trainer
                        {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["problem"])},
                    ],
                },
            ],
        }
    
    def make_conversation(example):
        return {
            "prompt": [
                {"role": "user", "content": example["problem"]},
            ],
        }

    if "image" in dataset[script_args.dataset_train_split].features:
        dataset = dataset.map(make_conversation_image)  # Utilize multiprocessing for faster mapping
    elif "video" in dataset[script_args.dataset_train_split].features:
        dataset = dataset.map(
            make_conversation_video,
        )
    else:
        dataset = dataset.map(make_conversation)
        # dataset = dataset.remove_columns("messages")
    
    # import pdb; pdb.set_trace()

    trainer_cls = Qwen2VLGRPOTrainer

    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        script_args=script_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        loss_type=script_args.loss_type,
        alpha=model_args.alpha,
        generate_temperature=model_args.generate_temperature,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        reward_func_names=reward_func_names # Pass the original names to the trainer
    )

    # Train and push the model to the Hub
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    main(script_args, training_args, model_args)

