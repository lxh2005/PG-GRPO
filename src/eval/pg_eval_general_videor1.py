import os
import torch
import json
from tqdm import tqdm
import re
import random
import math
from datetime import datetime
from transformers import (
    Qwen2VLForConditionalGeneration, 
    Qwen2_5_VLForConditionalGeneration, 
    AutoTokenizer, 
    AutoProcessor
)
from qwen_vl_utils import process_vision_info
from typing import Optional
import logging
import logging
import argparse
import sys
import glob

os.environ['VIDEO_MAX_PIXELS'] = str(256 * 28 * 28)
os.environ['FPS_MAX_FRAMES'] = str(16)
os.environ['SAMPLE_MODE'] = "true"

# Set up logging configuration
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='evaluation.log',  # Specify log file name
    filemode='w'  # 'w' for write mode, overwrites log file on each run
)

class ModelEvaluator:
    def __init__(
        self,
        model_path: str,
        dataset_path: str,
        output_path: str,
        test_samples: Optional[int] = None,
        batch_size: int = 32,
        random_seed: int = 42,
        save_token_info: bool = False,
        acc_weight: float = 1.0,
        fmt_weight: float = 1.0,
        physics_weight: float = 0.0,
        balanced_k: float = 1.0,
        dataset_root: str = None
    ):
        # Basic configurations
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.test_samples = test_samples
        self.batch_size = batch_size
        self.dataset_root = dataset_root or os.path.dirname(dataset_path)
        
        # Set random seeds
        random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        
        # Load model and processor
        self._setup_model_and_processor()
        
        # Load dataset
        self._load_data()
        
        # Question template
        self.question_template = "{Question} Please think about this question as if you were a human pondering deeply. Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions. It's encouraged to include self-reflection or verification in the reasoning process. Provide your detailed reasoning between the <think> and </think> tags, and then give your final answer between the <answer> and </answer> tags."

        self.ANSWER_WEIGHT = 1.0
        self.THINK_WEIGHT = 0.0
        self.LOG_PROB_THRESHOLD = -10

        self.save_token_info = save_token_info
        
        # Physics reward configuration
        self.acc_weight = acc_weight
        self.fmt_weight = fmt_weight
        self.physics_weight = physics_weight
        self.balanced_k = balanced_k
        self.pinn_model = None
        self._load_pinn_model()

    def _setup_model_and_processor(self):
        """Set up model and processor"""
        print(f"Loading model from {self.model_path}")
        
        # Load appropriate model based on model type
        if "Qwen2-VL" in self.model_path:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
            )
        elif "Qwen2.5-VL" in self.model_path:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_path}")
            
        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.processor.tokenizer.padding_side = 'left'
        
        # Get token information for tags
        self.tag_tokens = {
            "<answer>": self.processor.tokenizer.encode("<answer>", add_special_tokens=False),
            "</answer>": self.processor.tokenizer.encode("</answer>", add_special_tokens=False),
            "<think>": self.processor.tokenizer.encode("<think>", add_special_tokens=False),
            "</think>": self.processor.tokenizer.encode("</think>", add_special_tokens=False)
        }

    def _load_data(self):
        """Load and prepare dataset"""
        print(f"Loading data from {self.dataset_path}")
        with open(self.dataset_path, "r") as f:
            all_data = json.load(f)
            
            if self.test_samples is not None:
                self.data = random.sample(all_data, min(self.test_samples, len(all_data)))
            else:
                self.data = all_data
            
            print(f"Loaded {len(self.data)} samples for evaluation")
            
            # Ensure ground truth has <answer> tags and fix video paths
            for item in self.data:
                if not item['solution'].startswith("<answer>"):
                    item['solution'] = f"<answer>{item['solution']}</answer>"
                
                # Fix video paths: if path starts with /, prepend dataset_root
                if 'video' in item and item['video'].startswith('/'):
                    # Remove leading / and prepend dataset_root
                    video_name = item['video'].lstrip('/')
                    item['video'] = os.path.join(self.dataset_root, video_name)
                    print(f"Fixed video path: {item['video']}")

    def _load_pinn_model(self):
        """Load pre-trained PINN model"""
        try:
            from open_r1.pinn0_6 import PINN
            pinn_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "open_r1", "PINN.pth")
            if os.path.exists(pinn_path):
                self.pinn_model = PINN(input_size=2, hidden_size=25)
                checkpoint = torch.load(pinn_path, map_location='cpu')
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.pinn_model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.pinn_model.load_state_dict(checkpoint)
                self.pinn_model.eval()
                print(f"Loaded PINN model from {pinn_path}")
            else:
                print(f"Warning: PINN model not found at {pinn_path}")
        except Exception as e:
            print(f"Warning: Failed to load PINN model: {e}")

    def extract_physics_score(self, text: str) -> float:
        """Extract physics consistency score from generated text"""
        if self.pinn_model is None or self.physics_weight == 0:
            return 0.0
        
        try:
            from open_r1.pinn0_6 import pde_residual
            
            nums = re.findall(r"\d*\.?\d+", text)
            nums = [float(x) for x in nums]
            
            xt_pairs = []
            for i in range(0, len(nums) - 1, 2):
                x, t = float(nums[i]), float(nums[i + 1])
                if 0.0 <= x <= 1.0 and 0.0 <= t <= 1.0:
                    xt_pairs.append((x, t))
            
            if not xt_pairs:
                xt_pairs = [(0.6, 0.6)]
            
            scores = []
            for x, t in xt_pairs[:4]:
                x_t = torch.tensor([[x]], dtype=torch.float32, requires_grad=True)
                t_t = torch.tensor([[t]], dtype=torch.float32, requires_grad=True)
                with torch.enable_grad():
                    residual = pde_residual(self.pinn_model, x_t, t_t, velocity=1.0)
                try:
                    residual_val = float(residual.item())
                except:
                    residual_val = 0.0
                score = 1.0 / (1.0 + self.balanced_k * max(residual_val, 0.0))
                scores.append(score)
            
            return sum(scores) / len(scores) if scores else 0.0
        except Exception as e:
            logging.debug(f"Error computing physics score: {e}")
            return 0.0

    def calculate_combined_reward(self, accuracy: float, format_score: float, physics_score: float) -> float:
        """Calculate combined reward using additive formula (matches training)"""
        total_reward = (self.acc_weight * accuracy + 
                       self.fmt_weight * format_score + 
                       self.physics_weight * physics_score)
        return total_reward

    def calculate_confidence(self, start_pos, end_pos, logps):
        """Calculate confidence score for a section of tokens."""
        if start_pos != -1 and end_pos != -1 and start_pos < end_pos:
            section_logps = logps[start_pos:end_pos]
            valid_logps = torch.where(
                section_logps > self.LOG_PROB_THRESHOLD,
                section_logps,
                torch.tensor(-float('inf'), device=section_logps.device)
            )
            probs = torch.exp(valid_logps)
            return float(torch.mean(probs).item()) if probs.numel() > 0 else 0.0
        return 0.0

    def find_tag_positions(self, start_tokens, end_tokens, sequence):
        """Find positions of start and end tags"""
        start_pos = -1
        end_pos = -1
        
        token_ids = sequence
        seq_len = token_ids.shape[0]
        end_tag_len = len(end_tokens)
        start_tag_len = len(start_tokens)
        
        for i in range(seq_len - start_tag_len + 1):
            if token_ids[i:i+start_tag_len].tolist() == start_tokens:
                start_pos = i + start_tag_len
                for j in range(start_pos, seq_len - end_tag_len + 1):
                    if token_ids[j:j+end_tag_len].tolist() == end_tokens:
                        end_pos = j
                        break
                if end_pos != -1:
                    break
        
        return start_pos, end_pos

    def extract_answer(self, output_str):
        """Extract answer from output"""
        try:
            content_match = re.search(r"<answer>(.*?)</answer>", output_str, re.DOTALL)
            if content_match:
                return content_match.group(1).strip()
            
            answer_match = re.search(r'(?:answer|Answer|ANSWER)[:\s]+([A-Z](?:\s*,\s*[A-Z])*)', output_str)
            if answer_match:
                return answer_match.group(1).strip()
            
            return ""
        except Exception as e:
            logging.debug(f"Error extracting answer: {str(e)}")
            return ""

    def extract_think_content(self, output_str):
        """Extract thinking content from output"""
        try:
            think_match = re.search(r'<think>(.*?)</think>', output_str, re.DOTALL)
            if think_match:
                return think_match.group(1).strip()
            
            answer_pos = output_str.lower().find('answer:')
            if answer_pos != -1:
                think_content = output_str[:answer_pos].strip()
                return think_content
            
            return ""
        except Exception as e:
            logging.debug(f"Error extracting thinking: {str(e)}")
            return ""

    def calculate_accuracy_score(self, content, solution):
        """Calculate accuracy score"""
        reward = 0.0
        verification_method = "none"
        
        try:
            sol_match = re.search(r"<answer>(.*?)</answer>", solution, re.DOTALL)
            ground_truth = sol_match.group(1).strip() if sol_match else solution.strip()

            content_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
            student_answer = content_match.group(1).strip() if content_match else content.strip()

            ground_truth_set = set(option.strip() for option in ground_truth.replace(' ', '').split(','))
            student_answer_set = set(option.strip() for option in student_answer.replace(' ', '').split(','))

            if student_answer_set.issubset(ground_truth_set):
                reward = len(student_answer_set) / len(ground_truth_set)
                verification_method = "string_matching"
            else:
                reward = 0.0
        except Exception:
            reward = 0.0
        
        return reward

    def check_format(self, content):
        """Check if output format is correct"""
        pattern = r"^(?!.*<think>.*<think>)(?!.*<answer>.*<answer>)<think>.*?</think>\s*<answer>.*?</answer>$"
        match = re.match(pattern, content.strip(), re.DOTALL)
        return 1.0 if match else 0.0

    def process_batch_results(self, batch_data, batch_output_text, token_logprobs, completion_ids, tag_tokens):
        """Process results for each batch"""
        batch_results = []
        
        logging.debug("Starting to process batch results")
        logging.debug(f"Batch data size: {len(batch_data)}")
        logging.debug(f"Batch output text size: {len(batch_output_text)}")
        logging.debug(f"Token logprobs size: {len(token_logprobs)}")
        logging.debug(f"Completion IDs size: {len(completion_ids)}")
        
        # Decode completions
        completions = self.processor.batch_decode(completion_ids, skip_special_tokens=True)
        completions = [[{"role": "assistant", "content": completion}] for completion in completions]
        
        # Prepare input data
        prompts = [x["problem"] for x in batch_data]
        solutions = [x.get('solution', '') for x in batch_data]
        
        # Calculate think_confidence, answer_confidence and overall_confidence
        think_confidence = []
        answer_confidence = []
        overall_confidence = []
        weighted_score = []
        
        for idx, (token_logprobs_row, completion_id_row) in enumerate(zip(token_logprobs, completion_ids)):
            # Get <think> and <answer> tokens
            think_start_tokens = tag_tokens["<think>"][:2]
            think_end_tokens = tag_tokens["</think>"][:2]
            answer_start_tokens = tag_tokens["<answer>"][:2]
            answer_end_tokens = tag_tokens["</answer>"]
            
            # Use find_tag_positions to locate <think> and <answer> positions
            think_start, think_end = self.find_tag_positions(think_start_tokens, think_end_tokens, completion_id_row)
            answer_start, answer_end = self.find_tag_positions(answer_start_tokens, answer_end_tokens, completion_id_row)
            
            # Calculate confidence scores
            think_conf = self.calculate_confidence(think_start, think_end, token_logprobs_row)
            answer_conf = self.calculate_confidence(answer_start, answer_end, token_logprobs_row)
            
            think_confidence.append(think_conf)
            answer_confidence.append(answer_conf)
        
        # Process each sample
        for idx, (input_example, output_text, completion_id) in enumerate(zip(batch_data, batch_output_text, completion_ids)):
            try:
                logging.debug(f"Processing sample: {input_example}")
                
                # Clean output text
                output_text = re.sub(r'system.*?assistant\n', '', output_text, flags=re.DOTALL)
                output_text = output_text.strip()
                
                # Extract answer and thinking content
                model_answer = self.extract_answer(output_text)
                think_content = self.extract_think_content(output_text)
                ground_truth = input_example.get('solution', '')
                
                # Calculate individual reward components
                accuracy_score = self.calculate_accuracy_score(model_answer, ground_truth)
                format_score = self.check_format(output_text)
                physics_score = self.extract_physics_score(output_text)
                
                # Calculate combined reward
                combined_reward = self.calculate_combined_reward(accuracy_score, format_score, physics_score)

                # Store results
                result = {
                    'question': input_example,
                    'ground_truth': ground_truth,
                    'model_output': output_text,
                    'extracted_answer': model_answer,
                    'think_content': think_content,
                    'accuracy_score': float(accuracy_score),
                    'format_score': float(format_score),
                    'physics_score': float(physics_score),
                    'combined_reward': float(combined_reward),
                    'think_confidence': float(think_confidence[idx]),
                    'answer_confidence': float(answer_confidence[idx]),
                    'total_tokens_generated': len(completion_id),
                }
                batch_results.append(result)
                
                # Log results
                logging.debug(f"Processed result: {result}")
                
            except Exception as e:
                logging.debug(f"Error processing sample: {str(e)}")
                continue

        if not batch_results:
            logging.warning("No results were processed. Check input data and processing logic.")
        
        logging.debug("Finished processing batch results")
        
        # Create model directory
        model_name = os.path.basename(self.model_path)
        output_dir = os.path.join("results", model_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results to JSON file
        output_file_path = os.path.join(output_dir, "batch_results.json")
        with open(output_file_path, 'w') as f:
            json.dump(batch_results, f, indent=2, ensure_ascii=False)
        
        logging.info(f"Batch results saved to {output_file_path}")
        
        return batch_results

    def evaluate(self):
        """Execute evaluation"""
        logging.info("Starting evaluation...")
        all_outputs = []
        original_batch_size = self.batch_size
        current_batch_size = original_batch_size
        
        # Get total sample count
        total_samples = len(self.data)
        
        # Create temporary file path
        temp_output_path = self.output_path.replace('.json', '_temp.json')
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        # If temporary file exists, try to restore previous progress
        if os.path.exists(temp_output_path):
            try:
                with open(temp_output_path, 'r') as f:
                    saved_data = json.load(f)
                    all_outputs = saved_data.get('results', [])
                    completed_samples = len(all_outputs)
                    print(f"Resuming from {completed_samples} completed samples")
            except:
                print("Could not load previous progress, starting fresh")
                completed_samples = 0
        else:
            completed_samples = 0

        # Prepare messages with system prompt
        # SYSTEM_PROMPT = (
        #     "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
        #     "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
        #     "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
        #     "<think> reasoning process here </think><answer> answer here </answer>"
        # )

        TYPE_TEMPLATE = {
            "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
            "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
            "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
            "free-form": " Please provide your text answer within the <answer> </answer> tags.",
            "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
        }

        messages = []
        for item in self.data:
            # is_multiple = "," in item["solution"]
            # question_type = "multiple choice question" if is_multiple else "single choice question"
            
            if item["problem_type"] == 'multiple choice':
                question = item['problem'] + "Options:\n"
                for op in item["options"]:
                    question += op + "\n"
            
            else:
                question = item["problem"] + "\n"
            
            message = [
                # {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text":self.question_template.format(Question=question)+ TYPE_TEMPLATE[item['problem_type']]}
                    ]
                }
            ]
            messages.append(message)

        # Process batches
        i = 0
        while i < total_samples:
            try:
                batch_end = min(i + current_batch_size, total_samples)
                batch_messages = messages[i:batch_end]
                batch_data = self.data[i:batch_end]
                
                # Prepare inputs
                text = [self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) 
                       for msg in batch_messages]
                
                # Process video inputs
                formatted_messages = []
                video_paths = []
                for item in batch_data:
                    formatted_message = [{
                        "role": "user",
                        "content": [
                            {"type": "video"},
                            {"type": "text", "text": self.question_template.format(Question=item['problem'])},
                        ],
                    }]
                    formatted_messages.append(formatted_message)
                    video_paths.append(item['video'])

                batch_video_inputs = []
                for msg, video_path in zip(formatted_messages, video_paths):
                    if os.path.exists(video_path):
                        msg[0]['content'][0]['text'] = video_path
                        batch_video_inputs.append(process_vision_info(msg)[0])
                    else:
                        logging.warning(f"Skipping sample due to missing video file: {video_path}")
                        continue # Skip this sample if video file is missing

                # Generate outputs
                inputs = self.processor(
                    text=text,
                    videos=batch_video_inputs,
                    padding=True,
                    return_tensors="pt",
                )

                # Move inputs to the same device as the model
                device = next(self.model.parameters()).device  # Get device model is on
                inputs = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v  # Move only Tensor type data
                    for k, v in inputs.items()
                }

                # Modify generation configuration to match grpo_trainer.py
                generated_ids = self.model.generate(
                    **inputs,
                    use_cache=True,
                    max_new_tokens=768,  # Customer requirement: generate longer sequences
                    do_sample=True,  # Enable sampling
                    temperature=0.1,  # Set temperature
                    top_p=0.001,
                    pad_token_id=self.processor.tokenizer.pad_token_id,  # Use correct pad_token_id
                    output_scores=False,  # Disabled for faster generation
                    return_dict_in_generate=True
                )

                # Decode generated text
                batch_output_text = self.processor.batch_decode(generated_ids.sequences, skip_special_tokens=True)
                
                # Get log probabilities for each token
                token_logprobs = self.get_per_token_logps(self.model, generated_ids.sequences)
                
                # Remove log probabilities for prompt part
                prompt_length = inputs["input_ids"].size(1)
                token_logprobs = token_logprobs[:, prompt_length - 1 :]
                
                # Get completion_ids
                completion_ids = generated_ids.sequences[:, prompt_length:]
                
                # Process batch results
                batch_results = self.process_batch_results(
                    batch_data, 
                    batch_output_text, 
                    token_logprobs,
                    completion_ids,
                    self.tag_tokens
                )
                all_outputs.extend(batch_results)

                # If successful processing and current batch_size is less than original batch_size, try to restore
                if current_batch_size < original_batch_size:
                    logging.info(f"Attempting to restore original batch size from {current_batch_size} to {original_batch_size}")
                    current_batch_size = original_batch_size

                i = batch_end  # Update index

            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                if "out of memory" in str(e) or "CUDA" in str(e):
                    # Clear GPU cache
                    torch.cuda.empty_cache()
                    
                    # If batch_size is already 1, cannot reduce further
                    if current_batch_size == 1:
                        logging.error("Cannot reduce batch size further. Already at minimum (1).")
                        raise e
                    
                    # Reduce batch_size
                    current_batch_size = max(1, current_batch_size // 2)
                    logging.warning(f"GPU OOM error. Reducing batch size to {current_batch_size} and retrying...")
                    
                    # Do not update index i, use new batch_size to retry current batch
                    continue
                else:
                    raise e

            # Real-time calculation and saving current metrics
            if len(all_outputs) > 0:  # Ensure all_outputs is not empty
                current_metrics = {
                    'strict_accuracy': sum(1 for r in all_outputs if r['accuracy_score'] == 1.0) / len(all_outputs) * 100,
                    'partial_accuracy': sum(r['accuracy_score'] for r in all_outputs) / len(all_outputs) * 100,
                    'avg_format_score': sum(r['format_score'] for r in all_outputs) / len(all_outputs),
                    'avg_physics_score': sum(r.get('physics_score', 0.0) for r in all_outputs) / len(all_outputs),
                    'avg_combined_reward': sum(r.get('combined_reward', 0.0) for r in all_outputs) / len(all_outputs),
                    'avg_think_confidence': sum(r['think_confidence'] for r in all_outputs) / len(all_outputs),
                    'avg_answer_confidence': sum(r['answer_confidence'] for r in all_outputs) / len(all_outputs),
                    'completed_samples': len(all_outputs),
                    'total_samples': total_samples,
                    'last_update': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            else:
                current_metrics = {
                    'strict_accuracy': 0.0,
                    'partial_accuracy': 0.0,
                    'avg_format_score': 0.0,
                    'avg_physics_score': 0.0,
                    'avg_combined_reward': 0.0,
                    'avg_think_confidence': 0.0,
                    'avg_answer_confidence': 0.0,
                    'completed_samples': 0,
                    'total_samples': total_samples,
                    'last_update': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }

            # Save temporary file
            self.save_results(temp_output_path, batch_results, current_metrics)

            # Print current progress
            if (i + current_batch_size) % (current_batch_size * 10) == 0:  # Print every 10 batches
                print(f"\nCurrent metrics at {len(all_outputs)}/{total_samples} samples:")
                print(f"Strict Accuracy: {current_metrics['strict_accuracy']:.2f}%")
                print(f"Partial Accuracy: {current_metrics['partial_accuracy']:.2f}%")

        # After evaluation, rename temporary file to final file
        if os.path.exists(temp_output_path):
            os.replace(temp_output_path, self.output_path)
            print(f"\nResults saved to {self.output_path}")
        
        return current_metrics, all_outputs

    def get_per_token_logps(self, model, input_ids):
        """
        Calculate log probabilities for each token
        Refer to grpo_trainer.py implementation
        Args:
            model: Model to use
            input_ids: Input token ids
        Returns:
            per_token_logps: Log probabilities for each token, shape (B, L-1)
        """
        # Get logits
        with torch.no_grad():
            logits = model(input_ids).logits  # (B, L, V)
        
        # Remove last logit, because it corresponds to prediction of next token
        logits = logits[:, :-1, :]  # (B, L-1, V)
        
        # Remove first input_id, because we don't have logits for it
        input_ids = input_ids[:, 1:]  # (B, L-1)
        
        # Calculate log probabilities for each token
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            # Calculate log probability distribution
            log_probs = logits_row.log_softmax(dim=-1)  # (L-1, V)
            
            # Extract log probabilities for corresponding token
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)  # (L-1,)
            per_token_logps.append(token_log_prob)
        
        # Stack results into tensor
        return torch.stack(per_token_logps)  # (B, L-1)

    def save_results(self, temp_output_path, batch_results, current_metrics):
        # Open file for append mode
        with open(temp_output_path, 'a', encoding='utf-8') as f:
            # Save current batch results
            for result in batch_results:
                # If not saving token information, remove related data
                if not self.save_token_info:
                    result.pop('total_tokens_generated', None)
                    # If there are other token related information, can also remove here

                # Write results to file, each result on a new line
                f.write(json.dumps(result, ensure_ascii=False) + '\n')

        # Save current metrics to separate file
        metrics_path = temp_output_path.replace('.json', '_metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(current_metrics, f, indent=2, ensure_ascii=False)

def get_latest_checkpoint(model_base_path):
    """
    Get the latest checkpoint from the model directory
    Args:
        model_base_path: Base path of the model directory
    Returns:
        str: Full path to the latest checkpoint
    """
    try:
        # Find all checkpoint directories
        checkpoint_pattern = os.path.join(model_base_path, "checkpoint-*")
        checkpoints = glob.glob(checkpoint_pattern)

        if not checkpoints:
            return model_base_path

        # Extract and sort checkpoint numbers
        checkpoint_numbers = []
        for checkpoint in checkpoints:
            match = re.search(r'checkpoint-(\d+)$', checkpoint)
            if match:
                checkpoint_numbers.append((int(match.group(1)), checkpoint))

        # Sort by checkpoint number and return the latest one
        latest_checkpoint = sorted(checkpoint_numbers, key=lambda x: x[0])[-1][1]
        return latest_checkpoint

    except Exception as e:
        logging.error(f"Error finding latest checkpoint: {str(e)}")
        raise

def evaluate(model_name, dataset_name, batch_size, acc_weight=1.0, fmt_weight=1.0, physics_weight=0.0, balanced_k=1.0, pinn_path=None, pinn_device="cpu"):
    """
    Evaluate model performance with optional physics reward
    Args:
        model_name: Name/path of the model to evaluate
        dataset_name: Name of the dataset
        batch_size: Batch size for evaluation
        acc_weight: Weight for accuracy reward
        fmt_weight: Weight for format reward
        physics_weight: Weight for physics reward (0.0 = disabled, 1.0 = full physics)
        balanced_k: Balance factor for physics scoring
    Returns:
        tuple: (metrics, results) evaluation metrics and detailed results
    """
    
    # Configure parameters
    os.environ['DEBUG_MODE'] = "true"
    
    # Get paths from environment variables, fallback to defaults for local testing
    private_data_root = os.environ.get('PRIVATE_DATA_ROOT', "/desay120T/ct/dev/uids1103/data/TW-GRPO-main/outputs")
    dataset_root = os.environ.get('DATASET_ROOT', "/desay120T/ct/dev/uids1103/data/TW-GRPO-main/data")
    validation_dataset_root = os.environ.get('VALIDATION_DATASET_ROOT', "/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/PG-GRPO-validation")
    dataset_name = dataset_name
    
    # Construct model path
    model_path = os.path.join(private_data_root, model_name)
    base_path = model_path.split('/checkpoint-')[0]
    
    # If specified checkpoint doesn't exist, try to find the latest one
    if not os.path.exists(model_path):
        logging.warning(f"Specified model path not found: {model_path}")
        # Get base path (without checkpoint part)
        base_path = model_path.split('/checkpoint-')[0]
        if os.path.exists(base_path):
            model_path = get_latest_checkpoint(base_path)
            logging.info(f"Using latest checkpoint instead: {model_path}")
        else:
            raise FileNotFoundError(f"Model base path not found: {base_path}")
    
    # JSON annotations are in the main dataset_root, but videos are in validation_dataset_root
    dataset_path = os.path.join(dataset_root, "evaluation", f"{dataset_name}.json")
    output_path = os.path.join(".", "logs", dataset_name, "test", base_path, f"{os.path.basename(model_path)}_{dataset_name}_eval04251.json")
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Initialize evaluator with physics reward parameters and dataset_root
    # Pass validation_dataset_root so videos can be found correctly
    evaluator = ModelEvaluator(
        model_path=model_path,
        dataset_path=dataset_path,
        output_path=output_path,
        batch_size=batch_size,
        save_token_info=False,
        test_samples=None,
        acc_weight=acc_weight,
        fmt_weight=fmt_weight,
        physics_weight=physics_weight,
        balanced_k=balanced_k,
        dataset_root=validation_dataset_root
    )

    return evaluator.evaluate()

def main():
    """
    Main function to handle command line arguments and run evaluation
    """
    import sys
    # Ensure src directory is in PYTHONPATH for imports
    src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                      help="Name/path of the model to evaluate")
    parser.add_argument("--dataset_name", type=str, required=True,
                      help="Name/path of the dataset to evaluate")
    parser.add_argument("--batch_size", type=int, default=16,
                      help="Batch size for evaluation (default: 16)")
    parser.add_argument("--acc_weight", type=float, default=1.0,
                      help="Weight for accuracy reward (default: 1.0)")
    parser.add_argument("--fmt_weight", type=float, default=1.0,
                      help="Weight for format reward (default: 1.0)")
    parser.add_argument("--physics_weight", type=float, default=0.0,
                      help="Weight for physics reward (default: 0.0, disabled)")
    parser.add_argument("--balanced_k", type=float, default=1.0,
                      help="Balance factor for physics scoring (default: 1.0)")
    parser.add_argument("--pinn_path", type=str, default=None,
                      help="Path to PINN model (optional)")
    parser.add_argument("--pinn_device", type=str, default="cpu",
                      help="Device for PINN (cpu or cuda, default: cpu)")
    args = parser.parse_args()
    
    metrics, results = evaluate(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        acc_weight=args.acc_weight,
        fmt_weight=args.fmt_weight,
        physics_weight=args.physics_weight,
        balanced_k=args.balanced_k,
        pinn_path=args.pinn_path,
        pinn_device=args.pinn_device
    )
    print(f"Evaluation completed. Metrics: {metrics}")

if __name__ == "__main__":
    main()