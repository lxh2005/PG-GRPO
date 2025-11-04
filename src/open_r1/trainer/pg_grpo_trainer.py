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
import sys
import re
from collections import defaultdict
from typing import Any, Callable, Optional, Union, Dict
from datetime import datetime
import math

import torch
import torch.utils.data

# --- Soft-disable HuggingFace datasets at import time to avoid pyarrow ABI errors ---
# If the environment cannot import `datasets` (pyarrow/libstdc++ issues), provide a minimal stub
# so that `transformers.trainer` can be imported without pulling heavy optional deps.
try:
    import datasets as _hf_datasets  # noqa: F401
except Exception:  # pragma: no cover
    import sys, types
    _stub = types.ModuleType("datasets")
    class _StubDataset:  # minimal placeholders for type checks
        pass
    class _StubIterableDataset:
        pass
    _stub.Dataset = _StubDataset
    _stub.IterableDataset = _StubIterableDataset
    _stub.__version__ = "0.0.0"
    sys.modules["datasets"] = _stub

from transformers import (
	AriaForConditionalGeneration,
	AutoModelForCausalLM,
	AutoModelForSequenceClassification,
	AutoProcessor,
	AutoTokenizer,
	GenerationConfig,
	PreTrainedModel,
	PreTrainedTokenizerBase,
	Qwen2VLForConditionalGeneration,
	Qwen2_5_VLForConditionalGeneration,
	Trainer,
	TrainerCallback,
	is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from contextlib import contextmanager
from open_r1.trainer.grpo_config import GRPOConfig

# Ensure local qwen-vl-utils is importable
try:
	from qwen_vl_utils import process_vision_info
except Exception:  # pragma: no cover
	repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
	qvu_src = os.path.join(repo_root, "qwen-vl-utils", "src")
	if os.path.isdir(qvu_src) and qvu_src not in sys.path:
		sys.path.insert(0, qvu_src)
	from qwen_vl_utils import process_vision_info

# ===== Minimal replacements to avoid TRL hard dependency =====
def is_conversational(example):
	try:
		msgs = example.get("messages") or example.get("prompt")
		return isinstance(msgs, list) and len(msgs) > 0 and isinstance(msgs[0], dict) and "role" in msgs[0]
	except Exception:
		return False

def apply_chat_template(messages_dict, tokenizer):
	msgs = messages_dict.get("messages") or messages_dict.get("prompt") or []
	try:
		# Prefer tokenizer's own template if available
		if hasattr(tokenizer, "apply_chat_template"):
			text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
		else:
			# Fallback: naive concatenation of text contents
			parts = []
			for m in msgs:
				content = m.get("content")
				if isinstance(content, list):
					for c in content:
						if c.get("type") == "text":
							parts.append(c.get("text", ""))
				else:
					parts.append(str(content))
			text = "\n".join(parts)
		return {"text": text}
	except Exception:
		return {"text": ""}

def maybe_apply_chat_template(example, processing_class):
	if is_conversational(example):
		try:
			text = processing_class.apply_chat_template(example.get("messages") or example.get("prompt"), tokenize=False, add_generation_prompt=True)
			return {"prompt": text}
		except Exception:
			pass
	# Fallbacks
	p = example.get("prompt")
	return {"prompt": p if isinstance(p, str) else ""}

def create_reference_model(model):
	import copy
	ref_model = copy.deepcopy(model)
	ref_model.eval()
	for p in ref_model.parameters():
		p.requires_grad = False
	return ref_model

def prepare_deepspeed(model, accelerator):
	# Minimal wrapper compatible with our usage (eval-only reference model)
	return accelerator.prepare_model(model, evaluation_mode=True)

@contextmanager
def unwrap_model_for_generation(model, accelerator):
	try:
		unwrapped = accelerator.unwrap_model(model)
	except Exception:
		unwrapped = model
	yield unwrapped
from open_r1.pinn0_6 import PINN, pde_residual

if is_peft_available():
	from peft import PeftConfig, get_peft_model

if is_wandb_available():
	import wandb

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

class SimpleDataset(torch.utils.data.Dataset):
	def __init__(self, items):
		self.items = items
	def __len__(self):
		return len(self.items)
	def __getitem__(self, idx):
		return self.items[idx]


class PGGRPOTrainer(Trainer):
	def __init__(
		self,
		model: Union[str, PreTrainedModel],
		reward_funcs: Union[RewardFunc, list[RewardFunc]],
		args: GRPOConfig = None,
		train_dataset: Optional[Union[list, torch.utils.data.Dataset]] = None,
		eval_dataset: Optional[Union[list, torch.utils.data.Dataset, dict]] = None,
		processing_class: Optional[PreTrainedTokenizerBase] = None,
		reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
		callbacks: Optional[list[TrainerCallback]] = None,
		optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
		peft_config: Optional["PeftConfig"] = None,
		freeze_vision_modules: Optional[bool] = False,
		loss_type: str = "grpo",
		alpha: Optional[float] = 1.4,
		generate_temperature: Optional[float] = 1.0,
		max_pixels: Optional[int] = 12845056,
		min_pixels: Optional[int] = 3136,
		attn_implementation: str = "flash_attention_2",
		torch_dtype: str = "bfloat16",
		pinn_model_path: str = None,
		balanced_reward_init_weight: float = 0.1,
		balanced_reward_final_weight: float = 0.5,
		balanced_reward_start_step: int = 0,
		reward_weights: Optional[list[float]] = None,
		format_weight_warmup_steps: int = 200,
		format_weight_warmup_factor: float = 2.0,
	):
		# Args
		if args is None:
			model_name = model if isinstance(model, str) else model.config._name_or_path
			model_name = model_name.split("/")[-1]
			args = GRPOConfig(f"{model_name}-GRPO")

		# Balanced Reward args
		self.pinn_model_path = pinn_model_path
		self.balanced_reward_init_weight = balanced_reward_init_weight
		self.balanced_reward_final_weight = balanced_reward_final_weight
		self.balanced_reward_start_step = balanced_reward_start_step
		self.pinn_model = None
		if self.pinn_model_path:
			self.pinn_model = PINN(input_size=2, hidden_size=25)
			checkpoint = torch.load(self.pinn_model_path, map_location="cpu")
			self.pinn_model.load_state_dict(checkpoint["model_state_dict"])
			self.pinn_model.eval()

		# Models
		model_init_kwargs = args.model_init_kwargs or {}
		# Resolve attention implementation safely (fallback if flash-attn is unavailable)
		def _safe_attn_impl(requested: str) -> str:
			if requested in ("flash_attention_2", "flash-attention-2", "flash-attn-2", "flash_attn_2"):
				try:
					import importlib
					importlib.import_module("flash_attn")
					return "flash_attention_2"
				except Exception:
					print("[warn] flash_attn not available; falling back to 'sdpa' attention.")
					return "sdpa"
			return requested or "auto"
		model_init_kwargs["attn_implementation"] = _safe_attn_impl(attn_implementation)
		if model_init_kwargs.get("torch_dtype") is None:
			model_init_kwargs["torch_dtype"] = torch_dtype
		if isinstance(model, str):
			if not os.path.isdir(model):
				raise FileNotFoundError(f"The model path specified ('{model}') is not a valid directory. Please check the path.")
			model_id = model
			torch_dtype_cfg = model_init_kwargs.get("torch_dtype")
			if isinstance(torch_dtype_cfg, str) and torch_dtype_cfg not in ("auto", None):
				model_init_kwargs["torch_dtype"] = getattr(torch, torch_dtype_cfg)
			# Disable caching if gradient checkpointing is enabled (not supported)
			model_init_kwargs["use_cache"] = False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
			model_init_kwargs["local_files_only"] = True # Force local loading
			if "Qwen2-VL" in model_id:
				model = Qwen2VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
			elif "Qwen2.5-VL" in model_id:
				model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
			else:
				model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
		else:
			model_id = model.config._name_or_path
			if args.model_init_kwargs is not None:
				raise ValueError("`model_init_kwargs` only allowed when `model` is a string")

		self.vision_modules_keywords = ["visual"]
		if peft_config is not None:
			def find_all_linear_names(model, multimodal_keywords):
				cls = torch.nn.Linear
				lora_module_names = set()
				for name, module in model.named_modules():
					if any(mm_keyword in name for mm_keyword in multimodal_keywords):
						continue
					if isinstance(module, cls):
						lora_module_names.add(name)
				return list(lora_module_names)
			target_modules = find_all_linear_names(model, self.vision_modules_keywords)
			peft_config.target_modules = target_modules
			model = get_peft_model(model, peft_config)

		if freeze_vision_modules:
			for n, p in model.named_parameters():
				if any(keyword in n for keyword in self.vision_modules_keywords):
					p.requires_grad = False

		self.beta = args.beta
		# Reference model
		if is_deepspeed_zero3_enabled():
			if self.beta > 0:
				if "Qwen2-VL" in model_id:
					self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
				elif "Qwen2.5-VL" in model_id:
					self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
				else:
					self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
			else:
				self.ref_model = None
		elif peft_config is None:
			self.ref_model = create_reference_model(model)
		else:
			self.ref_model = None

		# Processing class
		if processing_class is None:
			if "Qwen2-VL" in model_id or "Qwen2.5-VL" in model_id:
				processing_class = AutoProcessor.from_pretrained(model_id)
				pad_token_id = processing_class.tokenizer.pad_token_id
				processing_class.pad_token_id = pad_token_id
				processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
				if "Qwen" in model_id or "Qwen2.5-VL" in model_id:
					processing_class.image_processor.max_pixels = max_pixels
					processing_class.image_processor.min_pixels = min_pixels
			else:
				processing_class = AutoTokenizer.from_pretrained(model_id, padding_side="left")
				pad_token_id = processing_class.pad_token_id

		# Reward functions and tokenizers
		if not isinstance(reward_funcs, list):
			reward_funcs = [reward_funcs]
		for i, reward_func in enumerate(reward_funcs):
			if isinstance(reward_func, str):
				reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(reward_func, num_labels=1, **model_init_kwargs)
		self.reward_funcs = reward_funcs
		self.num_reward_funcs = len(self.reward_funcs)
		# base reward weights length must match number of base reward funcs
		if reward_weights is None or not isinstance(reward_weights, list) or len(reward_weights) != self.num_reward_funcs:
			self.reward_weights = [1.0 for _ in range(self.num_reward_funcs)]
		else:
			self.reward_weights = [float(w) for w in reward_weights]

		if reward_processing_classes is None:
			reward_processing_classes = [None] * len(reward_funcs)
		elif not isinstance(reward_processing_classes, list):
			reward_processing_classes = [reward_processing_classes]
		else:
			if len(reward_processing_classes) != len(reward_funcs):
				raise ValueError("The number of reward processing classes must match the number of reward functions.")
		for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
			if isinstance(reward_func, PreTrainedModel):
				if reward_processing_class is None:
					reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
				if reward_processing_class.pad_token_id is None:
					reward_processing_class.pad_token = reward_processing_class.eos_token
				reward_func.config.pad_token_id = reward_processing_class.pad_token_id
				reward_processing_classes[i] = reward_processing_class
		self.reward_processing_classes = reward_processing_classes

		def data_collator(features):
			return features

		# Training arguments
		self.max_prompt_length = args.max_prompt_length
		self.max_completion_length = args.max_completion_length
		self.num_generations = args.num_generations
		self.loss_type = loss_type
		self.generation_config = GenerationConfig(
			max_new_tokens=self.max_completion_length,
			do_sample=True,
			temperature=generate_temperature,
			num_return_sequences=max(1, min(2, self.num_generations)),
			pad_token_id=pad_token_id,
		)
		self.alpha = alpha
		self.format_weight_warmup_steps = format_weight_warmup_steps
		self.format_weight_warmup_factor = format_weight_warmup_factor
		self.epsilon_high = 0.28
		self.epsilon_low = 0.20

		model.warnings_issued["estimate_tokens"] = True
		self._metrics = defaultdict(list)

		# Wrap Python lists into a minimal torch Dataset to avoid datasets/pyarrow dependency
		td = train_dataset
		ed = eval_dataset
		if isinstance(td, list):
			td = SimpleDataset(td)
		if isinstance(ed, list):
			ed = SimpleDataset(ed)
		elif isinstance(ed, dict):
			# If a dict of splits was provided, wrap each list
			for k, v in list(ed.items()):
				if isinstance(v, list):
					ed[k] = SimpleDataset(v)

		# Respect env to hard-disable external reporters (e.g., wandb) to avoid callback import issues
		try:
			if os.getenv("WANDB_DISABLED", "").lower() in ("1", "true", "yes") or os.getenv("DISABLE_WANDB", "").lower() in ("1", "true", "yes"):
				args.report_to = "none"
		except Exception:
			pass
		super().__init__(
			model=model,
			args=args,
			data_collator=data_collator,
			train_dataset=td,
			eval_dataset=ed,
			processing_class=processing_class,
			callbacks=callbacks,
			optimizers=optimizers,
		)

		if self.pinn_model:
			self.pinn_model.to(self.accelerator.device)

		# Ensure scaling
		self.model_accepts_loss_kwargs = False

		if self.ref_model is not None:
			if self.is_deepspeed_enabled:
				self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
			else:
				self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

		for i, reward_func in enumerate(self.reward_funcs):
			if isinstance(reward_func, PreTrainedModel):
				self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

	def _set_signature_columns_if_needed(self):
		if self._signature_columns is None:
			self._signature_columns = ["prompt"]

	def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
		return inputs

	def get_completion(self, example: Dict[str, Any]) -> str:
		if "messages" in example and isinstance(example["messages"], list):
			for message in example["messages"]:
				if message.get("role") == "assistant":
					content = message.get("content")
					if content:
						return content
		for key in ["completion", "response", "chosen", "solution"]:
			if key in example and example[key]:
				return example[key]
		raise ValueError(f"Could not find completion/response text in example: {example}")

	def _get_balanced_reward(self, completions: list[str]) -> torch.Tensor:
		if not self.pinn_model:
			return torch.tensor([], dtype=torch.float32, device=self.accelerator.device)
		balanced_rewards = []
		self.pinn_model.eval()
		with torch.no_grad():
			for completion in completions:
				try:
					numbers = re.findall(r"[-+]?\d*\.\d+|\d+", completion)
					if len(numbers) >= 2:
						x_val = float(numbers[0]); t_val = float(numbers[1])
						x = torch.tensor([[x_val]], dtype=torch.float32, device=self.accelerator.device, requires_grad=True)
						t = torch.tensor([[t_val]], dtype=torch.float32, device=self.accelerator.device, requires_grad=True)
						with torch.enable_grad():
							pde_loss = pde_residual(self.pinn_model, x, t, velocity=1)
						reward = 1.0 / (1.0 + pde_loss.item())
						balanced_rewards.append(reward)
					else:
						balanced_rewards.append(0.0)
				except Exception:
					balanced_rewards.append(0.0)
		return torch.tensor(balanced_rewards, dtype=torch.float32, device=self.accelerator.device)

	def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
		if return_outputs:
			raise ValueError("The GRPOTrainer does not support returning outputs")
		device = self.accelerator.device
		# Debug tracing to locate potential stalls
		try:
			if os.getenv("DEBUG_MODE") == "true":
				print(f"[trainer] rank={self.accelerator.process_index} enter compute_loss; batch_size={len(inputs)}", file=sys.stderr, flush=True)
		except Exception:
			pass

		# 1) Prepare prompts and process (text+video)
		prompts = [x["prompt"] for x in inputs]
		# Align with source trainer: keep chat objects; processor will handle template
		prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]

		if "image" in inputs[0]:
			images = [x["image"] for x in inputs]
		elif "video" in inputs[0]:
			# Preprocess each video; processor expects a flat list of videos for the batch
			video_inputs = []
			for inp_idx, inp in enumerate(inputs):
				new_inp = inp.copy()
				# Provide both keys for backend compatibility: torchvision expects 'text'; decord expects 'video'
				video_path = inputs[inp_idx]["video"]
				new_inp['prompt'][0]['content'][0]['text'] = video_path
				new_inp['prompt'][0]['content'][0]['video'] = video_path
				vi = process_vision_info(new_inp["prompt"])[0]
				video_inputs.append(vi)

		if "image" in inputs[0] or "video" in inputs[0]:
			# Ensure video_inputs aligns with batch size B
			if "video" in inputs[0]:
				B_expect = len(inputs)
				if not isinstance(video_inputs, list):
					video_inputs = [video_inputs]
				if len(video_inputs) != B_expect:
					if len(video_inputs) == 1:
						video_inputs = video_inputs * B_expect
					else:
						raise ValueError(f"Mismatch between batch size {B_expect} and len(video_inputs)={len(video_inputs)} before processor call")
				# Debug
				try:
					if os.getenv("DEBUG_MODE") == "true":
						print(f"[trainer] rank={self.accelerator.process_index} before processor; videos={len(video_inputs)}", file=sys.stderr, flush=True)
				except Exception:
					pass
			try:
				prompt_inputs = self.processing_class(
					text=prompts_text,
					images=images if "image" in inputs[0] else None,
					videos=video_inputs if "video" in inputs[0] else None,
					return_tensors="pt",
					padding=True,
					padding_side="left",
					add_special_tokens=False,
				)
				# Debug
				try:
					if os.getenv("DEBUG_MODE") == "true":
						print(f"[trainer] rank={self.accelerator.process_index} after processor", file=sys.stderr, flush=True)
				except Exception:
					pass
			except IndexError:
				# Fallback: some Processor versions expect list-of-lists per sample
				if "video" in inputs[0]:
					video_inputs_nested = [[vi] for vi in video_inputs]
					try:
						prompt_inputs = self.processing_class(
							text=prompts_text,
							images=images if "image" in inputs[0] else None,
							videos=video_inputs_nested,
							return_tensors="pt",
							padding=True,
							padding_side="left",
							add_special_tokens=False,
						)
					except IndexError:
						# Fallback 2: per-sample processor calls then manual batch collation
						per_inputs = []
						for i in range(len(prompts_text)):
							pi = self.processing_class(
								text=[prompts_text[i]],
								images=[images[i]] if "image" in inputs[0] else None,
								videos=[[video_inputs[i]]] if "video" in inputs[0] else None,
								return_tensors="pt",
								padding=True,
								padding_side="left",
								add_special_tokens=False,
							)
							per_inputs.append(pi)
						# Left-pad and concat input_ids/attention_mask
						pad_id = self.processing_class.pad_token_id or self.processing_class.eos_token_id
						max_len = max(x["input_ids"].size(1) for x in per_inputs)
						def left_pad(t, target, pad):
							cur = t.size(1)
							if cur == target:
								return t
							pad_tensor = torch.full((t.size(0), target - cur), pad, dtype=t.dtype, device=t.device)
							return torch.cat([pad_tensor, t], dim=1)
						input_ids = torch.cat([left_pad(x["input_ids"], max_len, pad_id) for x in per_inputs], dim=0)
						attention_mask = torch.cat([left_pad(x["attention_mask"], max_len, 0) for x in per_inputs], dim=0)
						prompt_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
						# Concat visual features
						if "image" in inputs[0]:
							prompt_inputs["pixel_values"] = torch.cat([x["pixel_values"] for x in per_inputs], dim=0)
							if "image_grid_thw" in per_inputs[0]:
								igt_list = [x["image_grid_thw"] for x in per_inputs]
								prompt_inputs["image_grid_thw"] = torch.cat(igt_list, dim=0) if isinstance(igt_list[0], torch.Tensor) else igt_list
						if "video" in inputs[0]:
							pvv_list = [x["pixel_values_videos"] for x in per_inputs]
							prompt_inputs["pixel_values_videos"] = torch.cat(pvv_list, dim=0)
							vgt_list = [x["video_grid_thw"] for x in per_inputs]
							prompt_inputs["video_grid_thw"] = torch.cat(vgt_list, dim=0) if isinstance(vgt_list[0], torch.Tensor) else vgt_list
							if "second_per_grid_ts" in per_inputs[0]:
								spgt_list = [x["second_per_grid_ts"] for x in per_inputs]
								prompt_inputs["second_per_grid_ts"] = torch.cat(spgt_list, dim=0) if isinstance(spgt_list[0], torch.Tensor) else spgt_list
				else:
					raise
		else:
			prompt_inputs = self.processing_class(
				text=prompts_text,
				return_tensors="pt",
				padding=True,
				padding_side="left",
				add_special_tokens=False,
			)
		prompt_inputs = super()._prepare_inputs(prompt_inputs)

		if self.max_prompt_length is not None:
			prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -self.max_prompt_length:]
			prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -self.max_prompt_length:]

		# Keep attention_mask to ensure it matches input_ids length for Qwen2.5‑VL rope index
		try:
			ids = prompt_inputs["input_ids"]
			am = prompt_inputs.get("attention_mask", None)
			if am is None:
				pad_id = self.processing_class.pad_token_id or self.processing_class.eos_token_id
				prompt_inputs["attention_mask"] = (ids != pad_id).long()
			else:
				if am.size(1) != ids.size(1):
					pad_side = getattr(getattr(self.processing_class, "tokenizer", None), "padding_side", "left")
					if am.size(1) > ids.size(1):
						# Crop mask to match ids
						if pad_side == "left":
							am = am[:, -ids.size(1):]
						else:
							am = am[:, :ids.size(1)]
					else:
						# Pad mask with zeros to match ids
						diff = ids.size(1) - am.size(1)
						if pad_side == "left":
							am = torch.nn.functional.pad(am, (diff, 0), value=0)
						else:
							am = torch.nn.functional.pad(am, (0, diff), value=0)
					prompt_inputs["attention_mask"] = am.long()
		except Exception:
			pass

		# Safety: if any residual mismatch remains, drop attention_mask to let model rebuild it internally
		try:
			if "attention_mask" in prompt_inputs:
				if prompt_inputs["attention_mask"].size(1) != prompt_inputs["input_ids"].size(1):
					prompt_inputs.pop("attention_mask", None)
		except Exception:
			prompt_inputs.pop("attention_mask", None)

		# 2) Generate
		# 将视觉张量转换为与混合精度一致的 dtype，避免 FlashAttention 收到 fp32
		try:
			target_dtype = None
			if getattr(self.accelerator, "mixed_precision", None) == "bf16":
				target_dtype = torch.bfloat16
			elif getattr(self.accelerator, "mixed_precision", None) == "fp16":
				target_dtype = torch.float16
			# fallback：从模型权重推断
			if target_dtype is None:
				try:
					target_dtype = next(self.model.parameters()).dtype
				except Exception:
					target_dtype = torch.float16
			for _key in ("pixel_values", "pixel_values_videos"):
				if _key in prompt_inputs and isinstance(prompt_inputs[_key], torch.Tensor):
					if prompt_inputs[_key].dtype != target_dtype:
						prompt_inputs[_key] = prompt_inputs[_key].to(dtype=target_dtype)
		except Exception:
			pass

		# Debug
		try:
			if os.getenv("DEBUG_MODE") == "true":
				print(f"[trainer] rank={self.accelerator.process_index} before generate", file=sys.stderr, flush=True)
		except Exception:
			pass
		# Ensure all ranks reach the same point before generation
		try:
			self.accelerator.wait_for_everyone()
		except Exception:
			pass
		with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
			# To reduce peak memory, generate num_return_sequences=1 multiple times,
			# then concatenate along batch dimension instead of generating all at once.
			try:
				from copy import deepcopy
			except Exception:
				deepcopy = lambda x: x
			gen_cfg_single = deepcopy(self.generation_config)
			gen_cfg_single.num_return_sequences = 1
			generated_chunks = []
			for _ in range(max(1, self.num_generations)):
				_auto_dtype = torch.float16 if getattr(self.accelerator, "mixed_precision", None) == "fp16" else torch.bfloat16
				with torch.autocast(device_type="cuda", dtype=_auto_dtype):
					chunk_ids = unwrapped_model.generate(
						**prompt_inputs,
						generation_config=gen_cfg_single,
						synced_gpus=True,
						use_cache=False,
					)
				generated_chunks.append(chunk_ids)
			prompt_completion_ids = torch.cat(generated_chunks, dim=0)
		# Extra barrier after generation to keep ranks aligned
		try:
			self.accelerator.wait_for_everyone()
		except Exception:
			pass
		# Debug
		try:
			if os.getenv("DEBUG_MODE") == "true":
				print(f"[trainer] rank={self.accelerator.process_index} after generate", file=sys.stderr, flush=True)
		except Exception:
			pass
		prompt_length = prompt_inputs["input_ids"].size(1)
		completion_ids = prompt_completion_ids[:, prompt_length:]

		# --- Enter autocast context for all subsequent model calls (logp calculation) ---
		_auto_dtype = torch.float16 if getattr(self.accelerator, "mixed_precision", None) == "fp16" else torch.bfloat16
		with torch.autocast(device_type="cuda", dtype=_auto_dtype):
			# 3) Per-token logps
			def get_per_token_logps(m, input_ids, **kwargs):
				logits = m(input_ids, **kwargs).logits
				logits = logits[:, :-1, :]
				input_ids = input_ids[:, 1:]
				per_token_logps = []
				per_logps = []
				for logits_row, input_ids_row in zip(logits, input_ids):
					log_probs = logits_row.log_softmax(dim=-1)
					token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
					per_token_logps.append(token_log_prob)
					per_logps.append(log_probs)
				return torch.stack(per_token_logps), torch.stack(per_logps)

			# Remove text ids from kwargs to avoid duplication
			prompt_inputs.pop("input_ids", None)
			prompt_inputs.pop("attention_mask", None)

			# Repeat visual features for G generations to match (B*G, ...)
			repeats = self.num_generations
			for key in ("pixel_values", "pixel_values_videos"):
				if key in prompt_inputs and isinstance(prompt_inputs[key], torch.Tensor):
					prompt_inputs[key] = prompt_inputs[key].repeat_interleave(repeats, dim=0)
			for key in ("image_grid_thw", "video_grid_thw", "second_per_grid_ts"):
				if key in prompt_inputs:
					val = prompt_inputs[key]
					if isinstance(val, torch.Tensor):
						prompt_inputs[key] = val.repeat_interleave(repeats, dim=0)
					elif isinstance(val, list):
						prompt_inputs[key] = [x for x in val for _ in range(repeats)]

			per_token_logps, per_logps = get_per_token_logps(model, prompt_completion_ids, **prompt_inputs)
			per_token_logps = per_token_logps[:, prompt_length - 1:]
			per_logps = per_logps[:, prompt_length - 1:]

			# 4) Reference logps
			if self.beta > 0:
				with torch.inference_mode():
					if self.ref_model is not None:
						ref_per_token_logps, ref_per_logps = get_per_token_logps(self.ref_model, prompt_completion_ids, **prompt_inputs)
					else:
						with self.accelerator.unwrap_model(model).disable_adapter():
							ref_per_token_logps, ref_per_logps = get_per_token_logps(model, prompt_completion_ids, **prompt_inputs)
				ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1:]
			else:
				ref_per_token_logps = per_token_logps.detach()
				ref_per_logps = per_logps.detach()

		# 5) Rewards
		completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
		if is_conversational(inputs[0]):
			completions = [[{"role": "assistant", "content": c}] for c in completions]
		prompts_flat = [p for p in prompts for _ in range(self.num_generations)]

		rewards_per_func = torch.zeros(len(prompts_flat), len(self.reward_funcs), device=device)
		for i, (reward_func, reward_processing_class) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
			if isinstance(reward_func, PreTrainedModel):
				if is_conversational(inputs[0]):
					messages = [{"messages": p + c} for p, c in zip(prompts_flat, completions)]
					texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
				else:
					texts = [p + c for p, c in zip(prompts_flat, completions)]
				reward_inputs = reward_processing_class(texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False)
				reward_inputs = super()._prepare_inputs(reward_inputs)
				with torch.inference_mode():
					rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
			else:
				reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
				for key in reward_kwargs:
					for example in inputs:
						reward_kwargs[key].extend([example[key]] * self.num_generations)
				reward_kwargs["per_token_logps"] = per_token_logps.detach()
				reward_kwargs["per_logps"] = per_logps.detach()
				reward_kwargs["trainer"] = self
				reward_kwargs["completion_ids"] = completion_ids
				reward_kwargs["tag_tokens"] = getattr(self, 'tag_tokens', None)
				try:
					reward_kwargs["video_path"] = inputs[0].get("video", None)
				except Exception:
					reward_kwargs["video_path"] = None
				output_reward_func = reward_func(prompts=prompts_flat, completions=completions, **reward_kwargs)
				rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

		# Apply base reward weights and optional balanced component (PINN)
		weights_tensor = torch.tensor(self.reward_weights, dtype=torch.float32, device=device)

		# Early steps: upweight format reward to encourage well-formed outputs
		if self.state.global_step < self.format_weight_warmup_steps:
			for idx, rf in enumerate(self.reward_funcs):
				name = getattr(rf, "__name__", "")
				if "format" in name:
					weights_tensor[idx] *= self.format_weight_warmup_factor

		base_weighted = (rewards_per_func * weights_tensor).sum(dim=1)
		# Balanced component computed separately (kept for metrics)
		balanced_component = None
		if self.pinn_model is not None and self.state.global_step >= self.balanced_reward_start_step:
			if is_conversational(inputs[0]):
				comp_texts = [c[0]["content"] for c in completions]
			else:
				comp_texts = completions
			br = self._get_balanced_reward(comp_texts)
			if br.numel() > 0:
				if getattr(self.state, "max_steps", 0) and self.state.max_steps > 0:
					span = max(1, self.state.max_steps - self.balanced_reward_start_step)
					progress = min(max(0, self.state.global_step - self.balanced_reward_start_step) / span, 1.0)
				else:
					progress = 1.0
				weight = self.balanced_reward_init_weight + (self.balanced_reward_final_weight - self.balanced_reward_init_weight) * progress
				balanced_component = br * weight
				self._metrics["rewards/balanced_reward"].append(br.mean().item())
				self._metrics["balanced_weight"].append(weight)
		rewards = base_weighted if balanced_component is None else (base_weighted + balanced_component)
		mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
		std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
		mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
		std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
		advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

		# 6) Loss
		old_per_token_logps = per_token_logps.detach()
		if self.beta > 0:
			diff = ref_per_token_logps - per_token_logps
			diff = torch.clamp(diff, min=-11.0, max=11.0)
		else:
			diff = torch.zeros_like(per_token_logps)
		per_token_kl = torch.exp(diff) - diff - 1

		coef_1 = torch.exp(per_token_logps - old_per_token_logps)
		coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
		per_token_loss = torch.min(coef_1 * advantages.unsqueeze(1), coef_2 * advantages.unsqueeze(1))
		per_token_loss = -(per_token_loss - self.beta * per_token_kl)

		is_eos_id = self.processing_class.eos_token_id
		if is_eos_id is None:
			is_eos_id = self.tokenizer.eos_token_id
		is_eos = completion_ids == is_eos_id
		eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=self.accelerator.device)
		eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
		sequence_indices = torch.arange(is_eos.size(1), device=self.accelerator.device).expand(is_eos.size(0), -1)
		completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

		if self.loss_type == "grpo":
			loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
		elif self.loss_type == "tw_grpo":
			loss = self._loss_tw_grpo(per_logps, completion_mask, completion_ids, per_token_loss)
		else:
			loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()

		# Metrics
		completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
		self._metrics["completion_length"].append(completion_length)
		reward_per_func = self.accelerator.gather_for_metrics(rewards_per_func).mean(0)
		for i, reward_func in enumerate(self.reward_funcs):
			if isinstance(reward_func, PreTrainedModel):
				reward_func_name = reward_func.config._name_or_path.split("/")[-1]
			else:
				reward_func_name = reward_func.__name__
			self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())
		self._metrics["reward"].append(self.accelerator.gather_for_metrics(rewards).mean().item())
		self._metrics["advantages"].append(self.accelerator.gather_for_metrics(advantages).mean().item())
		self._metrics["reward_mean"].append(self.accelerator.gather_for_metrics(mean_grouped_rewards).mean().item())
		self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())
		mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
		self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

		return loss

	def _loss_tw_grpo(self, per_logps, completion_mask, completion_ids, per_token_loss):
		# Memory-efficient token-importance weighting: iterate over tokens to avoid (B×G×T×V) allocations
		B, T, V = per_logps.shape
		if B % self.num_generations != 0:
			return ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
		batch_size = B // self.num_generations

		# Process per token to keep only (batch_size×num_generations×V) active at a time
		token_kl_chunks = []
		uniform_log_dist = torch.full((V,), -math.log(V), device=per_logps.device, dtype=per_logps.dtype)
		for i in range(T):
			# (B, V) -> (batch_size, G, V)
			logps_slice = per_logps[:, i, :].view(batch_size, self.num_generations, V)
			mask_slice = completion_mask[:, i].view(batch_size, self.num_generations, 1)
			# Replace padded positions with uniform distribution in log space
			masked_logps_slice = torch.where(mask_slice == 1, logps_slice, uniform_log_dist)
			# Mean across generations
			mean_logps_slice = masked_logps_slice.mean(dim=1, keepdim=True)
			# KL(mean || each)
			diff_slice = torch.clamp(mean_logps_slice - masked_logps_slice, min=-11.0, max=11.0)
			kl_slice = (torch.exp(diff_slice) - diff_slice - 1).sum(dim=-1)  # (batch_size, G)
			token_kl_chunks.append(kl_slice)

		# (batch_size, G, T) -> (batch_size, T)
		token_kl = torch.stack(token_kl_chunks, dim=2).mean(dim=1)
		# Min-max normalize per sequence
		kl_min = token_kl.min(dim=1, keepdim=True)[0]
		kl_max = token_kl.max(dim=1, keepdim=True)[0]
		normalized_kl = (token_kl - kl_min) / (kl_max - kl_min + 1e-8)
		token_weights = 1.0 + (self.alpha - 1.0) * normalized_kl
		# Broadcast back to (B, T)
		token_weights = token_weights.repeat_interleave(self.num_generations, dim=0)
		token_weights = token_weights * completion_mask
		weighted_loss = per_token_loss * token_weights
		return (weighted_loss * completion_mask).sum() / completion_mask.sum()

	def log(self, logs: dict[str, float], *args, **kwargs) -> None:
		"""Merge accumulated custom metrics into logs and forward to parent logger."""
		for key, values in self._metrics.items():
			if len(values) > 0:
				logs[key] = sum(values) / len(values)
		# reset for next window
		self._metrics = defaultdict(list)
		super().log(logs, *args, **kwargs)
