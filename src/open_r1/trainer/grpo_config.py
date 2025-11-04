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

from dataclasses import dataclass, field
from typing import Optional

from transformers import TrainingArguments
from trl import GRPOConfig as TrlGRPOConfig


@dataclass
class GRPOConfig(TrlGRPOConfig):
    r"""
    Extended GRPOConfig with additional fields for balanced reward weight scheduling.
    
    Inherits all fields from trl.GRPOConfig and adds:
    - balanced_reward_init_weight
    - balanced_reward_final_weight
    """

    # Parameters that control reward weight scheduling
    balanced_reward_init_weight: float = field(
        default=0.0,
        metadata={
            "help": "Initial physics reward weight when PINN is activated. "
            "Used for linear weight scheduling from init to final weight during training."
        },
    )
    balanced_reward_final_weight: float = field(
        default=0.0,
        metadata={
            "help": "Final physics reward weight at training end. "
            "If different from init_weight, weights will be linearly interpolated during training."
        },
    )