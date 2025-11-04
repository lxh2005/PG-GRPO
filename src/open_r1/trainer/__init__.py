"""Lightweight package init.

Avoid importing heavy trainer modules at import time to prevent optional
dependencies (e.g., datasets/pyarrow) from being pulled in unintentionally.

Submodules should be imported directly, e.g.:
    from open_r1.trainer.grpo_config import GRPOConfig
    from open_r1.trainer.pg_grpo_trainer import PGGRPOTrainer
    from open_r1.trainer.grpo_trainer import Qwen2VLGRPOTrainer
"""

__all__ = []

def __getattr__(name):
    if name == "Qwen2VLGRPOTrainer":
        from .grpo_trainer import Qwen2VLGRPOTrainer
        return Qwen2VLGRPOTrainer
    if name == "PGGRPOTrainer":
        from .pg_grpo_trainer import PGGRPOTrainer
        return PGGRPOTrainer
    if name == "GRPOConfig":
        from .grpo_config import GRPOConfig
        return GRPOConfig
    raise AttributeError(name)

