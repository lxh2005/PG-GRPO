import argparse
import os
from typing import Optional

import torch
import json
import re

# Import base evaluation function
import sys
sys.path.insert(0, os.path.dirname(__file__))
from eval_clevrer import evaluate as base_evaluate


def _load_pinn_model(pinn_path: str = None, device: str = "cpu"):
    """Load pre-trained PINN model"""
    try:
        from open_r1.pinn0_6 import PINN
        
        if pinn_path and os.path.exists(pinn_path):
            path = pinn_path
        else:
            path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "open_r1", "PINN.pth")
        
        if os.path.exists(path):
            pinn = PINN(input_size=2, hidden_size=25).to(device)
            checkpoint = torch.load(path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                pinn.load_state_dict(checkpoint['model_state_dict'])
            else:
                pinn.load_state_dict(checkpoint)
            pinn.eval()
            print(f"Loaded PINN model from {path}")
            return pinn
        else:
            print(f"Warning: PINN model not found at {path}")
            return None
    except Exception as e:
        print(f"Warning: Failed to load PINN model: {e}")
        return None


def extract_physics_score(pinn, text: str, device: str = "cpu", balanced_k: float = 1.0) -> float:
    """Extract physics consistency score from generated text"""
    if pinn is None:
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
            x_t = torch.tensor([[x]], dtype=torch.float32, device=device, requires_grad=True)
            t_t = torch.tensor([[t]], dtype=torch.float32, device=device, requires_grad=True)
            with torch.enable_grad():
                residual = pde_residual(pinn, x_t, t_t, velocity=1.0)
            try:
                residual_val = float(residual.item())
            except:
                residual_val = 0.0
            score = 1.0 / (1.0 + balanced_k * max(residual_val, 0.0))
            scores.append(score)
        
        return sum(scores) / len(scores) if scores else 0.0
    except Exception as e:
        print(f"Error computing physics score: {e}")
        return 0.0


def calculate_combined_reward(accuracy: float, format_score: float, physics_score: float,
                             acc_weight: float = 1.0, fmt_weight: float = 1.0,
                             physics_weight: float = 0.0) -> float:
    """Calculate combined reward"""
    base_reward = acc_weight * accuracy + fmt_weight * format_score
    total_reward = (1 - physics_weight) * base_reward + physics_weight * physics_score
    return total_reward


def evaluate_with_physics(model_name: str, batch_size: int, 
                         acc_weight: float = 1.0, fmt_weight: float = 1.0,
                         physics_weight: float = 0.0, balanced_k: float = 1.0,
                         pinn_path: str = None, pinn_device: str = "cpu"):
    """
    Evaluate model with physics reward
    
    Args:
        model_name: Model path
        batch_size: Batch size for evaluation
        acc_weight: Accuracy reward weight
        fmt_weight: Format reward weight
        physics_weight: Physics reward weight (0.0=disabled)
        balanced_k: Balance factor for physics scoring
        pinn_path: Path to PINN model (optional)
        pinn_device: Device for PINN (cpu or cuda)
    """
    
    metrics, results = base_evaluate(model_name=model_name, batch_size=batch_size)
    
    pinn = None
    if physics_weight > 0:
        pinn = _load_pinn_model(pinn_path, device=pinn_device)
    
    physics_scores = []
    combined_rewards = []
    
    for r in results:
        out_text = r.get("model_output", "")
        acc = float(r.get("accuracy_score", 0.0))
        fmt = float(r.get("format_score", 0.0))
        
        phys = extract_physics_score(pinn, out_text, device=pinn_device, balanced_k=balanced_k) if pinn else 0.0
        physics_scores.append(phys)
        
        combined = calculate_combined_reward(acc, fmt, phys, acc_weight, fmt_weight, physics_weight)
        combined_rewards.append(combined)
        
        r['physics_score'] = phys
        r['combined_reward'] = combined
    
    if physics_scores:
        metrics["avg_physics_score"] = sum(physics_scores) / len(physics_scores)
    else:
        metrics["avg_physics_score"] = 0.0
    
    if combined_rewards:
        metrics["avg_combined_reward"] = sum(combined_rewards) / len(combined_rewards)
    else:
        metrics["avg_combined_reward"] = 0.0
    
    metrics["avg_accuracy_score"] = sum(r.get("accuracy_score", 0.0) for r in results) / len(results) if results else 0.0
    metrics["avg_format_score"] = sum(r.get("format_score", 0.0) for r in results) / len(results) if results else 0.0
    
    print("\n" + "="*50)
    print("Evaluation Summary with Physics Reward:")
    print("="*50)
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {round(value, 4)}")
        else:
            print(f"{key}: {value}")
    print("="*50 + "\n")
    
    return metrics, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--acc_weight", type=float, default=1.0)
    parser.add_argument("--fmt_weight", type=float, default=1.0)
    parser.add_argument("--physics_weight", type=float, default=0.0)
    parser.add_argument("--balanced_k", type=float, default=1.0)
    parser.add_argument("--pinn_path", type=str, default=None)
    parser.add_argument("--pinn_device", type=str, default="cpu")
    args = parser.parse_args()

    evaluate_with_physics(
        model_name=args.model_name,
        batch_size=args.batch_size,
        acc_weight=args.acc_weight,
        fmt_weight=args.fmt_weight,
        physics_weight=args.physics_weight,
        balanced_k=args.balanced_k,
        pinn_path=args.pinn_path,
        pinn_device=args.pinn_device,
    )


if __name__ == "__main__":
    main()


