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
            print(f"PINN model device: {next(pinn.parameters()).device}")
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
    """
    Calculate combined reward with new formula:
    reward = format_score * fmt_weight + accuracy_score * acc_weight + physics_score * physics_weight
    
    This allows independent control of each reward component without them interfering with each other.
    For example, setting physics_weight=1.0 doesn't remove format/accuracy rewards.
    """
    total_reward = (format_score * fmt_weight + 
                   accuracy * acc_weight + 
                   physics_score * physics_weight)
    return total_reward


def evaluate_with_physics(model_name: str, batch_size: int, test_samples: int = None,
                         acc_weight: float = 1.0, fmt_weight: float = 1.0,
                         physics_weight: float = 0.0, balanced_k: float = 1.0,
                         pinn_path: str = None, pinn_device: str = "cpu"):
    """
    Evaluate model with physics reward
    
    Args:
        model_name: Model path
        batch_size: Batch size for evaluation
        test_samples: Number of samples to evaluate (None = all)
        acc_weight: Accuracy reward weight
        fmt_weight: Format reward weight
        physics_weight: Physics reward weight (0.0=disabled)
        balanced_k: Balance factor for physics scoring
        pinn_path: Path to PINN model (optional)
        pinn_device: Device for PINN (cpu or cuda)
    """
    
    import os
    
    # Always check TEST_SAMPLES environment variable as fallback
    test_samples_env = os.environ.get('TEST_SAMPLES')
    if test_samples is None and test_samples_env:
        try:
            test_samples = int(test_samples_env)
            print(f"? Using TEST_SAMPLES from environment: {test_samples}")
        except ValueError:
            print(f"? Could not parse TEST_SAMPLES environment variable: {test_samples_env}")
    elif test_samples_env:
        print(f"? Using TEST_SAMPLES from command line argument: {test_samples}")
    
    print(f"Final test_samples value: {test_samples}")
    
    metrics, results = base_evaluate(model_name=model_name, batch_size=batch_size, test_samples=test_samples)
    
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
    parser = argparse.ArgumentParser(description="Evaluate model with physics reward")
    parser.add_argument("--model_name", type=str, required=True, help="Model path")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--test_samples", type=int, default=None, nargs='?', 
                       help="Number of samples to evaluate (None = all)")
    parser.add_argument("--acc_weight", type=float, default=1.0, help="Accuracy weight")
    parser.add_argument("--fmt_weight", type=float, default=1.0, help="Format weight")
    parser.add_argument("--physics_weight", type=float, default=0.0, help="Physics weight")
    parser.add_argument("--balanced_k", type=float, default=1.0, help="Balance factor")
    parser.add_argument("--pinn_path", type=str, default=None, help="PINN model path")
    parser.add_argument("--pinn_device", type=str, default="cpu", help="PINN device")
    args = parser.parse_args()

    print(f"\n{'='*50}")
    print("Starting evaluation with physics reward...")
    print(f"Model: {args.model_name}")
    print(f"Batch size: {args.batch_size}")
    print(f"Test samples: {args.test_samples if args.test_samples else 'all'}")
    print(f"Physics weight: {args.physics_weight}")
    print(f"{'='*50}\n")
    
    metrics, results = evaluate_with_physics(
        model_name=args.model_name,
        batch_size=args.batch_size,
        test_samples=args.test_samples,
        acc_weight=args.acc_weight,
        fmt_weight=args.fmt_weight,
        physics_weight=args.physics_weight,
        balanced_k=args.balanced_k,
        pinn_path=args.pinn_path,
        pinn_device=args.pinn_device,
    )
    
    print(f"\nEvaluation completed with {len(results)} samples processed")


if __name__ == "__main__":
    main()


