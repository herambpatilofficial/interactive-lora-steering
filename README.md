# Interactive LoRA Steering for Machine Unlearning

Reference implementation for **"Interactive LoRA Steering for Machine Unlearning"**
(Patil, IJARAS/IJC 2025).

Reproduces class-wise machine unlearning on MNIST and CIFAR-10 using
LoRA + Inverted Hinge Loss (IHL) with interactive user control.

## Quick Start

```bash
pip install -r requirements.txt

# MNIST — forget digit class 3
python run.py --dataset mnist --forget-class 3

# CIFAR-10 — forget class 3 (cat)
python run.py --dataset cifar10 --forget-class 3
```

## Methods Compared

| Method | Description |
|--------|-------------|
| **Baseline** | Original model trained on full dataset |
| **Retraining** | Gold standard — train from scratch on retain set only |
| **GA Full** | Gradient Ascent on all parameters (negative cross-entropy) |
| **Zeroing** | Zero out forget-class weights in final layer |
| **LoRA FT** | LoRA fine-tuning on retain set only |
| **LoRA+GA** | LoRA with gradient ascent on forget set |
| **LoRA+IHL** | Proposed — LoRA with Inverted Hinge Loss for stable, targeted unlearning |

## Inverted Hinge Loss

```
L_IHL(x) = max(0, m + p(y_forget | x) - max_{v != y_forget} p(v | x))
```

Unlike negative cross-entropy (used in GA), IHL is bounded and stable. It penalizes
the model specifically for having high confidence on the forget class relative to
the best alternative, preventing catastrophic forgetting of retained knowledge.

## Metrics

- **Test Accuracy**: Overall accuracy on full test set
- **Retain Accuracy**: Accuracy on retained (non-forgotten) classes
- **Forget Accuracy**: Accuracy on the forgotten class (lower = better unlearning)
- **Time**: Wall-clock time for the unlearning/retraining procedure
- **MIA AUC**: Membership inference attack AUC (closer to 0.5 = better privacy)
- **MIA Efficacy**: MIA predictor accuracy at identifying forget samples as members

## Requirements

- Python 3.10+
- PyTorch, torchvision
- scikit-learn (for MIA evaluation)
- GPU recommended (experiments run ~10-40s on T4 GPU, ~10min on CPU)

## Citation

```bibtex
@article{patil2025interactive,
  title={Interactive LoRA Steering for Machine Unlearning},
  author={Patil, Heramb Vivek},
  journal={International Journal of Computers (IJC)},
  year={2025},
  publisher={IJARAS}
}
```
