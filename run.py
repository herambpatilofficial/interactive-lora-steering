"""
Interactive LoRA Steering for Machine Unlearning
================================================
Reference implementation for "Interactive LoRA Steering for Machine Unlearning"
(Patil, IJARAS/IJC 2025).

Reproduces class-wise forgetting on MNIST (CNN) and CIFAR-10 (ResNet-18) using:
- LoRA+IHL (proposed): Low-Rank Adaptation with Inverted Hinge Loss
- LoRA+GA: Gradient Ascent via negative cross-entropy
- Retraining: Gold standard (train from scratch on retain set)
- GA Full: Gradient ascent on all model parameters
- Zeroing: Naive zeroing of forget-class classifier weights
- LoRA FT: LoRA fine-tuning on retain set only

Usage:
    python run.py --dataset mnist --forget-class 3
    python run.py --dataset cifar10 --forget-class 3  # forget 'cat'
"""

import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import numpy as np


# ═══════════════════════════════════════════════════════════════
# Inverted Hinge Loss (IHL) for Classification
# ═══════════════════════════════════════════════════════════════

def inverted_hinge_loss(logits: torch.Tensor, forget_labels: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """
    L_IHL(x) = max(0, m + p(y_forget|x) - max_{v != y_forget} p(v|x))

    Penalizes the model for having high probability on the forget class
    relative to the next-best alternative. Bounded and stable unlike
    negative cross-entropy used in standard Gradient Ascent.
    """
    probs = F.softmax(logits, dim=1)
    forget_prob = probs[torch.arange(probs.size(0)), forget_labels]
    # Get highest probability among non-forget classes
    mask = torch.ones_like(probs).scatter_(1, forget_labels.unsqueeze(1), 0)
    best_other_prob = (probs * mask).max(dim=1).values
    loss = F.relu(margin + forget_prob - best_other_prob)
    return loss.mean()


# ═══════════════════════════════════════════════════════════════
# Standard LoRA Wrapper
# ═══════════════════════════════════════════════════════════════

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        in_f, out_f = linear.in_features, linear.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        return self.linear(x) + self.scaling * (x @ self.lora_A.T @ self.lora_B.T)


def apply_lora(model: nn.Module, target_names: list[str], rank: int = 8, alpha: float = 16.0):
    """Replace named Linear submodules with LoRALinear."""
    replacements = {}
    for name, module in model.named_modules():
        if any(t in name for t in target_names) and isinstance(module, nn.Linear):
            replacements[name] = LoRALinear(module, rank=rank, alpha=alpha)

    for name, lora_mod in replacements.items():
        parent_name, _, child = name.rpartition(".")
        if parent_name:
            parent = model.get_submodule(parent_name)
        else:
            parent = model
        setattr(parent, child, lora_mod)

    return model


# ═══════════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════════

class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1600, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        return self.classifier(x)


def get_model(dataset: str, device: torch.device) -> nn.Module:
    if dataset == "mnist":
        return MNISTCNN().to(device)
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(512, 10)
        return model.to(device)


def get_loRA_targets(dataset: str) -> list[str]:
    """Which linear layers to apply LoRA to."""
    if dataset == "mnist":
        return ["classifier.2", "classifier.4"]  # final 2 linear layers in classifier
    else:
        return ["fc"]


# ═══════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════

def get_data(dataset: str, forget_class: int):
    if dataset == "mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train = datasets.MNIST("data/mnist", train=True, download=True, transform=tf)
        test = datasets.MNIST("data/mnist", train=False, download=True, transform=tf)
    else:
        tf = transforms.Compose([
            transforms.Resize(224), transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train = datasets.CIFAR10("data/cifar10", train=True, download=True, transform=tf)
        test = datasets.CIFAR10("data/cifar10", train=False, download=True, transform=tf)
    return train, test


def split_forget_retain(dataset, forget_class: int):
    """Split full dataset into forget set (class c) and retain set (all others)."""
    targets = torch.tensor(dataset.targets)
    forget_idx = (targets == forget_class).nonzero(as_tuple=True)[0]
    retain_idx = (targets != forget_class).nonzero(as_tuple=True)[0]
    return forget_idx, retain_idx


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct, total, all_confidences, all_labels = 0, 0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            all_confidences.append(probs.cpu())
            all_labels.append(y.cpu())
    return correct / total, torch.cat(all_confidences).numpy(), torch.cat(all_labels).numpy()


def mia_metrics(model: nn.Module, forget_loader: DataLoader, test_loader: DataLoader, device: torch.device):
    """
    Membership Inference Attack: train a logistic regression classifier
    to distinguish forget-set samples from test-set samples based on
    model output confidences. Returns AUC (closer to 0.5 = better privacy)
    and Efficacy (accuracy of MIA at identifying forget samples as non-members).
    """
    _, forget_confs, _ = evaluate(model, forget_loader, device)
    _, test_confs, _ = evaluate(model, test_loader, device)

    n_forget = min(len(forget_confs), len(test_confs))
    X = np.vstack([forget_confs[:n_forget], test_confs[:n_forget]])
    y = np.hstack([np.ones(n_forget), np.zeros(n_forget)])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    y_prob = clf.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, y_prob)
    # Efficacy: fraction of forget samples correctly labeled as members (we want LOW)
    efficacy = clf.score(forget_confs[:n_forget], np.ones(n_forget))
    return auc, efficacy


# ═══════════════════════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════════════════════

def train_epoch(model, loader, opt, criterion_fn, device, mode="train"):
    model.train() if mode == "train" else None
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = criterion_fn(logits, y)
        if mode == "train":
            loss.backward()
            opt.step()
        total_loss += loss.item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), correct / total


# ═══════════════════════════════════════════════════════════════
# Baselines
# ═══════════════════════════════════════════════════════════════

def baseline_retrain(dataset, forget_class, device):
    """Retrain from scratch on retain set only — gold standard."""
    train_full, test_full = get_data(dataset, forget_class)
    forget_idx, retain_idx = split_forget_retain(train_full, forget_class)

    retain_train = Subset(train_full, retain_idx)
    retain_loader = DataLoader(retain_train, batch_size=64, shuffle=True)

    model = get_model(dataset, device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    for _ in range(3 if dataset == "mnist" else 5):
        train_epoch(model, retain_loader, opt, criterion, device)
    elapsed = time.time() - t0

    test_loader = DataLoader(test_full, batch_size=256, shuffle=False)
    test_acc, _, _ = evaluate(model, test_loader, device)

    # Forget accuracy on test forget samples
    forget_test = Subset(test_full, [i for i, (_, y) in enumerate(test_full) if y == forget_class])
    forget_loader = DataLoader(forget_test, batch_size=256, shuffle=False)
    forget_acc, _, _ = evaluate(model, forget_loader, device)

    # Retain accuracy
    retain_test = Subset(test_full, [i for i, (_, y) in enumerate(test_full) if y != forget_class])
    retain_loader = DataLoader(retain_test, batch_size=256, shuffle=False)
    retain_acc, _, _ = evaluate(model, retain_loader, device)

    mia_auc, mia_eff = mia_metrics(model, forget_loader, test_loader, device)
    return {"test_acc": test_acc, "forget_acc": forget_acc, "retain_acc": retain_acc,
            "time": elapsed, "mia_auc": mia_auc, "mia_efficacy": mia_eff}


def baseline_ga_full(model, forget_loader, retain_loader, test_loader, device):
    """Gradient Ascent on ALL parameters using negative cross-entropy."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    t0 = time.time()
    for _ in range(5):
        for x, y in forget_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = -F.cross_entropy(model(x), y)  # negative = ascent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    elapsed = time.time() - t0
    test_acc, _, _ = evaluate(model, test_loader, device)
    forget_acc, _, _ = evaluate(model, forget_loader, device)
    retain_acc, _, _ = evaluate(model, retain_loader, device)
    mia_auc, mia_eff = mia_metrics(model, forget_loader, test_loader, device)
    return {"test_acc": test_acc, "forget_acc": forget_acc, "retain_acc": retain_acc,
            "time": elapsed, "mia_auc": mia_auc, "mia_efficacy": mia_eff}


def baseline_zeroing(model, forget_class):
    """Naively zero the weights/biases corresponding to the forget class in the final fc layer."""
    t0 = time.time()
    fc = model.fc if hasattr(model, "fc") else model.classifier[-1]
    with torch.no_grad():
        fc.weight[forget_class] = 0
        if fc.bias is not None:
            fc.bias[forget_class] = 0
    return time.time() - t0


def baseline_lora_ft(model, retain_loader, device, epochs=5, lr=1e-3):
    """LoRA Fine-Tuning on retain set with standard cross-entropy loss."""
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(lora_params, lr=lr)
    criterion = nn.CrossEntropyLoss()
    t0 = time.time()
    for _ in range(epochs):
        train_epoch(model, retain_loader, opt, criterion, device)
    return time.time() - t0


def baseline_lora_ga(model, forget_loader, device, epochs=5, lr=1e-3):
    """LoRA + Gradient Ascent: maximize loss on forget set using negative cross-entropy."""
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(lora_params, lr=lr)
    t0 = time.time()
    for _ in range(epochs):
        for x, y in forget_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = -F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
    return time.time() - t0


# ═══════════════════════════════════════════════════════════════
# Proposed: LoRA + IHL
# ═══════════════════════════════════════════════════════════════

def lora_ihl_unlearn(model, forget_loader, device, epochs=10, lr=1e-3, margin=2.0):
    """Unlearn using LoRA + Inverted Hinge Loss (proposed method)."""
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=lr)
    t0 = time.time()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in forget_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = inverted_hinge_loss(logits, y, margin=margin)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"    IHL epoch {epoch+1}: loss={total_loss/len(forget_loader):.4f}")
    return time.time() - t0


# ═══════════════════════════════════════════════════════════════
# Main experiment
# ═══════════════════════════════════════════════════════════════

def run_experiment(dataset: str = "mnist", forget_class: int = 3, device_str: str = "cuda"):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Interactive LoRA Steering — {dataset.upper()} (forget class {forget_class})")
    print(f"Device: {device}")
    print(f"{'='*60}")

    train_full, test_full = get_data(dataset, forget_class)
    forget_idx, retain_idx = split_forget_retain(train_full, forget_class)

    # Test set loaders
    test_loader = DataLoader(test_full, batch_size=256, shuffle=False)
    forget_test_idx = [i for i, (_, y) in enumerate(test_full) if y == forget_class]
    retain_test_idx = [i for i, (_, y) in enumerate(test_full) if y != forget_class]
    forget_test_loader = DataLoader(Subset(test_full, forget_test_idx), batch_size=256, shuffle=False)
    retain_test_loader = DataLoader(Subset(test_full, retain_test_idx), batch_size=256, shuffle=False)

    # Train set loaders
    forget_train_loader = DataLoader(Subset(train_full, forget_idx), batch_size=64, shuffle=True)
    retain_train_loader = DataLoader(Subset(train_full, retain_idx), batch_size=64, shuffle=True)

    results = {}

    # ── 1. Baseline: Full training ──
    print("\n[1/7] Baseline model...")
    model = get_model(dataset, device)
    if dataset == "mnist":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        full_loader = DataLoader(train_full, batch_size=64, shuffle=True)
        for _ in range(3):
            train_epoch(model, full_loader, opt, nn.CrossEntropyLoss(), device)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        full_loader = DataLoader(train_full, batch_size=64, shuffle=True)
        for _ in range(5):
            train_epoch(model, full_loader, opt, nn.CrossEntropyLoss(), device)
    test_acc, _, _ = evaluate(model, test_loader, device)
    forget_acc, _, _ = evaluate(model, forget_test_loader, device)
    retain_acc, _, _ = evaluate(model, retain_test_loader, device)
    mia_auc, mia_eff = mia_metrics(model, forget_test_loader, test_loader, device)
    results["Baseline"] = {"test_acc": test_acc, "forget_acc": forget_acc,
                           "retain_acc": retain_acc, "time": 0, "mia_auc": mia_auc, "mia_efficacy": mia_eff}
    baseline_model = model  # save for later methods
    print(f"  Test={test_acc:.4f} Forget={forget_acc:.4f} Retain={retain_acc:.4f}")

    # ── 2. Retraining ──
    print("\n[2/7] Retraining (gold standard)...")
    results["Retrain"] = baseline_retrain(dataset, forget_class, device)
    print(f"  Test={results['Retrain']['test_acc']:.4f} Forget={results['Retrain']['forget_acc']:.4f} "
          f"Time={results['Retrain']['time']:.1f}s")

    # ── 3. GA Full ──
    print("\n[3/7] Gradient Ascent (Full)...")
    ga_model = get_model(dataset, device)
    ga_model.load_state_dict(baseline_model.state_dict())
    results["GA Full"] = baseline_ga_full(ga_model, forget_train_loader, retain_test_loader, test_loader, device)
    print(f"  Test={results['GA Full']['test_acc']:.4f} Forget={results['GA Full']['forget_acc']:.4f}")

    # ── 4. Parameter Zeroing ──
    print("\n[4/7] Parameter Zeroing...")
    zero_model = get_model(dataset, device)
    zero_model.load_state_dict(baseline_model.state_dict())
    zt = baseline_zeroing(zero_model, forget_class)
    test_acc, _, _ = evaluate(zero_model, test_loader, device)
    forget_acc, _, _ = evaluate(zero_model, forget_test_loader, device)
    retain_acc, _, _ = evaluate(zero_model, retain_test_loader, device)
    mia_auc, mia_eff = mia_metrics(zero_model, forget_test_loader, test_loader, device)
    results["Zeroing"] = {"test_acc": test_acc, "forget_acc": forget_acc,
                          "retain_acc": retain_acc, "time": zt, "mia_auc": mia_auc, "mia_efficacy": mia_eff}
    print(f"  Test={test_acc:.4f} Forget={forget_acc:.4f}")

    # ── 5. LoRA FT (Retain) ──
    print("\n[5/7] LoRA FT (Retain)...")
    lora_ft_model = get_model(dataset, device)
    lora_ft_model.load_state_dict(baseline_model.state_dict())
    lora_ft_model = apply_lora(lora_ft_model, get_loRA_targets(dataset), rank=8, alpha=16)
    ft_time = baseline_lora_ft(lora_ft_model, retain_train_loader, device)
    test_acc, _, _ = evaluate(lora_ft_model, test_loader, device)
    forget_acc, _, _ = evaluate(lora_ft_model, forget_test_loader, device)
    retain_acc, _, _ = evaluate(lora_ft_model, retain_test_loader, device)
    mia_auc, mia_eff = mia_metrics(lora_ft_model, forget_test_loader, test_loader, device)
    results["LoRA FT"] = {"test_acc": test_acc, "forget_acc": forget_acc,
                          "retain_acc": retain_acc, "time": ft_time, "mia_auc": mia_auc, "mia_efficacy": mia_eff}
    print(f"  Test={test_acc:.4f} Forget={forget_acc:.4f} Time={ft_time:.1f}s")

    # ── 6. LoRA+GA ──
    print("\n[6/7] LoRA+GA...")
    lora_ga_model = get_model(dataset, device)
    lora_ga_model.load_state_dict(baseline_model.state_dict())
    lora_ga_model = apply_lora(lora_ga_model, get_loRA_targets(dataset), rank=8, alpha=16)
    ga_time = baseline_lora_ga(lora_ga_model, forget_train_loader, device)
    test_acc, _, _ = evaluate(lora_ga_model, test_loader, device)
    forget_acc, _, _ = evaluate(lora_ga_model, forget_test_loader, device)
    retain_acc, _, _ = evaluate(lora_ga_model, retain_test_loader, device)
    mia_auc, mia_eff = mia_metrics(lora_ga_model, forget_test_loader, test_loader, device)
    results["LoRA+GA"] = {"test_acc": test_acc, "forget_acc": forget_acc,
                          "retain_acc": retain_acc, "time": ga_time, "mia_auc": mia_auc, "mia_efficacy": mia_eff}
    print(f"  Test={test_acc:.4f} Forget={forget_acc:.4f} Time={ga_time:.1f}s")

    # ── 7. LoRA+IHL (Proposed) ──
    print("\n[7/7] LoRA+IHL (Proposed)...")
    lora_ihl_model = get_model(dataset, device)
    lora_ihl_model.load_state_dict(baseline_model.state_dict())
    lora_ihl_model = apply_lora(lora_ihl_model, get_loRA_targets(dataset), rank=8, alpha=16)
    ihl_time = lora_ihl_unlearn(lora_ihl_model, forget_train_loader, device, epochs=10, lr=1e-3, margin=2.0)
    test_acc, _, _ = evaluate(lora_ihl_model, test_loader, device)
    forget_acc, _, _ = evaluate(lora_ihl_model, forget_test_loader, device)
    retain_acc, _, _ = evaluate(lora_ihl_model, retain_test_loader, device)
    mia_auc, mia_eff = mia_metrics(lora_ihl_model, forget_test_loader, test_loader, device)
    results["LoRA+IHL"] = {"test_acc": test_acc, "forget_acc": forget_acc,
                           "retain_acc": retain_acc, "time": ihl_time, "mia_auc": mia_auc, "mia_efficacy": mia_eff}
    print(f"  Test={test_acc:.4f} Forget={forget_acc:.4f} Time={ihl_time:.1f}s")

    # ── Results table ──
    print(f"\n{'='*80}")
    print(f"{'Method':<15} {'Test Acc':>10} {'Retain Acc':>10} {'Forget Acc':>10} {'Time(s)':>8} {'MIA AUC':>8} {'MIA Eff':>8}")
    print(f"{'-'*80}")
    for name, r in results.items():
        print(f"{name:<15} {r['test_acc']:>10.4f} {r['retain_acc']:>10.4f} "
              f"{r['forget_acc']:>10.4f} {r['time']:>8.1f} {r['mia_auc']:>8.4f} {r['mia_efficacy']:>8.4f}")
    print(f"{'='*80}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive LoRA Steering Reproduction")
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    parser.add_argument("--forget-class", type=int, default=3, help="Class index to forget (default: 3)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_experiment(args.dataset, args.forget_class, args.device)
