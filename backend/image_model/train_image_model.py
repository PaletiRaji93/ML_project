"""
=============================================================
EyeScan AI - Image Model Training (PyTorch + timm)
=============================================================
Architecture : EfficientNetB0 (ImageNet pretrained via timm)
Framework    : PyTorch (Python 3.11 + Windows 11 compatible)
Input        : 224x224 RGB fundus images
Output       : 4 classes (Cataract, DR, Glaucoma, Normal)
Target Acc   : >= 80%

Techniques Used:
  - EfficientNetB0 pretrained on ImageNet (timm library)
  - 2-Stage training: head only -> full fine-tune
  - Heavy augmentation (rotation, flip, zoom, color jitter)
  - WeightedRandomSampler for class imbalance
  - CosineAnnealingLR scheduler
  - Early stopping with best model checkpointing

Usage:
    python backend/image_model/train_image_model.py \
        --data_dir data/processed \
        --model_dir models \
        --epochs_stage1 15 \
        --epochs_stage2 20
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import timm

from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.preprocessing import label_binarize

# ─── Constants ────────────────────────────────────────────────────────────────

CLASSES     = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
IMAGE_SIZE  = 224
BATCH_SIZE  = 32
RANDOM_SEED = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Transforms ───────────────────────────────────────────────────────────────

def get_transforms(is_train: bool):
    """ImageNet mean/std normalization required for pretrained EfficientNetB0."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if is_train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=8),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])


# ─── Data Loaders ─────────────────────────────────────────────────────────────

def build_loaders(data_dir: Path, batch_size: int = BATCH_SIZE):
    """
    Build DataLoaders with WeightedRandomSampler for class imbalance.
    num_workers=0 is required on Windows to avoid multiprocessing errors.
    """
    train_dataset = datasets.ImageFolder(str(data_dir / "train"), transform=get_transforms(True))
    val_dataset   = datasets.ImageFolder(str(data_dir / "val"),   transform=get_transforms(False))
    test_dataset  = datasets.ImageFolder(str(data_dir / "test"),  transform=get_transforms(False))

    # Weighted sampler — gives equal chance to each class per batch
    targets       = train_dataset.targets
    class_counts  = np.bincount(targets)
    class_weights = 1.0 / class_counts
    sample_weights = [float(class_weights[t]) for t in targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,  num_workers=0, pin_memory=False, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,    num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,    num_workers=0)

    print(f"\n📂 Dataset loaded:")
    print(f"   Train : {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    print(f"   Classes: {train_dataset.classes}")

    return train_loader, val_loader, test_loader, train_dataset.class_to_idx


# ─── Model ────────────────────────────────────────────────────────────────────

def build_model(num_classes: int = 4, freeze_base: bool = True) -> nn.Module:
    """
    EfficientNetB0 from timm with custom 4-class head.
    Stage 1: base frozen, only head trains.
    Stage 2: everything unfrozen for fine-tuning.
    """
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
    num_features = model.num_features  # 1280 for EfficientNetB0

    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    # Custom head: BatchNorm -> Dense(256) -> Dense(128) -> Dense(4)
    # Note: timm with num_classes=0 already returns a flat [batch, num_features]
    # vector — no AdaptiveAvgPool2d or Flatten needed here.
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(num_features),
        nn.Linear(num_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.40),
        nn.Linear(256, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.30),
        nn.Linear(128, num_classes)
    )

    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"\n🏗  EfficientNetB0 | Trainable: {trainable:,} / {total:,} params | Device: {DEVICE}")
    return model.to(DEVICE)


def unfreeze_model(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = True
    print(f"\n🔓 Full model unfrozen for fine-tuning")


# ─── Train / Eval Loops ───────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs     = model(images)
            loss        = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)
    return total_loss / total, correct / total


def full_evaluation(model, test_loader) -> Dict:
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            probs   = torch.softmax(outputs, dim=1).cpu().numpy()
            preds   = outputs.argmax(1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    y_bin = label_binarize(all_labels, classes=list(range(len(CLASSES))))
    auc   = roc_auc_score(y_bin, all_probs, multi_class="ovr", average="macro")
    print(f"📈 Macro AUC: {auc:.4f}")
    return {"test_accuracy": float(acc), "macro_auc": float(auc)}


def plot_history(history: Dict, stage: str, model_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training History — Stage {stage}")
    axes[0].plot(history["train_acc"], label="Train"); axes[0].plot(history["val_acc"], label="Val")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history["train_loss"], label="Train"); axes[1].plot(history["val_loss"], label="Val")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(model_dir / f"training_curves_{stage}.png"), dpi=150)
    plt.close()
    print(f"📈 Curves saved → {model_dir / f'training_curves_{stage}.png'}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(args):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    data_dir  = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"  EyeScan AI — Image Training | Device: {DEVICE}")
    print("=" * 60)

    train_loader, val_loader, test_loader, class_to_idx = build_loaders(data_dir)
    with open(model_dir / "image_class_indices.json", "w") as f:
        json.dump(class_to_idx, f, indent=2)

    criterion = nn.CrossEntropyLoss()
    PATIENCE  = 8

    # ── STAGE 1 ────────────────────────────────────────────
    print("\n── STAGE 1: Head only (base frozen) ──")
    model     = build_model(num_classes=4, freeze_base=True)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_stage1, eta_min=1e-6)

    history1      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc      = 0.0
    patience_ctr  = 0

    for epoch in range(1, args.epochs_stage1 + 1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer)
        vl, va = evaluate(model, val_loader, criterion)
        scheduler.step()
        history1["train_loss"].append(tl); history1["val_loss"].append(vl)
        history1["train_acc"].append(ta);  history1["val_acc"].append(va)
        print(f"  [{epoch:2d}/{args.epochs_stage1}] TrainAcc:{ta*100:.1f}% ValAcc:{va*100:.1f}% Loss:{vl:.4f}")
        if va > best_acc:
            best_acc = va; patience_ctr = 0
            torch.save(model.state_dict(), model_dir / "image_model_best_stage1.pth")
            print(f"    ✅ Best: {best_acc*100:.1f}%")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print("    ⏹ Early stop"); break

    plot_history(history1, "stage1", model_dir)

    # ── STAGE 2 ────────────────────────────────────────────
    print("\n── STAGE 2: Full fine-tune (all layers) ──")
    ckpt = model_dir / "image_model_best_stage1.pth"
    if ckpt.exists():
        model.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))

    unfreeze_model(model)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_stage2, eta_min=1e-7)

    history2     = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc     = 0.0
    patience_ctr = 0

    for epoch in range(1, args.epochs_stage2 + 1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer)
        vl, va = evaluate(model, val_loader, criterion)
        scheduler.step()
        history2["train_loss"].append(tl); history2["val_loss"].append(vl)
        history2["train_acc"].append(ta);  history2["val_acc"].append(va)
        print(f"  [{epoch:2d}/{args.epochs_stage2}] TrainAcc:{ta*100:.1f}% ValAcc:{va*100:.1f}% Loss:{vl:.4f}")
        if va > best_acc:
            best_acc = va; patience_ctr = 0
            torch.save(model.state_dict(), model_dir / "image_model_best_stage2.pth")
            print(f"    ✅ Best: {best_acc*100:.1f}%")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print("    ⏹ Early stop"); break

    plot_history(history2, "stage2", model_dir)

    # ── Save Final ─────────────────────────────────────────
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_to_idx"    : class_to_idx,
        "num_classes"     : len(CLASSES),
        "classes"         : CLASSES,
        "image_size"      : IMAGE_SIZE
    }, model_dir / "image_model_final.pth")
    print(f"\n💾 Final model → {model_dir / 'image_model_final.pth'}")

    # ── Final Eval ─────────────────────────────────────────
    best2 = model_dir / "image_model_best_stage2.pth"
    if best2.exists():
        model.load_state_dict(torch.load(str(best2), map_location=DEVICE))
    results = full_evaluation(model, test_loader)
    with open(model_dir / "image_model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n🎉 Done! Accuracy: {results['test_accuracy']*100:.2f}%  AUC: {results['macro_auc']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",      default="data/processed")
    parser.add_argument("--model_dir",     default="models")
    parser.add_argument("--epochs_stage1", type=int, default=15)
    parser.add_argument("--epochs_stage2", type=int, default=20)
    train(parser.parse_args())