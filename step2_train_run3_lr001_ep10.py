import copy
import json
import math
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ==========================================
# 1. PATHS & HYPERPARAMETERS (Run 3: LR=0.001, 10 Epochs)
# ==========================================
BASE_DIR = Path(r"C:\Users\sadat\OneDrive\Desktop\Thesis_Defence")
FAST_DIR = Path(r"C:\CapsiLeaf_Fast_256")

TRAIN_DIR = (FAST_DIR / "train") if (FAST_DIR / "train").exists() else (BASE_DIR / "train_ready")
VAL_DIR = (FAST_DIR / "val") if (FAST_DIR / "val").exists() else (BASE_DIR / "prepared_dataset" / "val")
TEST_DIR = BASE_DIR / "prepared_dataset" / "test"  # Always evaluate on original untouched test images
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_WORKERS = 4
SEED = 42

# Easy-to-find dedicated output folder for this run
RUN_NAME = "Run3_ResNet50_Adam_LR0.001_10Epochs"
RUN_DIR = BASE_DIR / "runs" / RUN_NAME
MODEL_OUT = RUN_DIR / "best_resnet50.pth"
LOG_OUT = RUN_DIR / "training_log.csv"
CURVE_OUT = RUN_DIR / "accuracy_loss_curve.jpg"
REPORT_OUT = RUN_DIR / "test_classification_report.txt"
CM_OUT = RUN_DIR / "test_confusion_matrix.jpg"
CONFIG_OUT = RUN_DIR / "run_config.json"


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_dataloaders():
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=transform)
    test_ds = datasets.ImageFolder(TEST_DIR, transform=transform)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    assert train_ds.classes == class_names, "Mismatch between train folders and class_names.json!"
    assert val_ds.classes == class_names, "Mismatch between val folders and class_names.json!"
    assert test_ds.classes == class_names, "Mismatch between test folders and class_names.json!"

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, class_names


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool):
    model.train() if is_train else model.eval()
    use_amp = device.type == "cuda"

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for inputs, labels in tqdm(loader, leave=False, desc="Train" if is_train else "Val  "):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def plot_curves(df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    ax1.plot(df["epoch"], df["train_acc"] * 100, label="Train Accuracy", marker="o")
    ax1.plot(df["epoch"], df["val_acc"] * 100, label="Val Accuracy", marker="s")
    ax1.set_title(f"ResNet50 Accuracy (Adam, LR={LEARNING_RATE}, {EPOCHS} Epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(df["epoch"])
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o")
    ax2.plot(df["epoch"], df["val_loss"], label="Val Loss", marker="s")
    ax2.set_title(f"ResNet50 Loss (Adam, LR={LEARNING_RATE}, {EPOCHS} Epochs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_xticks(df["epoch"])
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(CURVE_OUT, dpi=300)
    plt.close()


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = correct / total
    denom = 1 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate_blind_test(model, test_loader, class_names, device):
    model.eval()
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)

    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs.to(device))
            preds = outputs.argmax(dim=1).cpu().numpy()
            for t, p in zip(labels.numpy(), preds):
                cm[t, p] += 1

    correct = int(np.trace(cm))
    total = int(cm.sum())
    acc = correct / total
    ci_low, ci_high = wilson_ci(correct, total)

    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    prec = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum != 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) != 0)

    w = max(len(c) for c in class_names) + 2
    lines = [
        f"Run: {RUN_NAME}",
        f"Blind Test Accuracy: {acc * 100:.2f}% ({correct}/{total})",
        f"95% Wilson CI: [{ci_low * 100:.2f}%, {ci_high * 100:.2f}%]\n",
        f"{'Cultivar':<{w}} {'Precision':>9} {'Recall':>9} {'F1-Score':>9} {'Support':>9}",
        "-" * (w + 40),
    ]
    for i, name in enumerate(class_names):
        lines.append(f"{name:<{w}} {prec[i]:>9.4f} {rec[i]:>9.4f} {f1[i]:>9.4f} {int(support[i]):>9d}")
    lines.append("-" * (w + 40))
    lines.append(f"{'Macro Avg':<{w}} {prec.mean():>9.4f} {rec.mean():>9.4f} {f1.mean():>9.4f} {total:>9d}")
    lines.append(
        f"{'Weighted Avg':<{w}} {np.average(prec, weights=support):>9.4f} "
        f"{np.average(rec, weights=support):>9.4f} {np.average(f1, weights=support):>9.4f} {total:>9d}"
    )

    mistakes = sorted(
        [(cm[i, j], class_names[i], class_names[j]) for i in range(n_cls) for j in range(n_cls) if i != j and cm[i, j] > 0],
        reverse=True,
    )
    lines.append("\nTop Misclassifications (True -> Predicted):")
    for count, t_cls, p_cls in mistakes[:10]:
        lines.append(f"  - {t_cls} -> {p_cls}: {count}")

    report_text = "\n".join(lines)
    print("\n" + report_text)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write(report_text)

    fig, ax = plt.subplots(figsize=(13, 11), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"CapsiLeaf 18-Class Confusion Matrix ({RUN_NAME} | Test Acc: {acc * 100:.2f}%)", pad=12)
    ax.set_xlabel("Predicted Cultivar")
    ax.set_ylabel("True Cultivar")
    ticks = np.arange(n_cls)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(n_cls):
        for j in range(n_cls):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(CM_OUT, dpi=300)
    plt.close(fig)
    return acc


def main():
    set_seed(SEED)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (CPU)"))
    print(f"Train source: {TRAIN_DIR}")
    print(f"Output folder: {RUN_DIR}")
    print(f"Config: ResNet50 | Adam | LR={LEARNING_RATE} | Epochs={EPOCHS} | Batch={BATCH_SIZE}\n")

    train_loader, val_loader, test_loader, class_names = get_dataloaders()

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())
    history = []
    start_total = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device, is_train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, scaler, device, is_train=False)
        elapsed = time.perf_counter() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "train_acc": round(tr_acc, 5),
            "val_loss": round(va_loss, 5),
            "val_acc": round(va_acc, 5),
            "epoch_sec": round(elapsed, 2),
        })

        improved = ""
        if va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, MODEL_OUT)
            improved = "  <-- Best Saved"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({elapsed:5.1f}s) | "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc * 100:6.2f}% | "
            f"Val Loss: {va_loss:.4f}, Acc: {va_acc * 100:6.2f}%{improved}"
        )

    total_min = (time.perf_counter() - start_total) / 60.0
    df = pd.DataFrame(history)
    df.to_csv(LOG_OUT, index=False)
    plot_curves(df)

    # Evaluate best validation checkpoint on untouched blind test split
    model.load_state_dict(best_weights)
    test_acc = evaluate_blind_test(model, test_loader, class_names, device)

    with open(CONFIG_OUT, "w", encoding="utf-8") as f:
        json.dump({
            "run_name": RUN_NAME,
            "model": "resnet50_IMAGENET1K_V2",
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 5),
            "best_val_loss": round(best_val_loss, 5),
            "blind_test_acc": round(test_acc, 5),
            "total_minutes": round(total_min, 2),
        }, f, indent=2)

    print(f"\nFinished in {total_min:.2f} min!")
    print(f"Best Val Acc: {best_val_acc * 100:.2f}% at Epoch {best_epoch} | Blind Test Acc: {test_acc * 100:.2f}%")
    print(f"Saved inside: {RUN_DIR}")


if __name__ == "__main__":
    main()