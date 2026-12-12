import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# ==========================================
# 1. PATHS (Change RUN_NAME to evaluate any run)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "prepared_dataset" / "test"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

RUN_NAME = "Run3_ResNet50_Adam_LR0.001_10Epochs"
RUN_DIR = BASE_DIR / "runs" / RUN_NAME
MODEL_PATH = RUN_DIR / "best_resnet50.pth"

REPORT_OUT = RUN_DIR / "test_classification_report.txt"
CM_OUT = RUN_DIR / "test_confusion_matrix.jpg"


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = correct / total
    denom = 1 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def build_report(cm: np.ndarray, class_names: list[str]) -> str:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)

    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)

    width = max(len(c) for c in class_names) + 2
    lines = [f"{'Cultivar':<{width}} {'Precision':>9} {'Recall':>9} {'F1-Score':>9} {'Support':>9}"]
    lines.append("-" * (width + 40))

    for i, name in enumerate(class_names):
        lines.append(f"{name:<{width}} {precision[i]:>9.4f} {recall[i]:>9.4f} {f1[i]:>9.4f} {int(support[i]):>9d}")

    total = int(support.sum())
    macro_p, macro_r, macro_f1 = precision.mean(), recall.mean(), f1.mean()
    weighted_p = np.average(precision, weights=support)
    weighted_r = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)

    lines.append("-" * (width + 40))
    lines.append(f"{'Macro Avg':<{width}} {macro_p:>9.4f} {macro_r:>9.4f} {macro_f1:>9.4f} {total:>9d}")
    lines.append(f"{'Weighted Avg':<{width}} {weighted_p:>9.4f} {weighted_r:>9.4f} {weighted_f1:>9.4f} {total:>9d}")
    return "\n".join(lines)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], acc: float):
    fig, ax = plt.subplots(figsize=(13, 11), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(f"CapsiLeaf 18-Class Confusion Matrix ({RUN_NAME} | Test Acc: {acc * 100:.2f}%)", pad=12)
    ax.set_xlabel("Predicted Cultivar")
    ax.set_ylabel("True Cultivar")

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(CM_OUT, dpi=300)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_ds = datasets.ImageFolder(TEST_DIR, transform=transform)
    assert test_ds.classes == class_names, "Test folders do not match class_names.json!"
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)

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

    report = build_report(cm, class_names)
    summary = (
        f"Run: {RUN_NAME}\n"
        f"Blind Test Accuracy: {acc * 100:.2f}% ({correct}/{total})\n"
        f"95% Wilson CI: [{ci_low * 100:.2f}%, {ci_high * 100:.2f}%]\n\n"
        f"{report}\n"
    )

    mistakes = [
        (cm[i, j], class_names[i], class_names[j])
        for i in range(num_classes)
        for j in range(num_classes)
        if i != j and cm[i, j] > 0
    ]
    mistakes.sort(reverse=True)

    summary += "\nTop Misclassifications (True -> Predicted):\n"
    for count, true_cls, pred_cls in mistakes[:10]:
        summary += f"  - {true_cls} -> {pred_cls}: {count}\n"

    print(summary)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write(summary)

    save_confusion_matrix(cm, class_names, acc)
    print(f"✅ Saved report and confusion matrix inside: {RUN_DIR}")


if __name__ == "__main__":
    main()