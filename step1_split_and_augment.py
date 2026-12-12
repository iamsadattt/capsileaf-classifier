import json
import random
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT & DATASET PATHS
# ==========================================
BASE_DIR = Path(r"C:\Users\sadat\OneDrive\Desktop\Thesis_Defence")
RAW_DATA_DIR = BASE_DIR / "chilli"               # Your 18 raw cultivar folders
PREPARED_DIR = BASE_DIR / "prepared_dataset"     # Unaugmented train / val / test
SHOWCASE_DIR = BASE_DIR / "showcase_train"       # Per-augmentation subfolders (for inspection/paper)
TRAIN_READY_DIR = BASE_DIR / "train_ready"       # Flat folders per class (for PyTorch training)

SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
SEED = 42
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ==========================================
# 2. 10 CAMERA-REALISTIC AUGMENTATIONS
# ==========================================
def augment_image(img: np.ndarray) -> dict[str, np.ndarray]:
    """Applies 10 geometric and photometric OpenCV augmentations."""
    h, w = img.shape[:2]
    augs = {}

    # 1. Horizontal Flip
    augs["flipped_horizontal"] = cv2.flip(img, 1)

    # 2. Vertical Flip
    augs["flipped_vertical"] = cv2.flip(img, 0)

    # 3. Rotation (45 deg, reflected border to avoid black corners)
    center = (w // 2, h // 2)
    M_rot = cv2.getRotationMatrix2D(center, 45, 1.0)
    augs["rotated"] = cv2.warpAffine(img, M_rot, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 4. Center Crop (80% retained, resized back)
    crop_h, crop_w = int(h * 0.8), int(w * 0.8)
    start_y, start_x = (h - crop_h) // 2, (w - crop_w) // 2
    cropped = img[start_y:start_y + crop_h, start_x:start_x + crop_w]
    augs["cropped"] = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Translation (+50, +50 px, reflected border)
    M_trans = np.float32([[1, 0, 50], [0, 1, 50]])
    augs["translated"] = cv2.warpAffine(img, M_trans, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 6. Brightness Adjusted (beta = +30)
    augs["brightness_adjusted"] = cv2.convertScaleAbs(img, alpha=1.0, beta=30)

    # 7. Contrast Adjusted (alpha = 1.5)
    augs["contrast_adjusted"] = cv2.convertScaleAbs(img, alpha=1.5, beta=0)

    # 8. HSV Color Jitter (S and V shifted by [-30, +30], Hue unchanged)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 1] += np.random.randint(-30, 31)
    hsv[:, :, 2] += np.random.randint(-30, 31)
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    augs["jittered"] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 9. Gaussian Noise (sigma = 25)
    noise = np.random.normal(0, 25, img.shape).astype(np.float32)
    noisy_img = cv2.add(img.astype(np.float32), noise)
    augs["gaussian_noise"] = np.clip(noisy_img, 0, 255).astype(np.uint8)

    # 10. Unsharp Mask (lambda = 0.5)
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    augs["unsharp_mask"] = cv2.addWeighted(img, 1.5, blur, -0.5, 0)

    return augs


# ==========================================
# 3. EXECUTION PIPELINE
# ==========================================
def main():
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {RAW_DATA_DIR}")

    random.seed(SEED)
    np.random.seed(SEED)

    # Clean previous outputs so re-runs never mix old/new files
    for d in [PREPARED_DIR, SHOWCASE_DIR, TRAIN_READY_DIR]:
        if d.exists():
            shutil.rmtree(d)

    classes = sorted([d.name for d in RAW_DATA_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(classes)} classes in {RAW_DATA_DIR}\n")

    # Save exact class order (matches PyTorch ImageFolder alphabetical sorting)
    with open(BASE_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    summary_rows = []

    for cls in classes:
        cls_dir = RAW_DATA_DIR / cls
        images = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in VALID_EXTS])
        random.shuffle(images)

        n = len(images)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        # Step A: Copy raw images into zero-leakage train / val / test folders
        for split_name, imgs in splits.items():
            out_dir = PREPARED_DIR / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for img_path in imgs:
                shutil.copy2(img_path, out_dir / img_path.name)

        # Step B & C: Augment train split into subfolders + flatten into train_ready
        flat_cls_dir = TRAIN_READY_DIR / cls
        flat_cls_dir.mkdir(parents=True, exist_ok=True)

        orig_showcase_dir = SHOWCASE_DIR / cls / "original"
        orig_showcase_dir.mkdir(parents=True, exist_ok=True)

        orig_saved = 0
        aug_saved = 0

        for img_path in splits["train"]:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"⚠️ Skipping unreadable file: {img_path}")
                continue

            # Save original with prefix style: original_<filename>
            orig_name = f"original_{img_path.name}"
            cv2.imwrite(str(orig_showcase_dir / orig_name), img)
            cv2.imwrite(str(flat_cls_dir / orig_name), img)
            orig_saved += 1

            # Save each augmentation with prefix style: <aug_name>_<filename>
            for aug_name, aug_img in augment_image(img).items():
                aug_sub_dir = SHOWCASE_DIR / cls / aug_name
                aug_sub_dir.mkdir(parents=True, exist_ok=True)

                aug_filename = f"{aug_name}_{img_path.name}"
                cv2.imwrite(str(aug_sub_dir / aug_filename), aug_img)
                cv2.imwrite(str(flat_cls_dir / aug_filename), aug_img)
                aug_saved += 1

        train_total = orig_saved + aug_saved
        summary_rows.append({
            "Class": cls,
            "Raw_Total": n,
            "Train_Raw": orig_saved,
            "Train_Augmented_Total": train_total,
            "Val": len(splits["val"]),
            "Test": len(splits["test"]),
        })
        print(
            f"✓ {cls:30s} | Raw: {n:3d} | Train: {orig_saved:2d} -> {train_total:4d} "
            f"| Val: {len(splits['val']):2d} | Test: {len(splits['test']):2d}"
        )

    df = pd.DataFrame(summary_rows)
    df.to_csv(BASE_DIR / "dataset_summary_18class.csv", index=False)

    print("\n✅ Step 1 Complete!")
    print(
        f"   Raw Total: {df['Raw_Total'].sum()} | "
        f"Train (11x): {df['Train_Augmented_Total'].sum()} | "
        f"Val: {df['Val'].sum()} | Test: {df['Test'].sum()}"
    )
    print(f"   Outputs saved inside: {BASE_DIR}")


if __name__ == "__main__":
    main()