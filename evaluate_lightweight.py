import argparse
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Keep feature extraction identical to the app's LightweightPredictor
# (64x64 resize, RGB means/stds, plus flattened 8x8 mini image)

def extract_features(image: Image.Image, target_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    if image.mode != 'RGB':
        image = image.convert('RGB')

    img = image.resize(target_size)
    img_array = np.array(img)

    features: List[float] = []
    # channel means
    features.extend(np.mean(img_array, axis=(0, 1)))
    # channel stds
    features.extend(np.std(img_array, axis=(0, 1)))
    # small flattened image
    small_img = image.resize((8, 8))
    features.extend(np.array(small_img).flatten())

    return np.array(features).reshape(1, -1)


def iter_images(root: Path):
    """Yield (image_path, class_name) for images in class-subfolders.
    Expects:
      root/
        Black_Sigatoka/
          *.jpg|*.png...
        Bract_Mosaic_Virus/
        ...
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = class_dir.name
        for p in class_dir.rglob('*'):
            if p.suffix.lower() in exts and p.is_file():
                yield p, label


def main():
    parser = argparse.ArgumentParser(description="Evaluate lightweight banana disease model on a labeled test set.")
    parser.add_argument("--data_dir", type=str, default="data/test",
                        help="Path to test data dir organized as class subfolders.")
    parser.add_argument("--model_path", type=str, default="lightweight_model.pkl",
                        help="Path to lightweight model pickle.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    assert data_dir.exists(), f"Test data directory not found: {data_dir}"

    # Load model
    with open(args.model_path, "rb") as f:
        model_data = pickle.load(f)
    model = model_data.get("model")
    scaler = model_data.get("scaler")
    class_names = model_data.get("class_names", [])

    assert model is not None, "Model not found in pickle (key 'model')."

    X_list: List[np.ndarray] = []
    y_true: List[str] = []
    bad_files = 0

    # Iterate dataset
    for img_path, label in iter_images(data_dir):
        try:
            with Image.open(img_path) as img:
                feats = extract_features(img)
                X_list.append(feats)
                y_true.append(label)
        except Exception:
            bad_files += 1
            continue

    if not X_list:
        raise RuntimeError("No images found to evaluate. Check your data_dir structure and file types.")

    X = np.vstack(X_list)

    # Optionally scale
    if scaler is not None:
        X = scaler.transform(X)

    # Predict
    y_pred_idx = model.predict(X)

    # Convert predicted indices to class strings if needed
    # If model predicts indices (e.g., via LabelEncoder), map using class_names
    if class_names and np.issubdtype(np.array(y_pred_idx).dtype, np.integer):
        y_pred = [class_names[int(i)] for i in y_pred_idx]
    else:
        # Model may already predict class strings
        y_pred = [str(i) for i in y_pred_idx]

    # Compute metrics
    acc = accuracy_score(y_true, y_pred)
    labels_in_data = sorted({*y_true, *y_pred})

    print("================ Evaluation Results ===============")
    print(f"Data dir: {data_dir}")
    print(f"Total images: {len(y_true)}  |  Failed to read: {bad_files}")
    print(f"Classes seen in data: {labels_in_data}")
    print(f"Overall accuracy: {acc * 100:.2f}%")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=labels_in_data, digits=4, zero_division=0))

    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=labels_in_data))

    # Per-class accuracy
    print("\nPer-class accuracy:")
    from collections import defaultdict
    totals = defaultdict(int)
    corrects = defaultdict(int)
    for yt, yp in zip(y_true, y_pred):
        totals[yt] += 1
        if yt == yp:
            corrects[yt] += 1
    for cls in labels_in_data:
        t = totals.get(cls, 0)
        c = corrects.get(cls, 0)
        pct = (c / t * 100) if t else 0.0
        print(f"  {cls:20s}: {pct:6.2f}%  (n={t})")


if __name__ == "__main__":
    main()
