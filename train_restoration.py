"""Fit a Random Forest to expected SSIM gain for Wiener candidates."""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from skimage.metrics import structural_similarity as ssim

from modules.ranking import MODEL, N, candidates, crop_origin

ROOT = Path(__file__).resolve().parent / "dataset"
KINDS = ("gaussian_blur", "motion_blur")


def split():
    names = sorted(p.name for p in (ROOT / "sharp").glob("*.png"))
    if len(names) < 2:
        raise ValueError("Need at least two paired source images")
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train, test = next(splitter.split(names, groups=names))
    return [names[i] for i in train], [names[i] for i in test]


def read(kind, name):
    path = ROOT / kind / name
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def train():
    train_names, test_names = split()
    rows, gains = [], []
    for name in train_names:
        sharp = cv2.cvtColor(read("sharp", name), cv2.COLOR_RGB2GRAY)
        for kind in KINDS:
            blurred = cv2.cvtColor(read(kind, name), cv2.COLOR_RGB2GRAY)
            if sharp.shape != blurred.shape or min(sharp.shape) < N:
                raise ValueError(f"Expected aligned pairs at least {N}px: {name}")
            y, x = crop_origin(blurred)
            target = sharp[y:y+N, x:x+N]
            patch = blurred[y:y+N, x:x+N]
            before = ssim(target, patch)
            for _, features, restored in candidates(patch, kind):
                rows.append(features)
                gains.append(ssim(target, restored) - before)
    forest = RandomForestRegressor(n_estimators=48, max_depth=8,
                                   min_samples_leaf=5, random_state=42)
    forest.fit(rows, gains)
    save_forest(forest, MODEL)
    train_noise(train_names)
    print(f"Trained on {len(train_names)} sources, {len(rows)} candidates. "
          f"Held out {len(test_names)} sources.")


def save_forest(forest, path):
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        trees.append([[round(float(t.value[i,0,0]), 8)] if t.children_left[i] < 0
                      else [int(t.feature[i]), float(t.threshold[i]),
                            int(t.children_left[i]), int(t.children_right[i])]
                      for i in range(t.node_count)])
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(trees, separators=(",", ":")), encoding="utf8")


def train_noise(names):
    """Augment only training sources with fresh PSFs and sensor noise."""
    from modules import noise
    from modules.ranking import kernel_for, preview

    rng = np.random.default_rng(42)
    rows, levels = [], []
    for name in names:
        sharp = read("sharp", name)
        for i in range(12):
            params = {"kernel_size": int(rng.choice([5, 7, 9, 11, 15, 17, 21, 25, 27]))}
            if i % 2:
                params["angle"] = rng.uniform(0, 180)
            else:
                params["sigma"] = rng.uniform(1, 5)
            clean = cv2.filter2D(sharp, -1, kernel_for(params))
            level = float(rng.choice([0, 0, 0, .75, 1.5, 3, 6, 10]))
            noisy = clean + rng.normal(0, level, clean.shape)
            patch = preview(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))
            rows.append(noise.features(patch))
            levels.append(level)
    forest = RandomForestRegressor(n_estimators=24, max_depth=6,
                                   min_samples_leaf=4, random_state=42)
    save_forest(forest.fit(rows, levels), noise.MODEL)
    print(f"Trained noise estimator on {len(rows)} augmented examples.")


if __name__ == "__main__":
    train()
