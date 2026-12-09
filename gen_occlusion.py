"""在同一测试图像的指定数量手指上生成可复核的矩形遮挡。"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training_data import load_samples, read_rgb


def generate(root, split, output, fingers=1, pad_ratio=0.6, seed=42):
    if not 1 <= fingers <= 5 or not np.isfinite(pad_ratio) or pad_ratio < 0:
        raise ValueError("遮挡手指数须在 1–5 之间，扩展比例须为非负数")
    root = root.resolve()
    samples = load_samples(root, split, skip_negatives=True)
    source = root / "images" / split
    image_dir, label_dir = output / "images" / split, output / "labels" / split
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    masks = {}
    for sample in samples:
        key = sample.image.relative_to(source).with_suffix("")
        if key.as_posix() in masks:
            raise ValueError(f"图像主文件名重复：{key}")
        image = read_rgb(sample.image)
        height, width = image.shape[:2]
        landmarks = sample.joints[:, :2] * [width, height]
        valid = sample.joints[:, 2] > 0
        chains = [np.arange(start, start + 4) for start in range(1, 21, 4)]
        chains = [chain[valid[chain]] for chain in chains if valid[chain].sum() >= 2]
        if not chains:
            continue
        covered = np.zeros(21, dtype=bool)
        selected = rng.choice(len(chains), min(fingers, len(chains)), replace=False)
        for index in selected:
            coordinates = landmarks[chains[index]]
            low, high = coordinates.min(0), coordinates.max(0)
            pad = np.maximum(high - low, 15.0) * pad_ratio
            x0, y0 = np.maximum(0, np.trunc(low - pad)).astype(int)
            x1, y1 = np.minimum([width - 1, height - 1], np.trunc(high + pad)).astype(
                int
            )
            image[y0 : y1 + 1, x0 : x1 + 1] = 0
            x, y = landmarks.T
            covered |= valid & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        joints = sample.joints.copy()
        joints[covered, 2] = 0
        img_path = image_dir / key.parent / (key.name + ".png")
        label_path = label_dir / key.parent / (key.name + ".txt")
        img_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError(f"写入图像失败：{img_path}")
        img_path.write_bytes(encoded.tobytes())
        values = [*sample.box, *joints.ravel()]
        label_path.write_text(
            "0 " + " ".join(f"{item:.8f}" for item in values) + "\n", encoding="utf-8"
        )
        masks[key.as_posix()] = np.flatnonzero(covered).tolist()
    if not masks:
        raise ValueError("没有可遮挡的有效手指链")
    (output / "occ_mask.json").write_text(json.dumps(masks, indent=2), encoding="utf-8")
    print(f"生成 {len(masks)} 张遮挡图，覆盖 {sum(map(len, masks.values()))} 个有效点")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fingers", type=int, default=1)
    parser.add_argument("--pad-ratio", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(
        args.data, args.split, args.output, args.fingers, args.pad_ratio, args.seed
    )


if __name__ == "__main__":
    main()
