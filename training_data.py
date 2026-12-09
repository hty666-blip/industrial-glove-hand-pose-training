"""训练样本的读取和姿态模型的批量预测。"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    box: np.ndarray
    joints: np.ndarray
    domain: int


def read_rgb(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像：{path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_samples(root, split, domain=0, *, allow_unlabeled_points=False,
                 skip_negatives=False, include_negatives=False):
    root = root.expanduser().resolve()
    images = root / "images" / split
    labels = root / "labels" / split
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"找不到对应的图像和标签目录：{images}、{labels}")

    samples = []
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = labels / image.relative_to(images).with_suffix(".txt")
        lines = label.read_text(encoding="utf-8-sig").splitlines()
        rows = [line.split() for line in lines if line.strip()]
        if image.name.startswith("neg_") or not rows:
            if include_negatives:
                samples.append(Sample(image, np.zeros(4,np.float32), np.zeros((21,3),np.float32), domain))
                continue
            if skip_negatives:
                continue
        if len(rows) != 1 or len(rows[0]) != 68:
            raise ValueError(f"要求每图一只手和 21 个关键点：{label}")
        try:
            values = np.asarray(rows[0], dtype=np.float32)
        except ValueError as error:
            raise ValueError(f"标签含非数字字段：{label}") from error
        box, joints = values[1:5], values[5:].reshape(21, 3)
        valid_box = ((box >= 0) & (box <= 1)).all() and (box[2:] > 0).all()
        valid_points = ((joints[:, :2] >= 0) & (joints[:, :2] <= 1)).all()
        valid_visibility = np.isin(joints[:, 2], [0, 1, 2]).all() and (
            allow_unlabeled_points or (joints[:, 2] > 0).any()
        )
        if values[0] != 0 or not (valid_box and valid_points and valid_visibility):
            raise ValueError(f"类别、归一化坐标或可见性无效：{label}")
        samples.append(Sample(image, box, joints, domain))
    if not samples:
        raise ValueError(f"找不到可训练样本：{images}")
    return samples


class PoseDataset(Dataset):
    def __init__(self, samples, imgsz):
        self.samples = samples
        self.imgsz = imgsz

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = cv2.imdecode(np.fromfile(sample.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像：{sample.image}")
        image = cv2.resize(image, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()
        return image, sample.box, sample.joints, np.float32(sample.domain)


def predict_joints(model, samples, *, imgsz, batch, device, conf):
    """逐图返回归一化坐标及关键点置信度。漏检时返回空值。"""
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        results = model.predict(
            [str(sample.image) for sample in chunk],
            imgsz=imgsz, batch=batch, device=device, conf=conf, verbose=False,
        )
        for sample, result in zip(chunk, results, strict=True):
            if result.keypoints is None or len(result.keypoints) == 0:
                yield sample, None
                continue
            index = int(result.boxes.conf.argmax().item())
            joints = result.keypoints.data[index].detach().cpu().numpy().copy()
            if joints.shape != (21, 3):
                raise ValueError("姿态模型须输出 21 个关键点及置信度")
            height, width = result.orig_shape
            joints[:, :2] /= (width, height)
            yield sample, joints
