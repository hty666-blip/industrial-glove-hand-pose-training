"""移植对比表中的两阶段 MobileNetV3-L 和 MobileViT-S 手部模型。"""

import argparse
import csv
from pathlib import Path

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

from pose_metrics import xyxy
from training_data import load_samples, read_rgb


NUM_KEYPOINTS = 21
DETECT_IMG_SIZE = REGRESS_IMG_SIZE = 256
BBOX_SCALE = 1.3


def get_detect_transform(train: bool):
    if train:
        return A.Compose(
            [
                A.LongestMaxSize(DETECT_IMG_SIZE),
                A.PadIfNeeded(
                    DETECT_IMG_SIZE,
                    DETECT_IMG_SIZE,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=(114, 114, 114),
                ),
                A.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=0.8
                ),
                A.GaussNoise(p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )
    else:
        return A.Compose(
            [
                A.LongestMaxSize(DETECT_IMG_SIZE),
                A.PadIfNeeded(
                    DETECT_IMG_SIZE,
                    DETECT_IMG_SIZE,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=(114, 114, 114),
                ),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )


def get_regress_transform(train: bool):
    if train:
        return A.Compose(
            [
                A.Resize(REGRESS_IMG_SIZE, REGRESS_IMG_SIZE),
                A.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=0.8
                ),
                A.GaussNoise(p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )
    else:
        return A.Compose(
            [
                A.Resize(REGRESS_IMG_SIZE, REGRESS_IMG_SIZE),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )


def crop_hand(img, bbox, scale=BBOX_SCALE):
    H, W = img.shape[:2]
    cx, cy, bw, bh = bbox
    bw_ = min(bw * scale, 1.0)
    bh_ = min(bh * scale, 1.0)
    x1 = max(0.0, cx - bw_ / 2)
    y1 = max(0.0, cy - bh_ / 2)
    x2 = min(1.0, cx + bw_ / 2)
    y2 = min(1.0, cy + bh_ / 2)
    px1, py1 = int(x1 * W), int(y1 * H)
    px2, py2 = int(x2 * W), int(y2 * H)
    px2 = max(px2, px1 + 1)
    py2 = max(py2, py1 + 1)
    return img[py1:py2, px1:px2], (x1, y1, x2, y2)


class MobileNetV3Detector(nn.Module):
    """
    手掌检测器。
    输入：(B, 3, 256, 256)
    输出：(B, 5) [cx, cy, bw, bh, conf_logit]，cx/cy/bw/bh已sigmoid
    """

    def __init__(self, backbone="large", pretrained=True):
        super().__init__()

        if backbone == "large":
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v3_large(weights=weights)
            feat_dim = 960  # MobileNetV3-Large 最后一层特征维度
        else:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v3_small(weights=weights)
            feat_dim = 576  # MobileNetV3-Small 最后一层特征维度

        # 只取features部分（去掉classifier）
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(128, 5),  # cx, cy, bw, bh, conf_logit
        )

        tag = "ImageNet预训练" if pretrained else "随机初始化"
        print(f"[模型] MobileNetV3-{backbone} 检测器 ({tag})")

    def forward(self, x):
        feats = self.features(x)  # (B, C, H', W')
        pooled = self.pool(feats)  # (B, C, 1, 1)
        out = self.head(pooled)  # (B, 5)
        box = torch.sigmoid(out[:, :4])
        conf = out[:, 4:5]
        return torch.cat([box, conf], dim=1)


class MobileNetV3Regressor(nn.Module):
    """
    关键点回归器。
    输入：(B, 3, 256, 256) 裁切后的手部图像
    输出：(B, 21, 3) [x, y, conf_logit]，xy已sigmoid
    """

    def __init__(self, backbone="large", pretrained=True):
        super().__init__()

        if backbone == "large":
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v3_large(weights=weights)
            feat_dim = 960
        else:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v3_small(weights=weights)
            feat_dim = 576

        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 512),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(256, NUM_KEYPOINTS * 3),  # 21 × (x, y, conf_logit)
        )

        tag = "ImageNet预训练" if pretrained else "随机初始化"
        print(f"[模型] MobileNetV3-{backbone} 回归器 ({tag})")

    def forward(self, x):
        feats = self.features(x)
        pooled = self.pool(feats)
        out = self.head(pooled)  # (B, 63)
        out = out.view(-1, NUM_KEYPOINTS, 3)  # (B, 21, 3)
        xy = torch.sigmoid(out[:, :, :2])
        conf = out[:, :, 2:3]
        return torch.cat([xy, conf], dim=2)


class DetectLoss(nn.Module):
    def __init__(self, bbox_w=5.0, conf_w=1.0):
        super().__init__()
        self.bbox_w = bbox_w
        self.conf_w = conf_w
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, bbox_target, conf_target):
        pos_mask = conf_target[:, 0] > 0.5
        if pos_mask.sum() > 0:
            loss_bbox = self.mse(pred[pos_mask, :4], bbox_target[pos_mask])
        else:
            loss_bbox = torch.tensor(0.0, device=pred.device)
        loss_conf = self.bce(pred[:, 4:5], conf_target)
        loss = self.bbox_w * loss_bbox + self.conf_w * loss_conf
        return loss, loss_bbox.item(), loss_conf.item()


class KeypointLoss(nn.Module):
    def __init__(self, xy_w=10.0, conf_w=1.0):
        super().__init__()
        self.xy_w = xy_w
        self.conf_w = conf_w
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, kpts_target):
        xy_pred = pred[:, :, :2]
        xy_true = kpts_target[:, :, :2]
        vis = kpts_target[:, :, 2]
        vis_mask = (vis > 0).float().unsqueeze(-1)
        n_visible = vis_mask.sum().clamp(min=1)
        loss_xy = (torch.abs(xy_pred - xy_true) * vis_mask).sum() / n_visible
        conf_true = (vis / 2.0).clamp(0, 1).unsqueeze(-1)
        loss_conf = self.bce(pred[:, :, 2:3], conf_true)
        loss = self.xy_w * loss_xy + self.conf_w * loss_conf
        return loss, loss_xy.item(), loss_conf.item()


class MobileViTHand(nn.Module):
    def __init__(self, stage, pretrained=False):
        super().__init__()
        from transformers import MobileViTConfig, MobileViTModel

        self.stage = stage
        if stage == "detect":
            name = "apple/mobilevit-xx-small"
            cfg = MobileViTConfig(
                neck_hidden_sizes=(16, 16, 24, 48, 64, 80, 320),
                hidden_sizes=(64, 80, 96),
                expand_ratio=2.0,
            )
            channels = 320
            head = [
                nn.Linear(channels, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, 5),
            ]
        else:
            name = "apple/mobilevit-small"
            cfg = MobileViTConfig()
            channels = 640
            head = [
                nn.Linear(channels, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, 63),
            ]
        self.backbone = (
            MobileViTModel.from_pretrained(name) if pretrained else MobileViTModel(cfg)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), *head)

    def forward(self, image):
        features = self.backbone(image).last_hidden_state
        output = self.head(self.pool(features))
        if self.stage == "detect":
            return torch.cat((output[:, :4].sigmoid(), output[:, 4:]), dim=1)
        output = output.reshape(-1, 21, 3)
        return torch.cat((output[:, :, :2].sigmoid(), output[:, :, 2:]), dim=-1)


def build(name, stage, pretrained=False):
    if name == "MobileViT-S":
        return MobileViTHand(stage, pretrained)
    if name == "MobileNetV3-L":
        arch = MobileNetV3Detector if stage == "detect" else MobileNetV3Regressor
        return arch(pretrained=pretrained)
    raise ValueError(f"未知移动端基线：{name}")


@torch.inference_mode()
def predict(name, path, samples, device, batch, conf):
    outputs = []
    for stage in ("detect", "keypoint"):
        model = build(name, stage).to(device).eval()
        model.load_state_dict(
            torch.load(path / stage / "best.pt", weights_only=True, map_location="cpu")
        )
        outputs.append(model)
    detector, regressor = outputs
    detect_tf, regress_tf = get_detect_transform(False), get_regress_transform(False)
    result = {
        "xy": np.full((len(samples), 21, 2), np.nan, np.float32),
        "box": np.full((len(samples), 4), np.nan, np.float32),
        "conf": np.full((len(samples), 21), np.nan, np.float32),
        "size": np.zeros((len(samples), 2), np.int32),
    }
    for start in range(0, len(samples), batch):
        frames = [read_rgb(item.label.image) for item in samples[start : start + batch]]
        inputs = torch.stack([detect_tf(image=frame)["image"] for frame in frames]).to(
            device
        )
        boxes = detector(inputs)
        scores = boxes[:, 4].sigmoid().cpu().numpy()
        boxes = boxes[:, :4].cpu().numpy()
        indices, crops, origins, sizes = [], [], [], []
        for i, (frame, box, score) in enumerate(
            zip(frames, boxes, scores, strict=True), start
        ):
            height, width = frame.shape[:2]
            result["size"][i] = [width, height]
            if score < conf:
                continue
            crop, bounds = crop_hand(frame, box)
            indices.append(i)
            crops.append(regress_tf(image=crop)["image"])
            origins.append((int(bounds[0] * width), int(bounds[1] * height)))
            sizes.append(crop.shape[:2][::-1])
            result["box"][i] = xyxy(box, width, height)
        if indices:
            joints = regressor(torch.stack(crops).to(device)).cpu().numpy()
            result["xy"][indices] = (
                joints[:, :, :2] * np.asarray(sizes)[:, None, :]
                + np.asarray(origins)[:, None, :]
            )
            result["conf"][indices] = (
                torch.from_numpy(joints[:, :, 2]).sigmoid().numpy()
            )
    return result


class MobileTrainingData(Dataset):
    def __init__(self, samples, stage, train):
        self.samples = samples
        self.stage = stage
        self.transform = (
            get_detect_transform(train)
            if stage == "detect"
            else get_regress_transform(train)
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        sample = self.samples[i]
        image = read_rgb(sample.image)
        if self.stage == "detect":
            return (
                self.transform(image=image)["image"],
                sample.box,
                np.array([sample.box[2] > 0], np.float32),
            )
        height, width = image.shape[:2]
        crop, bounds = crop_hand(image, sample.box)
        joints = sample.joints.copy()
        origin = [int(bounds[0] * width), int(bounds[1] * height)]
        joints[:, :2] = (joints[:, :2] * [width, height] - origin) / crop.shape[:2][
            ::-1
        ]
        joints[np.any((joints[:, :2] < 0) | (joints[:, :2] >= 1), axis=1), 2] = 0
        return self.transform(image=crop)["image"], joints


def train_stage(args, stage, train, val):
    def make_loader(samples, shuffle):
        data = MobileTrainingData(samples, stage, shuffle)
        return DataLoader(
            data,
            batch_size=args.batch,
            shuffle=shuffle,
            num_workers=args.workers,
            drop_last=shuffle and len(data) % args.batch == 1 and len(data) > 1,
        )

    train_loader, val_loader = make_loader(train, True), make_loader(val, False)
    model = build(args.model, stage, args.pretrained).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = DetectLoss() if stage == "detect" else KeypointLoss()
    output = args.output / stage
    output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        for epoch in range(1, args.epochs + 1):
            stats = []
            for loader, updating in ((train_loader, True), (val_loader, False)):
                model.train(updating)
                total, seen = 0.0, 0
                with torch.set_grad_enabled(updating):
                    for images, *targets in loader:
                        output_tensor = model(images.to(args.device))
                        loss, *_ = loss_fn(
                            output_tensor, *(t.to(args.device) for t in targets)
                        )
                        if updating:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            optimizer.step()
                        total += float(loss.detach()) * len(images)
                        seen += len(images)
                stats.append(total / seen)
            scheduler.step()
            writer.writerow([epoch, *stats])
            stream.flush()
            if stats[1] < best:
                best = stats[1]
                torch.save(model.state_dict(), output / "best.pt")
            print(
                f"{stage} 第 {epoch} 轮：训练损失 {stats[0]:.4f}，验证损失 {stats[1]:.4f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["MobileNetV3-L", "MobileViT-S"]
    )
    parser.add_argument("--data", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--stage", choices=["both", "detect", "keypoint"], default="both"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--pretrained", action="store_true", help="使用公开分类预训练权重"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2 or args.lr <= 0 or args.workers < 0:
        parser.error("轮数、批量、学习率或线程数无效")
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    stages = ("detect", "keypoint") if args.stage == "both" else (args.stage,)
    if any((args.output / stage).exists() for stage in stages):
        parser.error("所选阶段的输出目录已存在")
    for stage in stages:
        data = [
            [
                sample
                for folder in args.data
                for sample in load_samples(
                    folder,
                    split,
                    include_negatives=(stage == "detect"),
                    skip_negatives=True,
                )
            ]
            for split in ("train", "val")
        ]
        if len(data[0]) < 2:
            parser.error("训练至少需要两张图像")
        train_stage(args, stage, *data)


if __name__ == "__main__":
    main()
