"""用同一手框裁剪协议训练与评估 HRNet-W32 和 RTMPose-S。"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hand_pose_baseline_models import (
    build_model,
    decode,
    heatmap_loss,
    load_backbone,
    simcc_loss,
)
from pose_metrics import xyxy
from training_data import load_samples, read_rgb


BBOX_SCALE = 1.3
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def square_crop(image, box, size):
    x0, y0, x1, y1 = map(float, box)
    side = max(x1 - x0, y1 - y0) * BBOX_SCALE
    if side < 2:
        raise ValueError(f"无效手框 {box}")
    offset = np.array([(x0 + x1 - side) / 2, (y0 + y1 - side) / 2], dtype=np.float32)
    transform = np.array(
        [
            [size / side, 0, -offset[0] * size / side],
            [0, size / side, -offset[1] * size / side],
        ],
        np.float32,
    )
    crop = cv2.warpAffine(
        image,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return crop, offset, side


class CroppedHands(Dataset):
    def __init__(self, samples, size):
        self.samples = samples
        self.size = size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = read_rgb(sample.image)
        height, width = image.shape[:2]
        crop, offset, side = square_crop(
            image, xyxy(sample.box, width, height), self.size
        )
        joints = sample.joints.copy()
        joints[:, :2] = (joints[:, :2] * [width, height] - offset) / side
        joints[np.any((joints[:, :2] < 0) | (joints[:, :2] >= 1), axis=1), 2] = 0
        return crop, joints


def normalize(images, device, augment=False):
    x = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor(PIXEL_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(PIXEL_STD).view(1, 3, 1, 1)
    if augment:
        x = (x * (torch.rand((len(x), 1, 1, 1), device=device) * 0.24 + 0.88)).clamp(
            0, 1
        )
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    correct, valid = 0, 0
    for images, targets in loader:
        targets = targets.to(device, non_blocking=True)
        prediction = decode(model(normalize(images, device)))
        scale = (targets[:, 0, :2] - targets[:, 9, :2]).norm(dim=-1)[:, None]
        mask = (
            (targets[..., 2] > 0) & (targets[:, 0, 2:3] > 0) & (targets[:, 9, 2:3] > 0)
        )
        correct += int(
            (mask & ((prediction - targets[..., :2]).norm(dim=-1) < 0.1 * scale)).sum()
        )
        valid += int(mask.sum())
    if not valid:
        raise ValueError("验证集没有可计算 PCK 的有效点")
    return 100 * correct / valid


def train_model(name, init, args, training, validation):
    torch.manual_seed(args.seed)
    use_cuda = torch.device(args.device).type == "cuda"
    model = build_model(name, args.image_size)
    if init is not None:
        load_backbone(model, init)
    model.to(args.device, memory_format=torch.channels_last)
    criterion = heatmap_loss if name == "HRNet-W32" else simcc_loss
    seed = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        training,
        batch_size=args.batch,
        shuffle=True,
        generator=seed,
        num_workers=0,
        pin_memory=use_cuda,
        drop_last=len(training) % args.batch == 1,
    )
    val_loader = DataLoader(
        validation, batch_size=args.batch, num_workers=0, pin_memory=use_cuda
    )
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2e-4},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs * len(train_loader), eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    path = args.output / f"{name}_best.pth"
    best = -1.0
    with (args.output / f"{name}_training.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["epoch", "steps", "train_loss", "val_crop_pck10_pct", "seconds"]
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            start = time.perf_counter()
            loss_total = 0.0
            for step, (images, target) in enumerate(train_loader, 1):
                x = normalize(images, args.device, augment=True)
                target = target.to(args.device, non_blocking=True)
                flip = torch.rand(len(x), device=args.device) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip((-1,)), x).contiguous(
                    memory_format=torch.channels_last
                )
                target[..., 0] = torch.where(
                    flip[:, None], 1 - target[..., 0], target[..., 0]
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    output = model(x)
                loss = criterion(output, target)
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(
                        f"{name} 出现非有限训练损失，epoch={epoch}, step={step}"
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                schedule.step()
                loss_total += float(loss.detach())
                if step == 1 or step % 40 == 0:
                    print(
                        f"[训练] {name} {epoch}/{args.epochs} 步 {step}/{len(train_loader)} "
                        f"loss={loss_total / step:.4f} 用时={time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
            pck = validate(model, val_loader, args.device)
            sec = time.perf_counter() - start
            writer.writerow(
                [epoch, len(train_loader), loss_total / len(train_loader), pck, sec]
            )
            stream.flush()
            if pck > best:
                best = pck
                torch.save(model.state_dict(), path)
            print(
                f"[验证] {name} epoch={epoch} PCK={pck:.2f}% 最佳={best:.2f}% {sec:.1f}s",
                flush=True,
            )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model, path, best


@torch.inference_mode()
def predict(name, path, samples, detections, device, batch, size):
    model = build_model(name, size).to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    result = {
        "xy": np.full_like(detections["xy"], np.nan),
        "conf": np.full_like(detections["conf"], np.nan),
        "box": detections["box"].copy(),
        "size": detections["size"].copy(),
    }
    indices = np.flatnonzero(np.isfinite(result["box"]).all(axis=1))
    for start in range(0, len(indices), batch):
        selected = indices[start : start + batch]
        crops, offsets, sides = [], [], []
        for index in selected:
            image = read_rgb(samples[index].label.image)
            crop, offset, side = square_crop(image, result["box"][index], size)
            crops.append(crop)
            offsets.append(offset)
            sides.append(side)
        prediction = (
            decode(model(normalize(torch.from_numpy(np.stack(crops)), device)))
            .cpu()
            .numpy()
        )
        result["xy"][selected] = (
            prediction * np.asarray(sides)[:, None, None]
            + np.stack(offsets)[:, None, :]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["HRNet-W32", "RTMPose-S"])
    parser.add_argument("--data", required=True, type=Path, nargs="+")
    parser.add_argument("--init", type=Path, help="可选的本地主干初始化权重")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数（默认 100）")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch < 2
        or args.image_size < 64
        or args.image_size % 32
    ):
        parser.error("请提供有效的轮数、批量和 32 倍数的输入大小")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    roots = list(dict.fromkeys(path.resolve() for path in args.data))
    datasets = [
        CroppedHands(
            [
                sample
                for root in roots
                for sample in load_samples(root, split, skip_negatives=True)
            ],
            args.image_size,
        )
        for split in ("train", "val")
    ]
    if len(datasets[0]) < 2:
        parser.error("训练至少需要两张图像")
    args.output.mkdir(parents=True, exist_ok=False)
    train_model(args.model, args.init, args, *datasets)


if __name__ == "__main__":
    main()
