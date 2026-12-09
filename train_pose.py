"""在双域手部数据上微调 YOLO11m-pose，支持梯度反转与训练集难例挖掘。"""

import argparse
import copy
import csv
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8PoseLoss

from grl_module import DomainClassifier, GradientReversalLayer, get_lambda
from training_data import PoseDataset, load_samples, predict_joints


LOSS_GAINS = {"box": 7.5, "cls": 0.5, "dfl": 1.5, "pose": 12.0, "kobj": 1.0}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bare", required=True, type=Path, help="裸手数据集根目录")
    parser.add_argument("--glove", required=True, type=Path, nargs="+", help="一个或多个手套数据集根目录")
    parser.add_argument("--init", required=True, type=Path, help="已有的 21 点 YOLO11m-pose 权重")
    parser.add_argument("--output", type=Path, default=Path("runs/pose"))
    parser.add_argument("--grl-w", type=float, default=10.0)
    parser.add_argument("--hard-fraction", type=float, default=1.0, help="难例阶段保留的样本比例")
    parser.add_argument("--hard-warmup", type=int, default=3, help="使用全量样本的轮数")
    parser.add_argument("--equal-hard-steps", action="store_true",
                        help="难例阶段有放回采样，使每轮优化步数与全量训练一致")
    parser.add_argument("--pred-conf", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda:0", help="PyTorch 设备，例如 cpu 或 cuda:0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.glove = tuple(dict.fromkeys(root.resolve() for root in args.glove))
    if not args.init.is_file() or args.bare.resolve() in args.glove:
        parser.error("请提供本地初始权重及两个不同的域目录")
    if not 0 < args.hard_fraction <= 1 or args.hard_warmup < 0:
        parser.error("难例保留比例须在 (0, 1] 内，预热轮数须为非负整数")
    if not math.isfinite(args.grl_w) or args.grl_w < 0 or not 0 < args.lr < math.inf:
        parser.error("请提供有效的域损失权重及学习率")
    if args.epochs < 1 or args.batch < 2 or args.imgsz < 64 or args.imgsz % 32:
        parser.error("轮数须为正，批量至少为 2，图像尺寸须为不小于 64 的 32 倍数")
    if args.workers < 0 or not 0 < args.pred_conf <= 1:
        parser.error("请提供有效的加载进程数及检测置信度")
    return args


def select_hard_samples(args, samples):
    # 按域分别排序，避免难例阶段只剩下单一域。
    scored = {0: [], 1: []}
    predictions = predict_joints(
        YOLO(str(args.init)), samples, imgsz=args.imgsz, batch=args.batch,
        device=args.device, conf=args.pred_conf,
    )
    for sample, prediction in predictions:
        visible = sample.joints[:, 2] > 0
        if prediction is None:
            error = math.inf
        else:
            errors = prediction[visible, :2] - sample.joints[visible, :2]
            error = np.linalg.norm(errors, axis=1).mean()
        scored[sample.domain].append((error, sample))

    selected = []
    for ranked in scored.values():
        ranked.sort(key=lambda entry: entry[0], reverse=True)
        count = math.ceil(len(ranked) * args.hard_fraction)
        selected.extend(sample for _, sample in ranked[:count])
    return selected


def build_loader(args, samples, resample_to=None):
    dataset = PoseDataset(samples, args.imgsz)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if resample_to is not None:
        sampler = RandomSampler(dataset, replacement=True, num_samples=resample_to, generator=generator)
    return DataLoader(
        dataset, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
        generator=generator, num_workers=args.workers,
        pin_memory=torch.device(args.device).type == "cuda",
        drop_last=(resample_to or len(samples)) % args.batch == 1,
    )


def train_batch(args, model, classifier, grl, criterion, optimizer, feature, batch, step, total_steps):
    images, boxes, joints, domains = (item.to(args.device, non_blocking=True) for item in batch)
    images = images.float().div_(255)
    size = len(images)
    targets = {
        "img": images,
        "batch_idx": torch.arange(size, device=images.device),
        "cls": torch.zeros((size, 1), device=images.device),
        "bboxes": boxes,
        "keypoints": joints,
    }
    optimizer.zero_grad(set_to_none=True)
    grl.set_lambda(get_lambda(step, total_steps, lambda_max=10.0))
    predictions = model(images)
    pose_terms, _ = criterion(predictions, targets)
    pose_loss = pose_terms.sum() / size
    pooled = feature.pop("value").float().mean((-1, -2))
    logits = classifier(grl(pooled))
    domain_loss = F.binary_cross_entropy_with_logits(logits, domains[:, None])
    loss = pose_loss + args.grl_w * domain_loss
    if not torch.isfinite(loss):
        raise RuntimeError("训练损失出现非有限值")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(classifier.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    correct = ((logits.detach() > 0).flatten() == (domains > 0.5)).float().mean()
    return torch.stack((pose_loss.detach(), domain_loss.detach(), correct)) * size


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    bare = load_samples(args.bare, "train", domain=0, skip_negatives=True)
    glove = [sample for root in args.glove for sample in load_samples(root, "train", domain=1, skip_negatives=True)]
    samples = bare + glove
    full = build_loader(args, samples)
    hard = full
    warmup = min(args.hard_warmup, args.epochs)
    if args.hard_fraction < 1 and warmup < args.epochs:
        selected = select_hard_samples(args, samples)
        hard = build_loader(args, selected, len(samples) if args.equal_hard_steps else None)
        print(f"难例阶段保留 {len(selected)}/{len(samples)} 张训练图像", flush=True)
    total_steps = warmup * len(full) + (args.epochs - warmup) * len(hard)

    model = YOLO(str(args.init)).model.to(args.device).float()
    if list(model.model[-1].kpt_shape) != [21, 3] or model.nc != 1:
        raise ValueError("初始模型须使用单类手部检测和 21 个三维标签字段 (x, y, v)")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(".dfl." not in name)
    settings = {**DEFAULT_CFG_DICT, **model.args, **LOSS_GAINS}
    model.args = SimpleNamespace(**settings)
    layer_index = 4
    feature = {}
    hook = model.model[layer_index].register_forward_hook(
        lambda _module, _inputs, output: feature.update(value=output)
    )
    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, args.imgsz, args.imgsz, device=args.device))
        channels = feature.pop("value").shape[1]
        classifier = DomainClassifier(channels, hidden_dim=128).to(args.device)
        optimizer = torch.optim.AdamW([
            {"params": model.parameters(), "lr": args.lr},
            {"params": classifier.parameters(), "lr": 10 * args.lr},
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=args.lr * 0.1
        )
        grl = GradientReversalLayer()
        model.train()
        criterion = v8PoseLoss(model)
        args.output.mkdir(parents=True, exist_ok=False)
        step = 0
        with (args.output / "training.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", "images", "pose_loss", "domain_loss", "domain_accuracy"])
            for epoch in range(args.epochs):
                loader = full if epoch < warmup else hard
                seen = 0
                totals = torch.zeros(3, device=args.device)
                for batch in loader:
                    totals += train_batch(
                        args, model, classifier, grl, criterion, optimizer, feature,
                        batch, step, total_steps,
                    )
                    scheduler.step()
                    step += 1
                    seen += len(batch[0])
                metrics = (totals / seen).tolist()
                writer.writerow([epoch + 1, seen, *metrics])
                stream.flush()
                print(f"第 {epoch + 1} 轮，姿态损失 {metrics[0]:.4f}，域损失 {metrics[1]:.4f}", flush=True)
    finally:
        hook.remove()

    del criterion
    exported = copy.deepcopy(model).cpu().half().eval()
    exported.args = settings
    torch.save(
        {"model": exported, "ema": None, "train_args": settings},
        args.output / "yolo_last.pt",
    )


if __name__ == "__main__":
    main()
