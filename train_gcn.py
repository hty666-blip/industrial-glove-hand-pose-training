"""训练手部骨骼 GCN，支持单指链掩码预训练和姿态误差微调。"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from ultralytics import YOLO

from gcn_module import FINGER_CHAINS, HandGCN, load_gcn_state
from training_data import load_samples, predict_joints


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, nargs="+", help="一个或多个数据集根目录")
    parser.add_argument("--mode", choices=["mask", "prediction"], default="mask")
    parser.add_argument("--pose", type=Path, help="误差训练所需的 21 点 YOLO 姿态权重")
    parser.add_argument("--init", type=Path, help="可选的 GCN 初始权重")
    parser.add_argument("--output", type=Path, default=Path("runs/gcn"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pred-batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--gate", type=float, default=0.1, help="验证时只精化低于此置信度的预测点")
    parser.add_argument("--delta-scale", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "prediction" and (args.pose is None or not args.pose.is_file()):
        parser.error("prediction 模式须提供本地 21 点 YOLO 姿态权重")
    if args.epochs < 1 or args.batch < 1 or args.pred_batch < 1 or args.imgsz < 32:
        parser.error("请提供有效的轮数、批量和输入尺寸")
    if not 0 < args.det_conf <= 1 or not 0 < args.gate <= 1:
        parser.error("置信度阈值须在 (0, 1] 内")
    if not 0 < args.delta_scale <= 1 or not 0 < args.lr < float("inf"):
        parser.error("请提供有效的偏移幅度和学习率")
    return args


def masked_examples(samples, rng):
    """以同一手掌中的标注点构造受损输入，候选链必须包含有效坐标。"""
    for sample in samples:
        available = [chain for chain in FINGER_CHAINS.values() if (sample.joints[chain, 2] > 0).any()]
        if not available:
            continue
        chain = available[int(rng.integers(len(available)))]
        joints = sample.joints.copy()
        valid = joints[:, 2] > 0
        joints[~valid, :2] = sample.box[:2]
        joints[:, 2] = valid
        joints[chain, :2] = sample.box[:2]
        joints[chain, 2] = 0
        supervise = np.zeros(21, dtype=bool)
        supervise[chain] = valid[chain]
        yield joints, sample.joints[:, :2], supervise


def error_examples(args, model, samples):
    for sample, joints in predict_joints(
        model, samples, imgsz=args.imgsz, batch=args.pred_batch,
        device=args.device, conf=args.det_conf,
    ):
        if joints is None:
            continue
        yield joints, sample.joints[:, :2], sample.joints[:, 2] > 0


def make_loader(examples, batch, training, seed):
    rows = list(examples)
    if not rows:
        raise ValueError("当前数据划分没有可用样本，请检查标注及姿态模型的检测结果")
    inputs, targets, masks = (torch.from_numpy(np.stack(field)) for field in zip(*rows))
    return DataLoader(
        TensorDataset(inputs, targets, masks),
        batch_size=batch, shuffle=training, generator=torch.Generator().manual_seed(seed),
    )


def run_epoch(args, model, loader, optimizer=None):
    model.train(optimizer is not None)
    total_error = 0.0
    total_points = 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets, valid in loader:
            inputs, targets, valid = (item.to(args.device) for item in (inputs, targets, valid))
            coarse, conf = inputs[..., :2], inputs[..., 2:]
            refined, _ = model(coarse, conf)
            if optimizer is None and args.mode == "prediction":
                refined = torch.where(conf < args.gate, refined, coarse)
            loss = F.smooth_l1_loss(refined[valid], targets[valid], reduction="sum")
            points = int(valid.sum().item())
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss / (2 * points)).backward()
                optimizer.step()
            total_error += loss.item()
            total_points += points
    return total_error / (2 * total_points)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    roots = tuple(dict.fromkeys(root.resolve() for root in args.data))
    train_samples = [sample for root in roots for sample in load_samples(root, "train", skip_negatives=True)]
    val_samples = [sample for root in roots for sample in load_samples(root, "val", skip_negatives=True)]
    if args.mode == "prediction":
        pose = YOLO(str(args.pose))
        train_rows = list(error_examples(args, pose, train_samples))
        val_rows = list(error_examples(args, pose, val_samples))
        print(f"姿态检测成功：训练 {len(train_rows)}/{len(train_samples)}，"
              f"验证 {len(val_rows)}/{len(val_samples)}", flush=True)
        del pose
    else:
        train_rows = masked_examples(train_samples, np.random.default_rng(args.seed))
        val_rows = masked_examples(val_samples, np.random.default_rng(args.seed + 1))

    train_loader = make_loader(train_rows, args.batch, True, args.seed)
    val_loader = make_loader(val_rows, args.batch, False, args.seed)
    model = HandGCN(delta_scale=args.delta_scale).to(args.device)
    if args.init is not None:
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        load_gcn_state(model, state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    with (args.output / "training.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_smooth_l1", "val_smooth_l1"])
        for epoch in range(1, args.epochs + 1):
            train_loss = run_epoch(args, model, train_loader, optimizer)
            val_loss = run_epoch(args, model, val_loader)
            if not np.isfinite([train_loss, val_loss]).all():
                raise RuntimeError("训练或验证损失出现非有限值")
            if val_loss < best:
                best = val_loss
                torch.save({"model": model.state_dict(), "delta_scale": args.delta_scale, "gate": args.gate},
                           args.output / "gcn_best.pt")
            writer.writerow([epoch, train_loss, val_loss])
            stream.flush()
            print(f"第 {epoch} 轮，训练损失 {train_loss:.6f}，验证损失 {val_loss:.6f}", flush=True)


if __name__ == "__main__":
    main()
