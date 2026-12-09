"""用 Ultralytics 训练 21 点手部姿态基线。"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="YOLO 数据集 YAML")
    parser.add_argument("--model", default="yolo11m-pose.yaml", help="模型 YAML 或本地初始化权重")
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = yaml.safe_load(args.data.read_text(encoding="utf-8-sig"))
    if config.get("kpt_shape") != [21, 3]:
        parser.error("数据配置必须指定 kpt_shape: [21, 3]")
    if config.get("download"):
        parser.error("请先准备本地数据，移除 YAML 的 download 字段")
    model = YOLO(args.model, task="pose")
    model.train(
        data=str(args.data.resolve()), imgsz=args.imgsz, batch=args.batch,
        epochs=args.epochs, device=args.device, workers=args.workers,
        seed=args.seed, fliplr=0.0, project=str(args.output.resolve().parent),
        name=args.output.name, plots=False,
    )


if __name__ == "__main__":
    main()
