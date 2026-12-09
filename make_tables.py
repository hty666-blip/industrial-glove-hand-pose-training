"""从评估日志提取论文表格使用的实测数据。"""

import argparse
import csv
from pathlib import Path

from eval_pose import write_csv


ABLATION = [
    "YOLO11m-pose",
    "YOLO11m-pose+GCN",
    "OHEM",
    "OHEM+GCN",
    "GRL",
    "GRL+GCN",
    "GRL+OHEM",
    "GRL+OHEM+GCN",
]
COMPARISON = [
    "YOLO11m-pose",
    "MobileNetV3-L",
    "MobileViT-S",
    "HRNet-W32",
    "RTMPose-S",
    "GRL+OHEM+GCN",
    "Ours",
]
FIELDS = ("recall50_pct", "pck10_pct", "nme_pct")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup(rows):
    result = {}
    for row in rows:
        if row.get("set"):
            continue
        key = (row["model"], row["split"], row["points"])
        if key in result:
            raise ValueError(f"评估行重复：{key}")
        result[key] = row
    return result


def table(index, models, settings):
    rows = []
    for model in models:
        selected = [
            index.get((model, split, points), {}) for split, points, _ in settings
        ]
        if not any(selected):
            continue
        row = {"model": model}
        for (split, points, fields), raw in zip(settings, selected, strict=True):
            tag = split if points == "all" else f"{split}_{points}"
            row.update({f"{tag}_{field}": raw.get(field, "") for field in fields})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grl-metrics", type=Path)
    parser.add_argument("--fold-summary", type=Path)
    parser.add_argument("--unseen", default="unseen")
    parser.add_argument("--occlusion", default="occlusion")
    parser.add_argument("--include-mpjpe", action="store_true")
    args = parser.parse_args()
    rows = read_csv(args.metrics)
    index = lookup(rows)
    if not index:
        parser.error("评估 CSV 为空")
    args.output.mkdir(parents=True, exist_ok=False)
    fields = (*FIELDS, "mpjpe_px") if args.include_mpjpe else FIELDS
    models = list(dict.fromkeys(row["model"] for row in rows))
    clean_settings = [("seen", "all", fields), (args.unseen, "all", fields)]
    occ_settings = [(args.occlusion, "all", fields)] + [
        (
            args.occlusion,
            group,
            tuple(field for field in fields if field != "recall50_pct"),
        )
        for group in ("covered", "uncovered")
    ]
    write_csv(args.output / "comparison.csv", table(index, COMPARISON, clean_settings))
    write_csv(args.output / "ablation.csv", table(index, ABLATION, clean_settings))
    write_csv(args.output / "occlusion.csv", table(index, models, occ_settings))
    paired = args.metrics.with_name("paired_metrics.csv")
    if paired.is_file():
        write_csv(args.output / "paired_metrics.csv", read_csv(paired))
    if args.grl_metrics:
        control = lookup(read_csv(args.grl_metrics))
        settings = [*clean_settings, (args.occlusion, "all", fields)]
        write_csv(
            args.output / "grl_control.csv",
            table(control, ["initial", "w0", "w10"], settings),
        )
    if args.fold_summary:
        write_csv(args.output / "leave_one_glove_out.csv", read_csv(args.fold_summary))


if __name__ == "__main__":
    main()
