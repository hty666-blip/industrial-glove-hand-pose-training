"""以同一测试清单评估整图手部姿态与 GCN 消融。"""

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from gcn_module import HandGCN, load_gcn_state
from pose_metrics import MATCH_IOU, PCK_THRESHOLD, evaluate, point_metrics, summarize
from training_data import Sample, load_samples, read_rgb


@dataclass(frozen=True)
class EvalSample:
    label: Sample
    group: str
    name: str
    key: str
    covered: np.ndarray


def eval_samples(entries, base):
    samples = []
    known = {}
    for entry in entries:
        name = entry["name"]
        root = (base / entry["data"]).resolve()
        split = entry.get("split", "test")
        if name in known:
            raise ValueError(f"数据集名称重复：{name}")
        requested = None
        if "mask" in entry:
            requested = json.loads(
                (base / entry["mask"]).read_text(encoding="utf-8-sig")
            )
            original = known[entry["source"]]
        rows = {}
        for sample in load_samples(
            root,
            split,
            allow_unlabeled_points=requested is not None,
            skip_negatives=True,
        ):
            key = (
                sample.image.relative_to(root / "images" / split)
                .with_suffix("")
                .as_posix()
            )
            if key in rows:
                raise ValueError(f"图像主文件名重复：{name}/{key}")
            covered = np.zeros(21, dtype=bool)
            if requested is not None:
                if key not in requested:
                    raise ValueError(f"缺少遮挡掩码索引：{name}/{key}")
                indices = np.asarray(requested[key], dtype=np.int64)
                if indices.ndim != 1 or not ((0 <= indices) & (indices < 21)).all():
                    raise ValueError(f"遮挡点索引超出范围：{name}/{key}")
                covered[indices] = True
                reference = original[key].label
                same_box = np.allclose(reference.box, sample.box, atol=2e-6, rtol=0)
                same_coordinates = np.allclose(
                    reference.joints[:, :2], sample.joints[:, :2], atol=2e-6, rtol=0
                )
                same_other_visibility = np.array_equal(
                    reference.joints[~covered, 2],
                    sample.joints[~covered, 2],
                )
                if not (
                    same_box
                    and same_coordinates
                    and same_other_visibility
                    and np.all(reference.joints[covered, 2] > 0)
                ):
                    raise ValueError(f"遮挡样本与干净图的标注不一致：{name}/{key}")
                sample = Sample(
                    sample.image, reference.box, reference.joints, reference.domain
                )
            item = EvalSample(sample, entry["group"], name, key, covered)
            rows[key] = item
            samples.append(item)
        if requested is not None and set(rows) != requested.keys():
            raise ValueError(f"遮挡掩码的编号与图像不匹配：{name}")
        known[name] = rows
    if not samples:
        raise ValueError("测试配置中没有样本")
    return samples


def empty_predictions(n):
    return {
        "xy": np.full((n, 21, 2), np.nan, dtype=np.float32),
        "conf": np.full((n, 21), np.nan, dtype=np.float32),
        "box": np.full((n, 4), np.nan, dtype=np.float32),
        "size": np.zeros((n, 2), dtype=np.int32),
    }


@torch.inference_mode()
def infer_yolo(samples, path, device, batch, imgsz, conf):
    model = YOLO(str(path))
    output = empty_predictions(len(samples))
    for start in range(0, len(samples), batch):
        images = [
            cv2.cvtColor(read_rgb(sample.label.image), cv2.COLOR_RGB2BGR)
            for sample in samples[start : start + batch]
        ]
        results = model.predict(
            images,
            imgsz=imgsz,
            conf=conf,
            iou=0.45,
            device=device,
            half=torch.device(device).type == "cuda",
            verbose=False,
        )
        for index, result in zip(
            range(start, start + len(images)), results, strict=True
        ):
            output["size"][index] = result.orig_shape[::-1]
            if result.boxes is None or not len(result.boxes):
                continue
            if result.keypoints is None or result.keypoints.data.shape[1:] != (21, 3):
                raise ValueError("姿态模型须输出 21 个关键点和置信度")
            best = int(result.boxes.conf.argmax().item())
            joints = result.keypoints.data[best].float().cpu().numpy()
            output["xy"][index] = joints[:, :2]
            output["conf"][index] = joints[:, 2]
            output["box"][index] = result.boxes.xyxy[best].float().cpu().numpy()
    return output


@torch.inference_mode()
def refine(predictions, path, device, options):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    scale = float(options.get("scale", checkpoint.get("delta_scale", 0.05)))
    gate = float(options.get("gate", checkpoint.get("gate", 0.1)))
    model = HandGCN(delta_scale=scale)
    load_gcn_state(model, checkpoint)
    model.to(device).eval()
    detected = np.isfinite(predictions["box"]).all(1)
    size = predictions["size"][detected, None].astype(np.float32)
    xy = predictions["xy"].copy()
    if detected.any():
        coarse = torch.from_numpy(xy[detected] / size).to(device)
        conf = torch.from_numpy(predictions["conf"][detected, :, None]).to(device)
        proposed, _ = model(coarse, conf)
        xy[detected] = np.where(
            conf.cpu().numpy() < gate, proposed.cpu().numpy() * size, xy[detected]
        )
    return {**predictions, "xy": xy}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups(samples, details, per_set=False):
    for group in dict.fromkeys(sample.group for sample in samples):
        selection = np.array([sample.group == group for sample in samples])
        scopes = [("", selection)]
        if per_set:
            scopes += [
                (
                    name,
                    selection & np.array([sample.name == name for sample in samples]),
                )
                for name in dict.fromkeys(
                    sample.name for sample in samples if sample.group == group
                )
            ]
        for name, select in scopes:
            covered = details["covered"]
            valid = details["valid"]
            yield group, name, "all", select, valid
            if covered[select].any():
                yield group, name, "covered", select, valid & covered
                yield group, name, "uncovered", select, valid & ~covered


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def run(config, base, output, device, batch=16, imgsz=640):
    samples = eval_samples(config["sets"], base)
    if batch < 1 or imgsz < 64:
        raise ValueError("无效的批量或输入图像尺寸")
    if not config["models"]:
        raise ValueError("请至少配置一个待评估模型")
    output.mkdir(parents=True, exist_ok=False)
    rows, stored, paired, details_by_model, checkpoints = [], {}, [], {}, {}
    yolo_conf = float(config.get("yolo_conf", 0.25))
    for name, spec in config["models"].items():
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", name) or name in {".", ".."}:
            raise ValueError(f"模型名称不能作为文件名：{name}")
        kind = spec["type"]
        path = (base / spec["weights"]).resolve()
        print(f"评估 {name}", flush=True)
        if kind == "yolo":
            predictions = infer_yolo(samples, path, device, batch, imgsz, yolo_conf)
        elif kind == "gcn":
            predictions = refine(stored[spec["source"]], path, device, spec)
        elif kind in ("HRNet-W32", "RTMPose-S"):
            from topdown import predict

            predictions = predict(
                kind,
                path,
                samples,
                stored[spec["source"]],
                device,
                batch,
                int(spec.get("image_size", 192)),
            )
        elif kind in ("MobileNetV3-L", "MobileViT-S"):
            from mobile_baselines import predict

            predictions = predict(
                kind, path, samples, device, batch, float(spec.get("conf", 0.5))
            )
        else:
            raise ValueError(f"未知模型类型：{kind}")
        paths = (
            [path]
            if path.is_file()
            else [path / stage / "best.pt" for stage in ("detect", "keypoint")]
        )
        checkpoints[name] = {str(item): sha256(item) for item in paths}
        details = evaluate(samples, predictions)
        details_by_model[name] = details
        stored[name] = predictions
        for group, setting, point_group, select, point_mask in groups(
            samples, details, per_set=True
        ):
            rows.append(
                {
                    "model": name,
                    "split": group,
                    "set": setting,
                    "points": point_group,
                    **summarize(details, select, point_mask),
                }
            )
        np.savez_compressed(output / f"{name}.npz", **predictions, **details)

    for first, second in config.get("pairs", []):
        before, after = details_by_model[first], details_by_model[second]
        matched = before["matched"] & after["matched"]
        for group, setting, point_group, selection, point_mask in groups(
            samples, before
        ):
            common = matched & selection
            row = {
                "before": first,
                "after": second,
                "split": group,
                "set": setting,
                "points": point_group,
                "common_matched_images": int(common.sum()),
            }
            for prefix, values in (("before", before), ("after", after)):
                row.update(
                    {
                        f"{prefix}_{key}": value
                        for key, value in point_metrics(
                            values, point_mask, common
                        ).items()
                    }
                )
            paired.append(row)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "paired_metrics.csv", paired)
    manifest = {
        "match_iou": MATCH_IOU,
        "pck_threshold": PCK_THRESHOLD,
        "imgsz": imgsz,
        "device": device,
        "configuration": config,
        "weights_sha256": checkpoints,
        "samples": [
            {
                "name": sample.name,
                "group": sample.group,
                "key": sample.key,
                "image": str(sample.label.image),
                "covered": np.flatnonzero(sample.covered).tolist(),
            }
            for sample in samples
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    run(
        yaml.safe_load(args.config.read_text(encoding="utf-8-sig")),
        args.config.resolve().parent,
        args.output,
        args.device,
        args.batch,
        args.imgsz,
    )


if __name__ == "__main__":
    main()
