"""运行等预算 GRL 对照或五款手套留一实验，并导出表格需要的实测值。"""

import argparse
import json
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import torch
import yaml

from eval_pose import run, sha256, write_csv
from training_data import IMAGE_EXTENSIONS


HERE = Path(__file__).resolve().parent
FIELDS = ("recall50_pct", "pck10_pct", "nme_pct", "mpjpe_px")


def invoke(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def resolved_sets(entries, base):
    return [
        {
            **item,
            "data": str((base / item["data"]).resolve()),
            **(
                {"mask": str((base / item["mask"]).resolve())} if "mask" in item else {}
            ),
        }
        for item in entries
    ]


def safe_name(name):
    if not name or not all(
        char.isascii() and (char.isalnum() or char in "-_") for char in name
    ):
        raise ValueError(f"名称只可使用 ASCII 字母、数字、连字符和下划线：{name}")
    return name


def list_images(root, split):
    path = root / "images" / split
    images = sorted(
        file.resolve()
        for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"找不到图像：{path}")
    return images


@lru_cache(maxsize=None)
def identity(path):
    return sha256(path)


def partition_audit(train, val, test, sessions):
    partitions = {"train": train, "val": val, "test": test}
    hashes = {
        key: {identity(path) for path in paths} for key, paths in partitions.items()
    }
    session_sets = None
    if sessions is not None:
        missing = {
            path
            for paths in partitions.values()
            for path in paths
            if path not in sessions
        }
        if missing:
            raise ValueError(
                f"场次清单缺少 {len(missing)} 个图像，例如 {next(iter(missing))}"
            )
        session_sets = {
            key: {sessions[path] for path in paths} for key, paths in partitions.items()
        }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = hashes[first] & hashes[second]
        if overlap:
            raise ValueError(f"{first} 与 {second} 有 {len(overlap)} 个相同图像哈希")
        if session_sets is not None and session_sets[first] & session_sets[second]:
            raise ValueError(f"{first} 与 {second} 共享采集场次或同源增强分组")
    return {
        "partition_sizes": {key: len(paths) for key, paths in partitions.items()},
        "partition_unique_hashes": {key: len(values) for key, values in hashes.items()},
        "session_groups_audited": session_sets is not None,
    }


def stage_pose(args, bare, gloves, init, out, seed, weight, epochs, hard=1.0):
    invoke(
        "train_pose.py",
        "--bare",
        bare,
        "--glove",
        *gloves,
        "--init",
        init,
        "--output",
        out,
        "--seed",
        seed,
        "--grl-w",
        weight,
        "--epochs",
        epochs,
        "--hard-fraction",
        hard,
        "--hard-warmup",
        args.hard_warmup,
        "--equal-hard-steps",
        "--batch",
        args.batch,
        "--imgsz",
        args.imgsz,
        "--workers",
        args.workers,
        "--device",
        args.device,
    )
    return out / "yolo_last.pt"


def fit_gcn(args, roots, pose, out, seed):
    output = out / "gcn"
    invoke(
        "train_gcn.py",
        "--data",
        *roots,
        "--mode",
        "prediction",
        "--pose",
        pose,
        "--output",
        output,
        "--epochs",
        args.gcn_epochs,
        "--imgsz",
        args.imgsz,
        "--seed",
        seed,
        "--device",
        args.device,
        "--gate",
        0.1,
        "--delta-scale",
        0.05,
        "--det-conf",
        args.gcn_det_conf,
    )
    return output / "gcn_best.pt"


def test_images(sets):
    # 遮挡组由干净图派生，干净图已经纳入核查。
    return [
        path
        for item in sets
        if "source" not in item
        for path in list_images(Path(item["data"]), item.get("split", "test"))
    ]


def run_grl(args, config, base, bare, gloves, sessions):
    init = (base / config["initial_pose"]).resolve()
    if not init.is_file():
        raise FileNotFoundError(init)
    sets = resolved_sets(config["sets"], base)
    training = [
        p for root in (bare, *gloves.values()) for p in list_images(root, "train")
    ]
    audit = partition_audit(training, [], test_images(sets), sessions)
    audit["initial_pose_sha256"] = identity(init)
    (args.output / "isolation.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    models = {"initial": {"type": "yolo", "weights": str(init)}}
    for weight in (0, 10):
        tag = f"w{weight}"
        path = stage_pose(
            args,
            bare,
            list(gloves.values()),
            init,
            args.output / tag,
            args.seed,
            weight,
            args.grl_epochs,
        )
        models[tag] = {"type": "yolo", "weights": str(path.resolve())}
    run(
        {"sets": sets, "models": models, "pairs": [["w0", "w10"]]},
        base,
        args.output / "evaluation",
        args.device,
        args.batch,
        args.imgsz,
    )


def yolodata(roots, destination):
    definition = {
        "path": str(destination.parent.resolve()),
        "train": [(root / "images/train").as_posix() for root in roots],
        "val": [(root / "images/val").as_posix() for root in roots],
        "kpt_shape": [21, 3],
        "names": {0: "hand"},
    }
    destination.write_text(
        yaml.safe_dump(definition, sort_keys=False), encoding="utf-8"
    )


def summarize_folds(output, rows, folds):
    write_csv(output / "fold_metrics.csv", rows)
    aggregate = []
    for model in ("YOLO11m-pose", "Ours"):
        model_rows = [row for row in rows if row["model"] == model]
        for name in [*folds, "macro"]:
            row = {"fold": name, "model": model}
            for metric in FIELDS:
                if name == "macro":
                    values = []
                    for seed in sorted({record["seed"] for record in model_rows}):
                        selected = [
                            record[metric]
                            for record in model_rows
                            if record["seed"] == seed
                        ]
                        if len(selected) == len(folds) and all(
                            value is not None for value in selected
                        ):
                            values.append(statistics.mean(selected))
                else:
                    values = [
                        record[metric]
                        for record in model_rows
                        if record["fold"] == name and record[metric] is not None
                    ]
                row[f"{metric}_mean"] = statistics.mean(values) if values else None
                row[f"{metric}_std"] = (
                    statistics.stdev(values) if len(values) > 1 else None
                )
                row[f"{metric}_n"] = len(values)
            aggregate.append(row)
    write_csv(output / "fold_summary.csv", aggregate)


def run_logo(args, config, base, bare, gloves, sessions):
    if len(gloves) != 5:
        raise ValueError("五留一配置须包含五款手套")
    folds = args.folds or list(gloves)
    if len(set(folds)) != len(folds) or set(folds) - gloves.keys():
        raise ValueError("留出款式必须为五款中的互不重复名称")
    seeds = config.get("seeds", [args.seed])
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not isinstance(seed, int) for seed in seeds)
    ):
        raise ValueError("种子须为互不重复的整数")
    base_model = config.get("base_model", "yolo11m-pose.yaml")
    if base_model != "yolo11m-pose.yaml":
        base_model = str((base / base_model).resolve())
        if not Path(base_model).is_file():
            raise FileNotFoundError(base_model)
    rows = []
    for fold in folds:
        retained = [root for name, root in gloves.items() if name != fold]
        roots = [bare, *retained]
        test_root = gloves[fold]
        train = [image for root in roots for image in list_images(root, "train")]
        val = [image for root in roots for image in list_images(root, "val")]
        test = list_images(test_root, "test")
        audit = partition_audit(train, val, test, sessions)
        folder = args.output / fold
        folder.mkdir()
        (folder / "isolation.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
        data_yaml = folder / "dataset.yaml"
        yolodata(roots, data_yaml)
        for seed in seeds:
            experiment = folder / f"seed_{seed}"
            experiment.mkdir()
            invoke(
                "train_baseline.py",
                "--data",
                data_yaml,
                "--model",
                base_model,
                "--output",
                experiment / "init",
                "--seed",
                seed,
                "--epochs",
                args.base_epochs,
                "--imgsz",
                args.imgsz,
                "--batch",
                args.batch,
                "--workers",
                args.workers,
                "--device",
                args.device,
            )
            initial = experiment / "init/weights/best.pt"
            control_first = stage_pose(
                args,
                bare,
                retained,
                initial,
                experiment / "control_grl",
                seed,
                0,
                args.grl_epochs,
            )
            control = stage_pose(
                args,
                bare,
                retained,
                control_first,
                experiment / "control_hard",
                seed,
                0,
                args.hard_epochs,
            )
            grl = stage_pose(
                args,
                bare,
                retained,
                initial,
                experiment / "grl",
                seed,
                10,
                args.grl_epochs,
            )
            hard = stage_pose(
                args,
                bare,
                retained,
                grl,
                experiment / "hard",
                seed,
                0,
                args.hard_epochs,
                args.hard_fraction,
            )
            gcn = fit_gcn(args, roots, hard, experiment, seed)
            test_config = {
                "sets": [
                    {
                        "name": fold,
                        "group": "unseen",
                        "data": str(test_root),
                        "split": "test",
                    }
                ],
                "models": {
                    "YOLO11m-pose": {"type": "yolo", "weights": str(control.resolve())},
                    "GRL+OHEM": {"type": "yolo", "weights": str(hard.resolve())},
                    "Ours": {
                        "type": "gcn",
                        "weights": str(gcn.resolve()),
                        "source": "GRL+OHEM",
                    },
                },
                "pairs": [["YOLO11m-pose", "Ours"]],
            }
            metrics = run(
                test_config,
                base,
                experiment / "evaluation",
                args.device,
                args.batch,
                args.imgsz,
            )
            rows += [
                {
                    "fold": fold,
                    "seed": seed,
                    "model": row["model"],
                    "images": row["images"],
                    **{field: row[field] for field in FIELDS},
                }
                for row in metrics
                if not row["set"] and row["model"] in ("YOLO11m-pose", "Ours")
            ]
            write_csv(args.output / "fold_metrics.csv", rows)
    summarize_folds(args.output, rows, folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["grl", "logo"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=lambda path: Path(path).resolve()
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--base-epochs", type=int, default=100)
    parser.add_argument("--grl-epochs", type=int, default=20)
    parser.add_argument("--hard-epochs", type=int, default=10)
    parser.add_argument("--gcn-epochs", type=int, default=20)
    parser.add_argument("--gcn-det-conf", type=float, default=0.25)
    parser.add_argument("--hard-fraction", type=float, default=0.1)
    parser.add_argument("--hard-warmup", type=int, default=3)
    parser.add_argument("--folds", nargs="+", help="仅执行指定的留出款式，默认运行五折")
    args = parser.parse_args()
    if (
        args.batch < 2
        or args.workers < 0
        or min(args.base_epochs, args.grl_epochs, args.hard_epochs, args.gcn_epochs) < 1
    ):
        parser.error("训练轮数、批量或线程数无效")
    if not 0 < args.gcn_det_conf <= 1:
        parser.error("GCN 训练的检测阈值须在 (0, 1] 内")
    base = args.config.resolve().parent
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    bare = (base / config["bare"]).resolve()
    gloves = {
        safe_name(name): (base / path).resolve()
        for name, path in config["gloves"].items()
    }
    if len({bare, *gloves.values()}) != len(gloves) + 1 or not gloves:
        parser.error("裸手和各款手套须使用不同目录")
    sessions = None
    if "sessions" in config:
        entries = json.loads(
            (base / config["sessions"]).read_text(encoding="utf-8-sig")
        )
        sessions = {(base / path).resolve(): group for path, group in entries.items()}
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "recipe.json").write_text(
        json.dumps(
            {"configuration": config, "arguments": vars(args)},
            default=str,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_grl if args.mode == "grl" else run_logo)(
        args, config, base, bare, gloves, sessions
    )


if __name__ == "__main__":
    main()
