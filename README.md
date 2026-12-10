# 工业手套手部关键点训练与评估

本仓库提供基于 YOLO11m-pose 的 21 点手部姿态训练与评估代码，涵盖基线训练、GRL 域自适应、训练集难例挖掘、骨骼 GCN 以及整图评估和制表。模型权重、训练与测试数据、标注及实验结果均由使用者自行准备或生成。

## 安装

需要 Python 3.10 或更高版本。使用 GPU 时，先安装与本机 CUDA 环境兼容的 PyTorch，再安装项目依赖。

```sh
python -m pip install -r requirements.txt
```

## 数据准备

为裸手和手套数据分别准备以下目录。GRL 使用两组训练图像，GCN 使用显式划分的训练集和验证集。图像和标签的相对路径与文件名须对应。

```text
裸手或手套数据目录/
  images/
    train/
    val/
  labels/
    train/
    val/
```

GRL、难例挖掘及 GCN 入口接受每图一只手的 YOLO 姿态标签。每行依次为类别编号 `0`、归一化框 `cx cy w h`、21 组 `x y v`。关键点顺序与 MediaPipe 一致，可见性 `0` 表示无标注，`1` 和 `2` 表示有坐标标注。

## 训练基线

按自己的数据位置创建 YOLO 数据集 YAML。下面是双域配置示例，路径按本机实际目录填写。

```yaml
path: /path/to/datasets
train:
  - bare/images/train
  - glove/images/train
val:
  - bare/images/val
  - glove/images/val
kpt_shape: [21, 3]
names:
  0: hand
```

```sh
python train_baseline.py --data dataset.yaml --output runs/baseline --device 0
```

默认从 YOLO11m-pose 结构开始训练。如有适用的初始化权重，可用 `--model` 指定。基线权重由 Ultralytics 写到运行目录下的 `weights/`。

## 域自适应与难例挖掘

```sh
python train_pose.py --init runs/baseline/weights/best.pt --bare data/bare --glove data/glove --grl-w 10 --epochs 20 --output runs/grl
python train_pose.py --init runs/grl/yolo_last.pt --bare data/bare --glove data/glove --grl-w 0 --hard-fraction 0.1 --hard-warmup 3 --epochs 10 --output runs/hard
python train_pose.py --init runs/baseline/weights/best.pt --bare data/bare --glove data/glove --grl-w 0 --hard-fraction 0.1 --hard-warmup 3 --epochs 10 --output runs/ohem_only
```

`--grl-w 0` 关闭域损失。比较域损失的作用时，两次运行使用相同的初始权重、数据及其他参数，并指定不同的输出目录。

难例阶段使用初始模型在训练集上的预测来排序，按域保留平均关键点误差较高的样本，漏检优先。排序在微调前执行一次。默认 `--hard-fraction 1` 使用全部样本。

## 骨骼 GCN

```sh
python train_gcn.py --data data/bare data/glove --mode mask --output runs/gcn_mask
python train_gcn.py --data data/bare data/glove --mode prediction --pose runs/hard/yolo_last.pt --init runs/gcn_mask/gcn_best.pt --output runs/gcn
```

掩码阶段以标注坐标为监督，随机选一条手指链，用同一手的标注框中心替换该链坐标。误差阶段使用 YOLO 的预测坐标和置信度作为输入，用已标注关键点监督坐标精化。漏检图像没有可精化的预测点，脚本会统计匹配数量。误差阶段验证时默认仅精化置信度低于 `0.1` 的点。

`train_pose.py` 和 `train_gcn.py` 的设备参数使用 `cuda:0` 或 `cpu`，并在各自的输出目录保存训练日志与权重。首次运行时请使用新输出目录。其他参数可通过对应脚本的 `--help` 查看。

## 训练外部对照模型

HRNet-W32 和 RTMPose-S 使用标注手框裁剪训练图像。整图评估时，两者可以共用 YOLO11m-pose 的预测手框。两种模型默认训练 100 轮，可用 `--epochs` 调整。输入尺寸默认 192，初始化主干可选，按验证集裁剪 PCK 选权重。

```sh
python topdown.py --model HRNet-W32 --data data/bare data/glove --output runs/hrnet
python topdown.py --model RTMPose-S --data data/bare data/glove --output runs/rtmpose
```

MobileNetV3-L 和 MobileViT-S 各自训练整图手框检测器和裁剪内关键点回归器。MobileViT 配置用 XXS 检测主干和 S 回归主干。可指定公开分类预训练权重，默认只做本地随机初始化。检测训练可使用空标签或文件名以 `neg_` 开头的无手图像。

```sh
python mobile_baselines.py --model MobileNetV3-L --data data/bare data/glove --output runs/mobilenet
python mobile_baselines.py --model MobileViT-S --data data/bare data/glove --output runs/mobilevit
```

## 整图评估、消融与遮挡表

仿照 [评估配置](configs/eval.example.yaml) 准备本地 YAML。每个数据根目录使用 `images/<split>` 和 `labels/<split>`，支持在拆分目录内使用子目录。每张评估图保留置信度最高的一只手。将用于同一实验的模型配置在一起，保证测试图像、标注和遮挡掩码一致。

```sh
python gen_occlusion.py --data data/seen_gloves --split test --output runs/occlusion --seed 42
python eval_pose.py --config configs/eval.yaml --output runs/evaluation --device cuda:0
python make_tables.py --metrics runs/evaluation/metrics.csv --output runs/tables
```

遮挡生成器按手指链绘制黑色矩形，记录实际覆盖的所有有效点。评估使用相应干净图的标注定义有效点，分别汇总全点、覆盖点和未覆盖点。生成结果只写入指定的运行目录。

- **检测召回率**使用成功匹配的图像数除以测试图像数，匹配条件为框 IoU ≥ 0.5。
- **PCK@0.1**以标注手腕到中指掌指关节的原图像素距离为尺度。框未匹配时，有效点计为错误。两个参考点有效且尺度为正的图像进入 PCK 分母。
- **NME**在成功匹配的有效点上按该手部尺度归一化。**MPJPE**在成功匹配的有效点上按原图像素计算。两项指标均按点汇总，逐图误差的中位数、P75、P90 单独保存。
- 配置 `pairs` 后，评估脚本另外输出共同匹配样本的误差及样本数。`--include-mpjpe` 可将 MPJPE 加到表格，默认主表显示召回、PCK 和 NME。

消融的四套姿态权重分别为基线、OHEM、GRL、GRL+OHEM。仅 OHEM 从基线权重启动难例阶段，并令域损失权重为零。给每套姿态权重添加同框 GCN 行可形成八种配置。使用配置中的 GCN `source` 指定共享的粗预测。若使用旧格式的 GCN 权重，可显式设置 `scale: 0.05` 和 `gate: 0.1`，有元数据的新权重默认沿用保存的参数。

评估生成 `metrics.csv`、`paired_metrics.csv`、样本清单和逐点预测。制表脚本直接读取实测 CSV，缺少实测值的格子留空。

## 等预算 GRL 与五款手套留一

以 [协议配置](configs/protocol.example.yaml) 为起点。等预算对照需要一个本地 21 点检查点，且测试款式应从配置的训练手套列表移除。`w0`、`w10` 使用相同的初始化、图像、优化步数和种子。

```sh
python run_protocol.py grl --config configs/grl.yaml --output runs/grl_control --device cuda:0
python run_protocol.py logo --config configs/logo.yaml --output runs/logo --device cuda:0
python make_tables.py --metrics runs/evaluation/metrics.csv --grl-metrics runs/grl_control/evaluation/metrics.csv --fold-summary runs/logo/fold_summary.csv --output runs/all_tables
```

五留一从每折训练和验证数据中同时排除当前留出款式，仅在该款式的测试图上计算结果。两种对比配置共用本折训练出的初始检查点。YOLO 对照经过与完整配置同轮数的普通微调；完整配置执行 GRL、难例微调和 GCN 精化。为匹配姿态网络的优化步数，难例阶段可有放回重采样。GCN 使用本折训练和验证数据单独训练。`--folds` 可指定单折进行检查。

每折核对训练、验证和测试图的文件 SHA-256。如提供场次清单，程序额外核对场次和同源增强组。场次清单为 JSON 对象，键是相对于协议 YAML 的图像路径，值是场次或同源增强组编号。提供的外部初始化权重须由运行者核实训练数据来源。

汇总输出每折、每个种子的实测值。宏平均对所运行的折等权，标准差在种子之间计算。单次运行的标准差留空。

## 版本与许可

公开脚本采用可独立配置的数据目录和检查点路径。历史实验使用对应的原始权重、划分、遮挡掩码及运行配置才能核对数值。源码采用 [AGPL-3.0](LICENSE) 许可。
