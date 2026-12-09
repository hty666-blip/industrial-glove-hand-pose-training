# 工业手套手部关键点训练

本仓库提供基于 YOLO11m-pose 的 21 点手部姿态训练代码，涵盖基线训练、GRL 域自适应、训练集难例挖掘和手部骨骼 GCN。模型权重、训练与测试数据、标注及实验结果均由使用者自行准备或生成。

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

## 版本与许可

这是整理后的公开训练版。训练集一次性难例排序和基于标注的掩码训练为此版本的实现口径，历史实验配置与结果请以对应实验记录为准。

源码采用 [AGPL-3.0](LICENSE) 许可。
