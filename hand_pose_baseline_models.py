"""对照实验的 HRNet-W32 热图头与 RTMPose-S 21 点适配。"""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F


class HRNetHand(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "hrnet_w32",
            pretrained=False,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
        )
        self.head = nn.Conv2d(self.backbone.feature_info.channels()[0], 21, 1)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)

    def forward(self, image):
        return self.head(self.backbone(image)[0])


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            stride=stride,
            padding=kernel // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, feature):
        return F.silu(self.bn(self.conv(feature)))


class DepthwiseProjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise_conv = ConvBNAct(channels, channels, 5, groups=channels)
        self.pointwise_conv = ConvBNAct(channels, channels, 1)

    def forward(self, feature):
        return self.pointwise_conv(self.depthwise_conv(feature))


class CSPBlock(nn.Module):
    def __init__(self, channels, residual):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, 3)
        self.conv2 = DepthwiseProjection(channels)
        self.residual = residual

    def forward(self, feature):
        output = self.conv2(self.conv1(feature))
        return feature + output if self.residual else output


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, 1)

    def forward(self, feature):
        pooled = feature.mean((2, 3), keepdim=True)
        return feature * F.hardsigmoid(self.fc(pooled))


class CSPStage(nn.Module):
    def __init__(self, channels, depth, residual):
        super().__init__()
        hidden = channels // 2
        self.main_conv = ConvBNAct(channels, hidden, 1)
        self.short_conv = ConvBNAct(channels, hidden, 1)
        self.blocks = nn.Sequential(*(CSPBlock(hidden, residual) for _ in range(depth)))
        self.attention = ChannelAttention(channels)
        self.final_conv = ConvBNAct(channels, channels, 1)

    def forward(self, feature):
        main = self.blocks(self.main_conv(feature))
        shortcut = self.short_conv(feature)
        return self.final_conv(self.attention(torch.cat((main, shortcut), dim=1)))


class SpatialPyramid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels // 2, 1)
        self.conv2 = ConvBNAct(channels * 2, channels, 1)

    def forward(self, feature):
        feature = self.conv1(feature)
        pools = [F.max_pool2d(feature, k, stride=1, padding=k // 2) for k in (5, 9, 13)]
        return self.conv2(torch.cat([feature, *pools], dim=1))


class CSPNeXtSmall(nn.Module):
    """OpenMMLab RTMPose-S 的 P5 主干，宽度0.5、深度0.33。"""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 16, 3, 2), ConvBNAct(16, 16, 3), ConvBNAct(16, 32, 3)
        )
        self.stage1 = nn.Sequential(ConvBNAct(32, 64, 3, 2), CSPStage(64, 1, True))
        self.stage2 = nn.Sequential(ConvBNAct(64, 128, 3, 2), CSPStage(128, 2, True))
        self.stage3 = nn.Sequential(ConvBNAct(128, 256, 3, 2), CSPStage(256, 2, True))
        self.stage4 = nn.Sequential(
            ConvBNAct(256, 512, 3, 2), SpatialPyramid(512), CSPStage(512, 1, False)
        )

    def forward(self, x):
        return self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))


class ScaleNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.multiplier = channels**-0.5
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, features):
        norm = features.float().norm(dim=-1, keepdim=True) * self.multiplier
        return (features * self.gain / norm.clamp_min(1e-5)).to(features.dtype)


class RTMCCGate(nn.Module):
    def __init__(self, hidden=256, attention=128):
        super().__init__()
        self.norm = ScaleNorm(hidden)
        self.intermediate = hidden * 2
        self.attention = attention
        self.uv = nn.Linear(hidden, self.intermediate * 2 + attention, bias=False)
        self.gamma = nn.Parameter(torch.randn(2, attention) * 0.02)
        self.beta = nn.Parameter(torch.randn(2, attention) * 0.02)
        self.out = nn.Linear(self.intermediate, hidden, bias=False)
        self.residual = nn.Parameter(torch.ones(hidden))

    def forward(self, features):
        hidden = F.silu(self.uv(self.norm(features)))
        u, v, share = hidden.split(
            [self.intermediate, self.intermediate, self.attention], dim=-1
        )
        q, k = (share.unsqueeze(2) * self.gamma + self.beta).unbind(dim=2)
        attention = (q @ k.transpose(-2, -1) / self.attention**0.5).relu().square()
        return features * self.residual + self.out(u * (attention @ v))


class RTMPoseSmallHand(nn.Module):
    def __init__(self, image_size):
        super().__init__()
        self.backbone = CSPNeXtSmall()
        tokens = (image_size // 32) ** 2
        self.head = nn.ModuleDict(
            {
                "final_layer": nn.Conv2d(512, 21, 7, padding=3),
                "mlp": nn.Sequential(
                    ScaleNorm(tokens), nn.Linear(tokens, 256, bias=False)
                ),
                "gau": RTMCCGate(),
                "cls_x": nn.Linear(256, image_size * 2, bias=False),
                "cls_y": nn.Linear(256, image_size * 2, bias=False),
            }
        )

    def forward(self, image):
        keypoint_maps = self.head["final_layer"](self.backbone(image))
        features = self.head["gau"](self.head["mlp"](keypoint_maps.flatten(2)))
        return self.head["cls_x"](features), self.head["cls_y"](features)


def build_model(name, image_size):
    if name == "HRNet-W32":
        return HRNetHand()
    if name == "RTMPose-S":
        return RTMPoseSmallHand(image_size)
    raise ValueError(f"不支持的模型 {name}")


def load_backbone(model, path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    state = {
        k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()
    }
    expected = model.backbone.state_dict()
    matching = {
        k: state[k]
        for k in expected
        if k in state and state[k].shape == expected[k].shape
    }
    missing = [
        k
        for k in expected
        if k not in matching and not k.endswith("num_batches_tracked")
    ]
    if missing:
        raise ValueError(f"{path} 主干缺少 {len(missing)} 个张量，示例 {missing[:8]}")
    model.backbone.load_state_dict(matching, strict=False)
    print(
        f"初始化主干 {path.name}，匹配 {len(matching)}/{len(expected)} 个张量",
        flush=True,
    )


def heatmap_loss(output, target):
    height, width = output.shape[-2:]
    valid = target[..., 2] > 0
    grid_x = torch.arange(width, device=output.device)
    grid_y = torch.arange(height, device=output.device)
    center_x = target[..., 0, None, None] * width - 0.5
    center_y = target[..., 1, None, None] * height - 0.5
    gaussian = torch.exp(
        -((grid_x[None, :] - center_x).square() + (grid_y[:, None] - center_y).square())
        / (2 * 1.6**2)
    )
    # 每张图分别生成目标，损失对高斯峰值附近给予更高权重。
    error = ((output.float() - gaussian).square() * (1 + 9 * gaussian)).mean((-1, -2))
    return (error * valid).sum() / valid.sum().clamp_min(1)


def simcc_loss(output, target):
    valid = target[..., 2] > 0
    losses = []
    for axis, logits in enumerate(output):
        bins = logits.shape[-1]
        grid = torch.arange(bins, device=logits.device)
        center = target[..., axis, None] * bins - 0.5
        label = (-(grid - center).square() / (2 * 4.0**2)).softmax(-1)
        losses.append(-(F.log_softmax(logits.float(), dim=-1) * label).sum(-1))
    return ((losses[0] + losses[1]) * valid).sum() / (2 * valid.sum().clamp_min(1))


def decode(output):
    if isinstance(output, tuple):
        return torch.stack(
            [(logits.argmax(-1).float() + 0.5) / logits.shape[-1] for logits in output],
            dim=-1,
        )
    height, width = output.shape[-2:]
    index = output.flatten(2).argmax(-1)
    return torch.stack(
        ((index % width + 0.5) / width, (index // width + 0.5) / height), dim=-1
    )
