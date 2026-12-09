# -*- coding: utf-8 -*-
"""
grl_module.py  --  梯度反转层（GRL）域自适应模块

原理：
    浅层特征 → GRL → 域分类器（裸手=0 / 手套=1）
    GRL在前向时是恒等变换，反向传播时梯度乘以 -λ。
    效果：backbone被迫学习域不变特征，域分类器越准，
         backbone受到的"反方向"梯度越大，最终特征无法被区分域来源。

λ调度（sigmoid ramp-up）：
    λ(p) = λ_max * 2 / (1 + exp(-10*p)) - 1
    p = 当前step / 总step，从0线性增长到1
    λ从0平滑增大到λ_max，训练初期不干扰主任务收敛

插入位置：
    YOLO11m-pose 骨干网络第 4 个零基索引层的全局平均池化特征
    不插在最后一层，避免抹掉深层边缘结构
"""

import torch
import torch.nn as nn
from torch.autograd import Function


# ══════════════════════════════════════════════════════════════
#  梯度反转函数
# ══════════════════════════════════════════════════════════════

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    GRL层，lambda_由外部训练循环动态传入。
    前向：恒等
    反向：梯度 × (-lambda_)
    """
    def __init__(self):
        super().__init__()
        self.lambda_ = 0.0

    def set_lambda(self, lambda_: float):
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


# ══════════════════════════════════════════════════════════════
#  λ调度
# ══════════════════════════════════════════════════════════════

def get_lambda(current_step: int, total_steps: int,
               lambda_max: float = 0.5) -> float:
    """
    Sigmoid ramp-up调度，训练初期λ接近0，后期趋近lambda_max。
    current_step: 当前全局step（epoch * steps_per_epoch + batch_idx）
    total_steps : 总step数（epochs * steps_per_epoch）
    """
    p = current_step / max(total_steps, 1)
    return lambda_max * (2.0 / (1.0 + torch.exp(torch.tensor(-10.0 * p)).item()) - 1.0)


# ══════════════════════════════════════════════════════════════
#  域分类器
# ══════════════════════════════════════════════════════════════

class DomainClassifier(nn.Module):
    """
    二分类器：裸手域(0) vs 手套域(1)
    输入：GAP后的特征向量 (B, feat_dim)
    输出：域logit (B, 1)，配合BCEWithLogitsLoss使用

    结构故意设计得简单（两层MLP），
    让backbone有足够压力去混淆它，而不是被一个太弱的分类器糊弄。
    """
    def __init__(self, feat_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )
        # 初始化使域分类器一开始接近随机
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)   # (B, 1)
