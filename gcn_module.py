# -*- coding: utf-8 -*-
"""
gcn_module.py  --  手部骨骼图GCN精化模块

功能：
    接在关键点回归head之后，以粗坐标(21,2)为节点特征，
    通过图卷积建模骨骼约束，输出 delta offset(21,2)。
    最终坐标 = sigmoid(粗坐标) + delta offset（约束在±scale内）。

手部图拓扑（MediaPipe 21点顺序）：
    0  = 手腕 (Wrist)
    1-4  = 拇指 (Thumb)    : 0→1→2→3→4
    5-8  = 食指 (Index)    : 0→5→6→7→8
    9-12 = 中指 (Middle)   : 0→9→10→11→12
    13-16= 无名指 (Ring)   : 0→13→14→15→16
    17-20= 小指 (Pinky)    : 0→17→18→19→20
    掌心横连：5→9→13→17（MCP间距约束）

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

NUM_KPS = 21

# ══════════════════════════════════════════════════════════════
#  手部骨骼图：邻接矩阵定义
# ══════════════════════════════════════════════════════════════

# 边定义（无向图，对称化）
HAND_EDGES = [
    # 手腕到各指根
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    # 拇指链
    (1, 2), (2, 3), (3, 4),
    # 食指链
    (5, 6), (6, 7), (7, 8),
    # 中指链
    (9, 10), (10, 11), (11, 12),
    # 无名指链
    (13, 14), (14, 15), (15, 16),
    # 小指链
    (17, 18), (18, 19), (19, 20),
    # 掌心横连（MCP间距约束，对泛化很重要）
    (5, 9), (9, 13), (13, 17),
]

# 手指链分组（mask整链用）
FINGER_CHAINS = {
    "thumb" : [1, 2, 3, 4],
    "index" : [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring"  : [13, 14, 15, 16],
    "pinky" : [17, 18, 19, 20],
}


def build_adjacency(num_nodes=NUM_KPS, edges=HAND_EDGES,
                    add_self_loop=True) -> torch.Tensor:
    """
    构建归一化邻接矩阵 A_hat = D^{-1/2}(A+I)D^{-1/2}
    返回 (21, 21) FloatTensor
    """
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    if add_self_loop:
        A += np.eye(num_nodes, dtype=np.float32)
    deg = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg.clip(min=1e-6)))
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return torch.tensor(A_hat, dtype=torch.float32)


# ══════════════════════════════════════════════════════════════
#  图卷积层
# ══════════════════════════════════════════════════════════════

class GraphConv(nn.Module):
    """
    单层图卷积：H' = A_hat · H · W
    in_dim, out_dim 是每个节点的特征维度
    """
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=bias)
        nn.init.xavier_uniform_(self.W.weight)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        x : (B, N, in_dim)
        A : (N, N)
        返回: (B, N, out_dim)
        """
        # 图卷积: (B,N,N) @ (B,N,C) → (B,N,C)
        h = torch.einsum('ij,bjc->bic', A, x)
        return self.W(h)


# ══════════════════════════════════════════════════════════════
#  GCN精化模块
# ══════════════════════════════════════════════════════════════

class HandGCN(nn.Module):
    """
    手部关键点GCN精化模块。

    输入：
        coarse_xy  : (B, 21, 2)  粗回归坐标（已sigmoid，范围[0,1]）
        vis_conf   : (B, 21, 1)  可见性置信度（可选，若无则全1）

    输出：
        delta_xy   : (B, 21, 2)  坐标偏移量
        refined_xy : (B, 21, 2)  = coarse_xy + delta_xy（clamped到[0,1]）

    网络结构：
        输入特征: [x, y, conf] → dim=3
        GCN Encoder:  3 → 64 → 128 → 128
        GCN Decoder:  128 → 64 → 2 (delta offset)
        每层后接 LayerNorm + ReLU（除最后输出层）
    """

    def __init__(self,
                 node_feat_dim: int = 3,
                 hidden_dims: list = None,
                 delta_scale: float = 0.05):
        """
        Args:
            node_feat_dim : 节点输入特征维度（2=仅xy, 3=xy+conf）
            hidden_dims   : GCN各层隐藏维度
            delta_scale   : delta offset最大幅度（tanh * scale），
                            0.05表示最多偏移图像宽高的5%
        """
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128, 128]

        self.delta_scale = delta_scale

        # 注册邻接矩阵（不参与梯度，buffer）
        A = build_adjacency()
        self.register_buffer("A", A)

        # GCN层
        dims = [node_feat_dim] + hidden_dims
        self.gcn_layers = nn.ModuleList()
        self.norms      = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.gcn_layers.append(GraphConv(dims[i], dims[i+1]))
            self.norms.append(nn.LayerNorm(dims[i+1]))

        # 解码器输出有界坐标偏移。
        self.out_gcn1 = GraphConv(dims[-1], 64)
        self.out_norm = nn.LayerNorm(64)
        self.out_gcn2 = GraphConv(64, 2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 21, node_feat_dim)
        返回: (B, 21, hidden_dims[-1])
        """
        h = x
        for gcn, norm in zip(self.gcn_layers, self.norms):
            h = norm(F.relu(gcn(h, self.A)))
        return h

    def decode_delta(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (B, 21, hidden_dim)
        返回: (B, 21, 2)  delta offset
        """
        h = self.out_norm(F.relu(self.out_gcn1(h, self.A)))
        delta = torch.tanh(self.out_gcn2(h, self.A)) * self.delta_scale
        return delta

    def forward(self, coarse_xy: torch.Tensor,
                vis_conf: torch.Tensor = None):
        """
        coarse_xy : (B, 21, 2)
        vis_conf  : (B, 21, 1) or None
        """
        B, N, _ = coarse_xy.shape

        if vis_conf is None:
            vis_conf = torch.ones(B, N, 1,
                                  device=coarse_xy.device,
                                  dtype=coarse_xy.dtype)

        # 拼接节点特征
        node_feat = torch.cat([coarse_xy, vis_conf], dim=2)  # (B,21,3)

        h      = self.encode(node_feat)
        delta  = self.decode_delta(h)

        refined = (coarse_xy + delta).clamp(0.0, 1.0)
        return refined, delta


def load_gcn_state(model, checkpoint):
    """兼容旧检查点里未参与前向传播的解码器张量。"""
    state = checkpoint.get("model", checkpoint)
    inactive = {
        "out.0.W.weight", "out.0.W.bias", "out.1.weight",
        "out.1.bias", "out.3.W.weight", "out.3.W.bias",
    }
    model.load_state_dict({name: tensor for name, tensor in state.items() if name not in inactive})
