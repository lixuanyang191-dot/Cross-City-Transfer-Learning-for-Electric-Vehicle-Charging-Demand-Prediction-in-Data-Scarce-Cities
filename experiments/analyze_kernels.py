# -*- coding: utf-8 -*-
"""解剖三个空间算子：固定核到底长什么样、21 参数模型学到了什么。

1. 固定 LightGCN 的等效 5x5 线性核（解析计算，含自环）
2. chanmix 学到的 per-channel 混合权重（3 x 7），看它是否自己发现 prev_volume 不该平滑
3. CNN 第一层卷积核的空间剖面

用法:  python experiments/analyze_kernels.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from stable_gcn_mlp.model import build_grid_adjacency, normalised_adjacency

OUT = REPO / "outputs"
CHANNELS = ["poi", "road", "pop", "charger", "travel", "wait", "prev_volume"]
G = 15


def fixed_kernel(L: int = 3):
    """(1/L) * sum_k  A_norm^k  as a dense (N, N) operator."""
    adj = build_grid_adjacency(G)
    an = normalised_adjacency(adj, add_self_loops=True)
    op = torch.zeros_like(an)
    p = torch.eye(an.size(0))
    for _ in range(L):
        op += p / L
        p = an @ p
    return op


def kernel_at_center(op: torch.Tensor, radius: int = 3):
    """Extract the 5x5 (by radius) stencil around the centre cell."""
    c = (G // 2) * G + (G // 2)
    rows = []
    for dr in range(-radius, radius + 1):
        row = []
        for dc in range(-radius, radius + 1):
            r, col = G // 2 + dr, G // 2 + dc
            if 0 <= r < G and 0 <= col < G:
                row.append(float(op[c, r * G + col]))
            else:
                row.append(float("nan"))
        rows.append(row)
    return np.array(rows)


def show_kernel(k: np.ndarray, title: str):
    print(title)
    print("      " + "".join(f"{dc:+3d}" for dc in range(-(k.shape[1] // 2), k.shape[1] // 2 + 1)))
    for i, row in enumerate(k):
        dr = i - k.shape[0] // 2
        cells = "".join("   ." if np.isnan(v) else f"{v:4.0f}" for v in row * 1000)
        print(f"  {dr:+3d}  {cells}      (x1e-3)")
    print()


def analyze_chanmix(radius: int = 0, show_runs: int = 6):
    runs = sorted([p for p in OUT.iterdir() if p.name.startswith("three_chanmix_lightgcn_s")])
    if not runs:
        print("no chanmix runs yet")
        return
    print("=" * 92)
    print("chanmix_lightgcn 学到的混合权重：每通道在 E0（原始、未平滑）上的占比")
    print("  1.00 = 完全不平滑（等价于 sp_lightgcn 对 prev_volume 的处理）；0.33 = 均匀混合 = 固定核")
    print("=" * 92)
    print(f"{'run':<36}" + "".join(f"{c[:8]:>9}" for c in CHANNELS))
    agg = []
    for p in runs[:show_runs]:
        mp = p / "model.pt"
        if not mp.exists():
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        w = torch.softmax(ck["model"]["chan_logits"], dim=0).numpy()   # (L, F)
        agg.append(w)
        print(f"{p.name:<36}" + "".join(f"{w[0, j]:>9.3f}" for j in range(w.shape[1])))
    print()
    if agg:
        m = np.mean(agg, axis=0)
        print("按 seed 平均：")
        print(f"{'channel':<12}" + "".join(f"{f'E{k}':>9}" for k in range(m.shape[0])) + "    解读")
        for j, name in enumerate(CHANNELS):
            s0 = m[0, j]
            tag = ("几乎不平滑" if s0 > 0.8 else
                   "均匀混合(=固定核)" if abs(s0 - 1 / m.shape[0]) < 0.06 else "略偏 E0")
            print(f"{name:<12}" + "".join(f"{m[k, j]:>9.3f}" for k in range(m.shape[0])) + f"    {tag}")
        print()
        print("对照：sp_lightgcn 是硬编码 —— 前 6 个通道全走图，prev_volume 完全不走图(占比 1.00)。")
        print()


def analyze_cnn():
    runs = sorted([p for p in OUT.iterdir() if p.name.startswith("three_cnn_s")])
    if not runs:
        return
    print("=" * 78)
    print("CNN 第一层 3x3 卷积核（对输出通道取平均后再对输入通道取平均）")
    print("=" * 78)
    acc = []
    for p in runs:
        mp = p / "model.pt"
        if not mp.exists():
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        w1 = ck["model"]["cnn.0.weight"].numpy()       # (Cout, Cin, 3, 3)
        acc.append(w1.mean(axis=(0, 1)))
    if acc:
        k = np.mean(acc, axis=0)
        show_kernel(k, f"  平均 3x3 核（{len(acc)} 个 seed）：")
        print("  注：这是第一层、线性部分；第二层与 ReLU 之后还有混合，不能直接和上面的 5x5 比。")
        print()


if __name__ == "__main__":
    print()
    k = kernel_at_center(fixed_kernel(3))
    show_kernel(k, "固定 LightGCN 算子 (1/3)(I + A_norm + A_norm^2) 的中心 5x5 剖面，含自环：")
    s = k[k.shape[0] // 2]
    print("说明：数值已乘 1000。正交 1 跳 / 对角 2 跳 / 直线 2 跳 的比例 = "
          f"{s[2]:.1f} : {k[1, 1]:.1f} : {k[0, 2]:.1f}")
    print("对照你们机理模型 1/d（正交=1, 对角=0.71, 直线2跳=0.5）的相对比例：")
    base = s[2]
    print(f"  图上: 对角/正交 = {k[1, 1] / base:.2f}  直线2跳/正交 = {k[0, 2] / base:.2f}")
    print()
    analyze_chanmix()
    analyze_cnn()
