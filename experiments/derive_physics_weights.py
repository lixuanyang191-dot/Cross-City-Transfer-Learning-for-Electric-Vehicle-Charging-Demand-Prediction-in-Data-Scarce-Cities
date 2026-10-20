# -*- coding: utf-8 -*-
"""如果空间算子不学，那它"应该"长什么样？按 §2.1.3 的 1/d 衰减反推混合权重。

背景
----
LightGCN 的 E0/E1/E2 分别对应 0 / 1 / 2 跳。混合权重 (w0,w1,w2) 决定：
  * 平滑强度  —— w0 与 (w1+w2) 的比例
  * 径向衰减形状 —— w1 : w2

前面已实测：固定等权 (1/3,1/3,1/3) 的等效核，对角/正交 = 0.29、直线2跳/正交 = 0.14，
而机理模型按 1/d 应当是 0.71 / 0.50 —— **衰减陡了 2.5~3.5 倍**。

本脚本数值求解：在给定平滑强度的前提下，什么样的 (w1,w2) 能让等效核的
径向衰减最接近 1/d。这就是"手动指定 chanmix 权重"的解析版本。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from stable_gcn_mlp.model import build_grid_adjacency, normalised_adjacency  # noqa: E402

G = 15
C = (G // 2) * G + (G // 2)


def stencil(op: torch.Tensor, radius: int = 2):
    k = np.zeros((2 * radius + 1, 2 * radius + 1))
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            r, col = G // 2 + dr, G // 2 + dc
            k[dr + radius, dc + radius] = float(op[C, r * G + col])
    return k


def profile(k, radius=2):
    """返回 (中心, 正交1跳, 对角1跳, 直线2跳)。k 已居中。"""
    m = radius
    return (float(k[m, m]),
            float((k[m - 1, m] + k[m + 1, m] + k[m, m - 1] + k[m, m + 1]) / 4),
            float((k[m - 1, m - 1] + k[m - 1, m + 1] + k[m + 1, m - 1] + k[m + 1, m + 1]) / 4),
            float((k[m - 2, m] + k[m + 2, m] + k[m, m - 2] + k[m, m + 2]) / 4))


def main():
    an = normalised_adjacency(build_grid_adjacency(G), add_self_loops=True)
    I = torch.eye(an.size(0))

    K1 = stencil(an)                    # 1 次传播
    K2 = stencil(an @ an)               # 2 次传播
    K0 = stencil(I)
    print("=" * 88)
    print("单步算子的 5x5 剖面（×1e-3，已含自环）")
    print("=" * 88)
    for name, k, w in (("E0 = I", K0, None), ("E1 = A_norm", K1, an), ("E2 = A_norm^2", K2, an @ an)):
        c, o1, d1, s2 = profile(k)
        print(f"  {name:<14} 中心={c*1000:8.2f} 正交1跳={o1*1000:7.2f} "
              f"对角={d1*1000:7.2f} 直线2跳={s2*1000:7.2f}   行和={float(w.sum(-1).mean() if w is not None else 1):.3f}")
    print()

    # 目标：1/d 衰减（正交 1.0 / 对角 0.707 / 直线2跳 0.5）
    T_ORTH, T_DIAG, T_S2 = 1.0, 1 / np.sqrt(2), 0.5

    def kernel_metrics(w1, w2):
        k = w1 * K1 + w2 * K2
        c, o1, d1, s2 = profile(k)
        if abs(o1) < 1e-15:
            return None
        return o1, d1 / o1, s2 / o1

    best = None
    for w1 in np.linspace(0.0, 1.0, 201):
        for w2 in np.linspace(0.0, 1.0, 201):
            m = kernel_metrics(w1, w2)
            if m is None:
                continue
            _, rd, rs = m
            err = (rd - T_DIAG) ** 2 + (rs - T_S2) ** 2
            if best is None or err < best[0]:
                best = (err, w1, w2, rd, rs)
    err, BW1, BW2, rd, rs = best
    print("=" * 88)
    print("在 w0=0、w1+w2=1 的约束下，最接近 1/d 衰减的混合权重")
    print("=" * 88)
    print(f"  w1(E1) = {BW1:.3f}   w2(E2) = {BW2:.3f}      （w0 = 0）")
    print(f"  得到的 对角/正交 = {rd:.3f}  （目标 {T_DIAG:.3f}）")
    print(f"  得到的 直线2跳/正交 = {rs:.3f}  （目标 {T_S2:.3f}）")
    k = BW1 * K1 + BW2 * K2
    c, o1, d1, s2 = profile(k)
    print(f"  剖面（归一化到中心=1）: 中心=1.000 正交={o1/c:.3f} 对角={d1/c:.3f} 直线2跳={s2/c:.3f}")
    print()
    print("  对照：等权 (1/3,1/3,1/3) 的三层混合 ——")
    ke = (K0 + K1 + K2) / 3
    c, o1, d1, s2 = profile(ke)
    print(f"        中心=1.000 正交={o1/c:.3f} 对角={d1/c:.3f} 直线2跳={s2/c:.3f}"
          f"   （对角/正交={d1/o1:.3f}，直线2跳/正交={s2/o1:.3f}）")
    print()
    print("=" * 88)
    print("可达范围：4 邻域网格上，混合权重能调出什么样的径向形状？")
    print("=" * 88)
    print("  记 t = w1/(w1+w2)，则（归一化到正交1跳=1）：")
    print(f"{'w1/(w1+w2)':>12}{'对角/正交':>12}{'直线2跳/正交':>14}{'中心/正交':>12}")
    for t in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        w1, w2 = t, 1 - t
        k = w1 * K1 + w2 * K2
        c, o1, d1, s2 = profile(k)
        if abs(o1) < 1e-15:
            continue
        print(f"{t:>12.2f}{d1/o1:>12.3f}{s2/o1:>14.3f}{c/o1:>12.3f}")
    print()
    print(f"  目标（1/d）：对角/正交={T_DIAG:.3f}  直线2跳/正交={T_S2:.3f}")
    print("  ⇒ 注意 w1=0（纯 E2）时 直线2跳/正交 恰好 =0.500（达标），但 对角/正交 =1.000（超标）")
    print("  ⇒ 4 邻域格上**无法同时满足**这两个比值：对角只能经 2 跳到达，")
    print("     其与正交的比例被图结构锁死，调混合权重改不了径向形状。")
    print("     要修径向形状必须换图（8 邻域加权邻接，正交 1 / 对角 1/sqrt2）。")
    print()
    print("=" * 88)
    print("所以『手动指定 chanmix 权重』能做到和不能做到什么")
    print("=" * 88)
    print("  ✓ 能：逐通道指定**平滑强度** w0 : (w1+w2) —— 例如 prev_volume 取 w0=1 完全不平滑")
    print("  ✗ 不能：修**径向衰减形状** —— 那由 4 邻域图结构决定")
    print(f"  最优折中（w0=0, w1={BW1:.3f}, w2={BW2:.3f}）：对角/正交={rd:.3f}，直线2跳/正交={rs:.3f}")


if __name__ == "__main__":
    main()
