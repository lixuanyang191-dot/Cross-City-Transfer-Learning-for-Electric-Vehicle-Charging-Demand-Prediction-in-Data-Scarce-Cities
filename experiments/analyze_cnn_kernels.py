# -*- coding: utf-8 -*-
"""解剖 cnn_res 学到的卷积核：它到底学出了各向异性吗？

方法
----
3x3 核在 D4 群（4 个旋转 + 4 个镜像，共 8 个元素）作用下，不变子空间的维数是 3：
中心 1 个、四条边中点 1 个轨道、四个角 1 个轨道。

  各向同性部分 = 核在 D4 上的平均（即"只保留中心/边/角"的径向形状）
  各向异性残差 = ||k - 平均|| / ||k||

另一个更有针对性的量：左右/上下不对称。它直接回答"有没有方向偏好"。

对照：固定 LightGCN 的核由网格几何决定，D4 对称性**精确成立**（各向异性 = 0）。

用法: python experiments/analyze_cnn_kernels.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT = REPO / "outputs"


def d4_orbit(k: np.ndarray):
    """返回 k 在 D4 下的 8 个像（4 旋转 + 4 镜像旋转）。"""
    rots = [np.rot90(k, i) for i in range(4)]
    f = np.fliplr(k)
    refs = [np.rot90(f, i) for i in range(4)]
    return rots + refs


def anisotropy(k: np.ndarray) -> float:
    """偏离 D4 不变子空间的相对能量。"""
    orb = d4_orbit(k)
    sym = sum(orb) / 8.0
    denom = np.linalg.norm(k)
    return float(np.linalg.norm(k - sym) / denom) if denom > 1e-12 else 0.0


def radial_profile(k: np.ndarray):
    """中心 / 边中点均值 / 角均值。"""
    return (float(k[1, 1]),
            float((k[0, 1] + k[1, 0] + k[1, 2] + k[2, 1]) / 4.0),
            float((k[0, 0] + k[0, 2] + k[2, 0] + k[2, 2]) / 4.0))


def axis_asym(k: np.ndarray):
    """左右不对称 与 上下不对称（有符号）。"""
    lr = float(k[1, 0] - k[1, 2])       # 左 - 右
    ud = float(k[0, 1] - k[2, 1])       # 上 - 下
    scale = float(np.abs(k).mean()) or 1.0
    return lr / scale, ud / scale


def fixed_kernel_stencil(L: int = 3, g: int = 15):
    """固定 LightGCN 算子的中心 3x3 剖面（含自环），用于对照。"""
    from stable_gcn_mlp.model import build_grid_adjacency, normalised_adjacency
    an = normalised_adjacency(build_grid_adjacency(g), add_self_loops=True)
    op = torch.zeros_like(an)
    p = torch.eye(an.size(0))
    for _ in range(L):
        op += p / L
        p = an @ p
    c = (g // 2) * g + (g // 2)
    k = np.zeros((3, 3))
    for dr in range(-1, 2):
        for dc in range(-1, 2):
            r, col = g // 2 + dr, g // 2 + dc
            k[dr + 1, dc + 1] = float(op[c, r * g + col])
    return k


def load_conv(model_pt: Path, key: str) -> np.ndarray:
    ck = torch.load(model_pt, map_location="cpu", weights_only=False)
    return ck["model"][key].numpy()


def set_rng():
    pass


def main():
    print("=" * 96)
    print("对照：固定 LightGCN 算子的 3x3 剖面（含自环，L=3）")
    print("=" * 96)
    kf = fixed_kernel_stencil(3, 15)
    print(np.array2string(kf * 1000, precision=1, suppress_small=True))
    print(f"  各向异性残差 = {anisotropy(kf):.6f}   （D4 对称 ⇒ 应为 0）")
    print(f"  径向: 中心={kf[1,1]*1000:.1f} 边={kf[0,1]*1000:.1f} 角={kf[0,0]*1000:.1f} (x1e-3)")
    print()

    runs = sorted([p for p in OUT.iterdir()
                   if p.name.startswith("gs45_cnn_res_s") and (p / "model.pt").exists()])
    if not runs:
        runs = sorted([p for p in OUT.iterdir()
                       if "cnn_res_s" in p.name and (p / "model.pt").exists()])
    if not runs:
        print("没找到 cnn_res 的 model.pt")
        return

    print("=" * 96)
    print(f"cnn_res 第一层 3x3 核（{len(runs)} 个 run）")
    print("=" * 96)
    print(f"{'run':<24}{'层':<5}{'各向异性':>10}{'|lr|':>9}{'|ud|':>9}"
          f"{'中心':>9}{'边':>9}{'角':>9}")
    aniso1, aniso2, prof1 = [], [], []
    for p in runs:
        for key, tag in (("cnn.0.weight", "L1"), ("cnn.3.weight", "L2")):
            try:
                w = load_conv(p / "model.pt", key)
            except KeyError:
                continue
            # w: (Cout, Cin, 3, 3) —— 逐 (cout,cin) 计算再按能量加权平均
            a_vals, lr_vals, ud_vals = [], [], []
            for co in range(w.shape[0]):
                for ci in range(w.shape[1]):
                    k = w[co, ci]
                    n = np.linalg.norm(k)
                    a_vals.append(anisotropy(k) * n)
                    l, u = axis_asym(k)
                    lr_vals.append(abs(l) * n)
                    ud_vals.append(abs(u) * n)
            tot = sum(np.linalg.norm(w[co, ci])
                      for co in range(w.shape[0]) for ci in range(w.shape[1]))
            a = sum(a_vals) / tot
            l = sum(lr_vals) / tot
            u = sum(ud_vals) / tot
            if tag == "L1":
                # 径向剖面：把所有 (cout,cin) 的核按输入通道分组平均
                prof1.append(w.mean(axis=0))   # (Cin,3,3)
                aniso1.append(a)
            else:
                aniso2.append(a)
            c, e, g = radial_profile(w.mean(axis=(0, 1)))
            print(f"{p.name:<24}{tag:<5}{a:>10.3f}{l:>9.3f}{u:>9.3f}"
                  f"{c:>9.3f}{e:>9.3f}{g:>9.3f}")

    def stat(xs, name):
        if not xs:
            return
        xs = np.array(xs)
        print(f"  {name}: mean={xs.mean():.4f}  std={xs.std(ddof=1) if len(xs)>1 else 0:.4f}  "
              f"min={xs.min():.4f}  max={xs.max():.4f}")
    print()
    stat(aniso1, "第一层 各向异性残差")
    stat(aniso2, "第二层 各向异性残差")
    print("  解读：0 = 完全 D4 对称（各向同性）；1 = 完全各向异性。")
    print()

    if prof1:
        m = np.mean(prof1, axis=0)   # (Cin, 3, 3)
        names = ["poi", "road", "pop", "charger", "travel", "wait", "prev_volume"]
        print("=" * 96)
        print("第一层按输入通道的 3x3 核（对输出通道取平均）")
        print("=" * 96)
        for ci in range(m.shape[0]):
            k = m[ci]
            c, e, g = radial_profile(k)
            print(f"  {names[ci] if ci < len(names) else ci:<12}"
                  f"  中心={c:+.3f} 边={e:+.3f} 角={g:+.3f}   "
                  f"各向异性={anisotropy(k):.3f}")
        print()
        print("  若某个通道的 中心≈边≈角，说明它对该通道几乎不做空间平滑。")
        print()


if __name__ == "__main__":
    main()
