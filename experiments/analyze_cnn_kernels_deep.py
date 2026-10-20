# -*- coding: utf-8 -*-
"""cnn_res 卷积核的深入检验：是真学到了方向结构，还是只是没动过的噪声？

四个检验
--------
1. 各向异性 vs 随机核基线
   随机高斯 3x3 本身就几乎不满足 D4 对称，所以必须先知道"随机噪声"的各向异性是多少。
   如果 CNN 的数值与随机基线接近，就说明它没有学到任何对称结构。

2. 跨 seed 相关性
   数据相同，若模型真学到了某个空间先验，不同 seed 应当收敛到相似的核。
   相关性≈0 ⇒ 核只是各自独立的噪声。

3. 权重幅度 vs 初始化尺度
   Xavier-uniform 初始化下 conv 权重的理论 std，与训练后实测 std 比较。

4. CNN 分支相对残差的贡献
   ||cnn(x)|| / ||x||（特征已标准化，用 N(0,1) 输入即可代表）。
   比值 << 1 ⇒ 残差路径主导，卷积基本被忽略。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT = REPO / "outputs"


def d4_orbit(k):
    rots = [np.rot90(k, i) for i in range(4)]
    f = np.fliplr(k)
    return rots + [np.rot90(f, i) for i in range(4)]


def anisotropy(k):
    sym = sum(d4_orbit(k)) / 8.0
    d = np.linalg.norm(k)
    return float(np.linalg.norm(k - sym) / d) if d > 1e-12 else 0.0


def energy_weighted_anisotropy(w):
    num = den = 0.0
    for co in range(w.shape[0]):
        for ci in range(w.shape[1]):
            k = w[co, ci]
            n = np.linalg.norm(k)
            num += anisotropy(k) * n
            den += n
    return num / den


def xavier_std(fan_in, fan_out):
    bound = np.sqrt(6.0 / (fan_in + fan_out))
    return bound / np.sqrt(3.0)      # U(-b,b) 的 std


def main():
    runs = sorted([p for p in OUT.iterdir()
                   if p.name.startswith("gs45_cnn_res_s") and (p / "model.pt").exists()])
    if not runs:
        print("no cnn_res runs")
        return
    print(f"样本：{len(runs)} 个 cnn_res run @ grid 45\n")

    # ---------- 1. 随机核基线 ----------
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(3000):
        w = rng.normal(size=(8, 7, 3, 3))
        rand.append(energy_weighted_anisotropy(w))
    rand = np.array(rand)
    print("=" * 88)
    print("检验 1：各向异性 vs 随机核基线")
    print("=" * 88)
    print(f"  随机 N(0,1) 核的各向异性：mean={rand.mean():.4f}  "
          f"2.5%={np.percentile(rand,2.5):.4f}  97.5%={np.percentile(rand,97.5):.4f}")
    learned1, learned2 = [], []
    for p in runs:
        ck = torch.load(p / "model.pt", map_location="cpu", weights_only=False)
        learned1.append(energy_weighted_anisotropy(ck["model"]["cnn.0.weight"].numpy()))
        learned2.append(energy_weighted_anisotropy(ck["model"]["cnn.3.weight"].numpy()))
    print(f"  cnn_res 第一层：mean={np.mean(learned1):.4f}")
    print(f"  cnn_res 第二层：mean={np.mean(learned2):.4f}")
    z1 = (np.mean(learned1) - rand.mean()) / rand.std()
    print(f"  ⇒ 与随机基线的差距 = {z1:+.2f} 个随机标准差"
          f"（|z|<2 表示无法与噪声区分）")
    print()

    # ---------- 2. 跨 seed 相关 ----------
    print("=" * 88)
    print("检验 2：跨 seed 的核相似度（同数据下若学到真实空间先验，应显著正相关）")
    print("=" * 88)
    vecs = []
    for p in runs:
        ck = torch.load(p / "model.pt", map_location="cpu", weights_only=False)
        w = ck["model"]["cnn.0.weight"].numpy()
        vecs.append(w.mean(axis=0).ravel())        # 对输出通道平均 -> (7*9,)
    V = np.stack(vecs)
    C = np.corrcoef(V)
    off = C[np.triu_indices(len(V), 1)]
    print(f"  两两相关系数：mean={off.mean():+.4f}  min={off.min():+.4f}  max={off.max():+.4f}")
    print(f"  n_pairs={len(off)}")
    print("  ⇒ 接近 0 表示各 seed 学到的核互不相关（即噪声主导）")
    print()

    # ---------- 3. 权重幅度 vs 初始化 ----------
    print("=" * 88)
    print("检验 3：权重幅度 vs Xavier 初始化尺度")
    print("=" * 88)
    s1 = xavier_std(7 * 9, 8 * 9)
    s2 = xavier_std(8 * 9, 8 * 9)
    ck = torch.load(runs[0] / "model.pt", map_location="cpu", weights_only=False)
    w1 = ck["model"]["cnn.0.weight"].numpy().std()
    w2 = ck["model"]["cnn.3.weight"].numpy().std()
    print(f"  第一层 实测 std={w1:.4f}   Xavier(U) 理论 std={s1:.4f}   比值={w1/s1:.2f}")
    print(f"  第二层 实测 std={w2:.4f}   Xavier(U) 理论 std={s2:.4f}   比值={w2/s2:.2f}")
    print("  ⇒ 比值≈1 说明权重仍停留在初始化量级附近")
    print()

    # ---------- 4. CNN 分支 vs 残差 ----------
    print("=" * 88)
    print("检验 4：CNN 分支相对残差路径的贡献  ||cnn(x)|| / ||x||")
    print("=" * 88)
    from stable_gcn_mlp.config import Config
    from stable_gcn_mlp.model import GCNMLP
    torch.manual_seed(0)
    x = torch.randn(64, 2025, 7)
    ratios = []
    for p in runs:
        ck = torch.load(p / "model.pt", map_location="cpu", weights_only=False)
        spec = ck.get("spec")
        cfg = Config(gnn_type="cnn_res")
        if spec:
            from dataclasses import replace
            cfg.gcn_hidden_dim = spec.get("gcn_hidden_dim", cfg.gcn_hidden_dim)
            cfg.cnn_channels = spec.get("cnn_channels", cfg.cnn_channels)
            cfg.lightgcn_layers = spec.get("lightgcn_layers", cfg.lightgcn_layers)
            cfg.data = replace(cfg.data, grid_size=spec.get("grid_size", 15))
        m = GCNMLP(cfg.model_spec())
        m.load_state_dict(ck["model"])
        m.eval()
        with torch.no_grad():
            g = m.grid_size
            f = x.size(-1)
            h = x.reshape(-1, g, g, f).permute(0, 3, 1, 2)
            out = m.cnn(h)
            out = out.reshape(x.size(0), f, g * g).permute(0, 2, 1)
            ratios.append(float(out.norm() / x.norm()))
    print(f"  ||cnn(x)||/||x||: mean={np.mean(ratios):.4f}  "
          f"min={min(ratios):.4f}  max={max(ratios):.4f}")
    print("  ⇒ 远小于 1 表示卷积的输出被残差淹没，模型实际等价于『几乎不做空间处理』")
    print()


if __name__ == "__main__":
    main()
