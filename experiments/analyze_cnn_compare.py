# -*- coding: utf-8 -*-
"""对比 cnn_res 在两种训练预算下的卷积核状态。

  组 A：25 epoch / grid 45  （gs45_cnn_res_s*）
  组 B：150 epoch / grid 45 （ep150_cnn_res_gs45_s*）

判据（若卷积真的开始学空间滤波，三者应当变化）：
  1. 各向异性残差 → 显著低于随机基线
  2. 跨 seed 核相关 → 显著 > 0
  3. ||cnn(x)||/||x|| → 显著上升
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT = REPO / "outputs"

GROUPS = [
    ("gs45_cnn_res_s", "A: 25 epoch"),
    ("ep150_cnn_res_gs45_s", "B: 150 epoch"),
]


def d4_orbit(k):
    rots = [np.rot90(k, i) for i in range(4)]
    f = np.fliplr(k)
    return rots + [np.rot90(f, i) for i in range(4)]


def anisotropy(k):
    sym = sum(d4_orbit(k)) / 8.0
    d = np.linalg.norm(k)
    return float(np.linalg.norm(k - sym) / d) if d > 1e-12 else 0.0


def ew_aniso(w):
    num = den = 0.0
    for co in range(w.shape[0]):
        for ci in range(w.shape[1]):
            k = w[co, ci]
            n = np.linalg.norm(k)
            num += anisotropy(k) * n
            den += n
    return num / den


def xavier_std(fi, fo):
    return (np.sqrt(6.0 / (fi + fo))) / np.sqrt(3.0)


def group_stats(prefix, label, rand_base):
    runs = sorted([p for p in OUT.iterdir()
                   if p.name.startswith(prefix) and (p / "model.pt").exists()])
    if not runs:
        return None
    out = {"label": label, "n": len(runs)}

    a1, a2, s1, s2, rat, best = [], [], [], [], [], []
    vecs = []
    for p in runs:
        ck = torch.load(p / "model.pt", map_location="cpu", weights_only=False)
        w1 = ck["model"]["cnn.0.weight"].numpy()
        w2 = ck["model"]["cnn.3.weight"].numpy()
        a1.append(ew_aniso(w1)); a2.append(ew_aniso(w2))
        s1.append(w1.std()); s2.append(w2.std())
        vecs.append(w1.mean(axis=0).ravel())
        mf = p / "metrics.json"
        if mf.exists():
            import json
            m = json.load(open(mf, encoding="utf-8"))
            best.append((m["history"]["best_epoch"], len(m["history"]["train_loss"]),
                         m["metrics"]["r2_all"]))
        # ||cnn(x)|| / ||x||
        from stable_gcn_mlp.config import Config
        from stable_gcn_mlp.model import GCNMLP
        from dataclasses import replace
        spec = ck.get("spec") or {}
        cfg = Config(gnn_type="cnn_res")
        cfg.cnn_channels = spec.get("cnn_channels", cfg.cnn_channels)
        cfg.data = replace(cfg.data, grid_size=spec.get("grid_size", 15))
        mm = GCNMLP(cfg.model_spec()); mm.load_state_dict(ck["model"]); mm.eval()
        torch.manual_seed(0)
        x = torch.randn(32, mm.n_cells, 7)
        with torch.no_grad():
            g = mm.grid_size
            h = x.reshape(-1, g, g, 7).permute(0, 3, 1, 2)
            o = mm.cnn(h)
            o = o.reshape(x.size(0), 7, g * g).permute(0, 2, 1)
            rat.append(float(o.norm() / x.norm()))

    V = np.stack(vecs)
    C = np.corrcoef(V)
    off = C[np.triu_indices(len(V), 1)] if len(V) > 1 else np.array([0.0])
    out.update(
        aniso1=float(np.mean(a1)), aniso2=float(np.mean(a2)),
        corr=float(off.mean()), corr_min=float(off.min()), corr_max=float(off.max()),
        std1=float(np.mean(s1)), std2=float(np.mean(s2)),
        ratio=float(np.mean(rat)), ratio_min=float(np.min(rat)), ratio_max=float(np.max(rat)),
        best=best, rand=rand_base,
    )
    return out


def main():
    rng = np.random.default_rng(0)
    rand = np.array([ew_aniso(rng.normal(size=(8, 7, 3, 3))) for _ in range(3000)])

    print("=" * 100)
    print("随机 N(0,1) 核基线")
    print("=" * 100)
    print(f"  各向异性：mean={rand.mean():.4f}  95%区间=[{np.percentile(rand,2.5):.4f}, "
          f"{np.percentile(rand,97.5):.4f}]  sd={rand.std():.4f}")
    print(f"  Xavier 理论 std：L1={xavier_std(7*9,8*9):.4f}  L2={xavier_std(8*9,8*9):.4f}")
    print()
    print("  参照：固定 LightGCN 核的各向异性 = 0.000000（D4 精确对称）")
    print()

    res = [g for g in (group_stats(p, l, rand) for p, l in GROUPS) if g]
    print("=" * 100)
    print(f"{'指标':<34}" + "".join(f"{r['label']:>22}" for r in res))
    print("=" * 100)
    rows = [
        ("run 数", "n", "{}"),
        ("第一层 各向异性", "aniso1", "{:.4f}"),
        ("第二层 各向异性", "aniso2", "{:.4f}"),
        ("距随机基线的 σ 数", None, "{:+.2f}"),
        ("跨 seed 核相关（均值）", "corr", "{:+.4f}"),
        ("跨 seed 核相关（范围）", None, "{}"),
        ("L1 权重 std", "std1", "{:.4f}"),
        ("L1 std / Xavier std", None, "{:.2f}"),
        ("‖cnn(x)‖/‖x‖ 均值", "ratio", "{:.4f}"),
        ("‖cnn(x)‖/‖x‖ 范围", None, "{}"),
        ("best_epoch / epochs", None, "{}"),
        ("R2_all", None, "{}"),
    ]
    for name, key, fmt in rows:
        line = f"{name:<34}"
        for r in res:
            if key:
                line += f"{fmt.format(r[key]):>22}"
            elif name.startswith("距随机基线"):
                line += f"{fmt.format((r['aniso1']-rand.mean())/rand.std()):>22}"
            elif name.startswith("跨 seed 核相关（范围"):
                line += f"{'[%+.2f, %+.2f]' % (r['corr_min'], r['corr_max']):>22}"
            elif name.startswith("L1 std /"):
                line += f"{fmt.format(r['std1']/xavier_std(7*9,8*9)):>22}"
            elif name.startswith("‖cnn(x)‖/‖x‖ 范围"):
                line += f"{'[%.3f, %.3f]' % (r['ratio_min'], r['ratio_max']):>22}"
            elif name.startswith("best_epoch"):
                b = r["best"]
                line += f"{'%s/%s' % (b[0][0], b[0][1]) if b else '-':>22}"
            elif name == "R2_all":
                b = r["best"]
                line += f"{'%.5f' % b[0][2] if b else '-':>22}"
            else:
                line += f"{'-':>22}"
        print(line)
    print()
    print("判据：若组 B 的 (1) 各向异性显著低于随机基线 (2) 跨 seed 相关 > 0.5 "
          "(3) ‖cnn(x)‖/‖x‖ 显著上升，则卷积开始学到空间滤波。")


if __name__ == "__main__":
    main()
