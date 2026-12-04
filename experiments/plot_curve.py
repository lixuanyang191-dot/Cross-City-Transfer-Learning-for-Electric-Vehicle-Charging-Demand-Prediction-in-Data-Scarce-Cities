# -*- coding: utf-8 -*-
"""绘制「路线测量数量 vs 预测精度」曲线。

横轴：构建图所用的路线通行时长测量次数（0 = 完全不用该数据）
纵轴：R² / MAE / RMSE
数据点：每个测量量下 6 个种子 x 若干次随机抽样，画均值与标准差
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HOME = os.path.dirname(os.path.abspath(__file__))
RESULT = r"E:\SRTP参与-重做\用户模型神经网络\three_networks\experiments\curve_results.json"
OUTDIR = r"E:\SRTP参与-重做\用户模型神经网络\three_networks\experiments\figures"

# 中文字体
for f in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
plt.rcParams["axes.unicode_minus"] = False


def main():
    rows = [r for r in json.load(open(RESULT, encoding="utf-8")) if "metrics" in r]
    G = defaultdict(list)
    for r in rows:
        G[r["measurements"]].append(r["metrics"])

    xs = sorted(G)
    # 0 无法画在对数轴上，用 1 的位置表示并单独标注
    def pos(m):
        return 1.0 if m == 0 else float(m)

    r2 = np.array([np.mean([m["r2_all"] for m in G[m]]) for m in xs])
    r2s = np.array([np.std([m["r2_all"] for m in G[m]], ddof=1) for m in xs])
    mae = np.array([np.mean([m["mae_all"] for m in G[m]]) for m in xs])
    maes = np.array([np.std([m["mae_all"] for m in G[m]], ddof=1) for m in xs])
    rmse = np.array([np.mean([m["rmse_all"] for m in G[m]]) for m in xs])
    rmses = np.array([np.std([m["rmse_all"] for m in G[m]], ddof=1) for m in xs])
    n = [len(G[m]) for m in xs]

    xp = np.array([pos(m) for m in xs])
    zero_mask = np.array([m == 0 for m in xs])

    os.makedirs(OUTDIR, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    specs = [
        (r2, r2s, "R²", "R² (测试集)", axes[0]),
        (mae, maes, "MAE", "MAE (辆/小时)", axes[1]),
        (rmse, rmses, "RMSE", "RMSE (辆/小时)", axes[2]),
    ]
    for vals, errs, name, ylab, ax in specs:
        # 非零部分
        m = ~zero_mask
        ax.errorbar(xp[m], vals[m], yerr=errs[m], marker="o", ms=5, lw=1.8,
                    capsize=3, label="加权图（真实通行时长）", color="#1f77b4")
        # 零点用横线表示
        if zero_mask.any():
            z = vals[zero_mask][0]
            ax.axhline(z, ls="--", lw=1.4, color="#d62728",
                       label="不用通行时长（均匀权重）")
            ax.annotate("0 次", (xp[0], z), textcoords="offset points",
                        xytext=(6, 8), color="#d62728", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("构建图所用的路线通行时长测量次数")
        ax.set_ylabel(ylab)
        ax.set_title(name)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9, loc="best")

    # 在第一个子图上标注收敛点
    ax = axes[0]
    if 174 in xs:
        i = xs.index(174)
        ax.annotate(f"174 次已达\n{r2[i]:.5f}",
                    xy=(174, r2[i]), xytext=(260, r2[i] - 0.004),
                    arrowprops=dict(arrowstyle="->", color="#2ca02c"),
                    color="#2ca02c", fontsize=9)

    fig.suptitle("路线通行时长数据量对图质量与预测精度的影响（SZH，6 个种子）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(OUTDIR, "curve_vs_measurements.png")
    fig.savefig(p, dpi=150)
    fig.savefig(os.path.join(OUTDIR, "curve_vs_measurements.svg"), format="svg")
    plt.close(fig)
    print("已保存", p)

    # 单独一张：只画 R²，放大纵轴
    fig, ax = plt.subplots(figsize=(9, 5.5))
    m = ~zero_mask
    ax.errorbar(xp[m], r2[m], yerr=r2s[m], marker="o", ms=6, lw=2,
                capsize=4, color="#1f77b4", label="加权图")
    if zero_mask.any():
        ax.axhline(r2[zero_mask][0], ls="--", lw=1.5, color="#d62728",
                   label=f"不用通行时长（R²={r2[zero_mask][0]:.5f}）")
    ax.set_xscale("log")
    ax.set_xlabel("构建图所用的路线通行时长测量次数")
    ax.set_ylabel("R²")
    ax.set_title("R² 随测量数据量的变化（SZH）")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    p2 = os.path.join(OUTDIR, "curve_r2_only.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print("已保存", p2)

    print()
    print("数据表：")
    print(f"{'测量次数':>10}{'runs':>6}{'R2':>10}{'MAE':>10}{'RMSE':>10}")
    for i, mval in enumerate(xs):
        print(f"{mval:>10}{n[i]:>6}{r2[i]:>10.5f}{mae[i]:>10.2f}{rmse[i]:>10.1f}")


if __name__ == "__main__":
    main()
