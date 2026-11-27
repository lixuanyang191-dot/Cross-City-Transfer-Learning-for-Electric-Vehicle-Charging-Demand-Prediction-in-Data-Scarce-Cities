# -*- coding: utf-8 -*-
"""用仓库管线重新生成论文 Fig.2（空间分布 3x3 热力图）为 SVG。

数据来源：outputs/tr_timing_lightgcn/predictions.npz
  —— 5 源城(LOA,AMS,JHB,MEL,SPO) → 目标城 SZH，2% 微调预算，
     LightGCN，400 小时窗口（train 280 / val 40 / test 80）。
  y_true_raw / y_pred_finetune 形状均为 (80, 225)，reshape 成 (15,15)。

版式对齐原图：3 行（Hour 0 / 40 / 79）× 3 列（Actual / Predicted / Error），
每个子图自带 colorbar，误差列用发散色标。

注意：不覆盖原 image2.png，只新增 image2.svg 与 image2_regen.png（供人工比对）。
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = r"D:\SRTP-参与\会议\论文-最终\figures"
NPZ = os.path.join(REPO, "outputs", "tr_timing_lightgcn", "predictions.npz")

G = 15
HOURS = [0, 40, 79]
CMAP_SIG = "YlOrRd"
CMAP_ERR = "RdBu_r"

matplotlib.rcParams["svg.fonttype"] = "path"


def main() -> None:
    z = np.load(NPZ)
    y_true = z["y_true_raw"]        # (80, 225) 原始需求
    y_pred = z["y_pred_finetune"]   # (80, 225)
    hours_idx = z["hours"]
    print("测试窗口 %d 小时；需求范围 %.1f ~ %.1f" % (y_true.shape[0], y_true.min(), y_true.max()))
    print("使用的 hour 索引:", [int(hours_idx[i]) for i in HOURS])

    fig, axes = plt.subplots(3, 3, figsize=(11.0, 10.2), dpi=150)

    # 前两列共享同一色标范围，便于横向比较
    vmax = float(max(y_true[HOURS].max(), y_pred[HOURS].max()))
    vmin = 0.0
    # 误差列三行共用同一尺度，否则无法跨小时比较
    emax_shared = float(np.abs(y_true[HOURS] - y_pred[HOURS]).max()) or 1.0

    for r, h in enumerate(HOURS):
        a = y_true[h].reshape(G, G)
        p = y_pred[h].reshape(G, G)
        e = a - p                      # 正 = 低估

        panels = [
            (a, "Actual", CMAP_SIG, (vmin, vmax)),
            (p, "Predicted", CMAP_SIG, (vmin, vmax)),
            (e, "Error", CMAP_ERR, (-emax_shared, emax_shared)),
        ]
        for c, (M, tag, cm, lim) in enumerate(panels):
            ax = axes[r, c]
            # pcolormesh 而不是 imshow：imshow 在 SVG 里会内嵌一张位图，
            # pcolormesh 每格输出矢量路径，才是真正的可缩放矢量图。
            im = ax.pcolormesh(np.arange(G + 1), np.arange(G + 1), M,
                               cmap=cm, vmin=lim[0], vmax=lim[1],
                               shading="flat", edgecolors="none")
            ax.set_xlim(0, G)
            ax.set_ylim(0, G)
            ax.set_aspect("equal")
            ax.set_title("Hour %d - %s" % (h, tag), fontsize=10)
            ax.set_xlabel("grid column", fontsize=9)
            if c == 0:
                ax.set_ylabel("grid row", fontsize=9)
            # 刻度落在格子中心，与原来 imshow 的约定一致
            tk = np.arange(0, G, 2)
            ax.set_xticks(tk + 0.5)
            ax.set_xticklabels([str(t) for t in tk])
            ax.set_yticks(tk + 0.5)
            ax.set_yticklabels([str(t) for t in tk])
            ax.tick_params(labelsize=8)
            div = make_axes_locatable(ax)
            cax = div.append_axes("right", size="5%", pad=0.05)
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=7)

    fig.suptitle("Spatial distribution: actual demand, predicted demand, and prediction error "
                 "(LightGCN fine-tune, SZH)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    svg = os.path.join(FIGDIR, "image2.svg")
    png = os.path.join(FIGDIR, "image2_regen.png")
    fig.savefig(svg, format="svg")
    fig.savefig(png, dpi=150)
    plt.close(fig)

    for p in (svg, png):
        print("saved %-70s %8.1f KB" % (p, os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
