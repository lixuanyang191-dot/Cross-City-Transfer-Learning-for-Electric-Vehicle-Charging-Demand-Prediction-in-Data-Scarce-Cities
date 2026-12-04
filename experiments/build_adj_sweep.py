# -*- coding: utf-8 -*-
"""按「用了多少个快照（=多少组通行时长测量）」构建一系列加权图。

每个快照包含 174 条边的通行时长，因此 N 个快照 = N x 174 次路线测量。
N 从 0（完全不用通行时长，即均匀权重）一直加到全部 116 个快照。

为消除「恰好选中哪几个快照」的影响，每个 N 都取 DRAWS 次独立随机子集。
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

HOME = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HOME, "conn_data", "szh_hourly")
OUT = os.path.join(HOME, "adjacency_sweep")
G = 15

NS = [1, 2, 4, 8, 16, 32, 64, 116]
DRAWS = 3


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        m = re.match(r"(\d{8})_(\d{2})\.json", os.path.basename(f))
        if not m or m.group(1) < "20261130":
            continue
        d = json.load(open(f, encoding="utf-8"))
        if "edges" not in d:
            continue
        R = {}
        for e in d["edges"]:
            if not e.get("ok"):
                continue
            ek = tuple(sorted([(e["r1"], e["c1"]), (e["r2"], e["c2"])]))
            R.setdefault(ek, e["dur_s"])
        data[(m.group(1), int(m.group(2)))] = R
    return data


def main():
    data = load()
    keys = sorted(data)
    print(f"可用快照 {len(keys)} 个（11-30 起）：{keys[0]} … {keys[-1]}")

    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    n_edges = len(common)
    print(f"共同边 {n_edges} 条，单快照 = {n_edges} 次路线测量")

    os.makedirs(OUT, exist_ok=True)
    n_cell = G * G
    meta = []

    for N in NS:
        n_eff = min(N, len(keys))
        for draw in range(DRAWS):
            rng = np.random.default_rng(7000 + draw * 97 + N)
            pick = rng.choice(len(keys), size=n_eff, replace=False)
            sel = [keys[i] for i in sorted(pick)]
            A = np.zeros((n_cell, n_cell), dtype=np.float32)
            for ek in common:
                vals = [1.0 / data[k][ek] for k in sel if ek in data[k]]
                if not vals:
                    continue
                w = float(np.mean(vals))
                (r1, c1), (r2, c2) = ek
                i, j = r1 * G + c1, r2 * G + c2
                A[i, j] = A[j, i] = w
            v = A[A > 0]
            A = A / v.mean()
            name = f"adj_N{N:03d}_d{draw}_g{G}.npz"
            np.savez_compressed(os.path.join(OUT, name), adj=A)
            meta.append(dict(N=n_eff, draw=draw, file=name,
                             measurements=int(n_eff * n_edges),
                             weight_cv=float(v.std() / v.mean()),
                             edges=int((A > 0).sum() // 2)))
            print(f"  N={n_eff:3d} draw={draw}  测量 {n_eff*n_edges:6d} 次  "
                  f"边 {int((A>0).sum()//2)}  权重CV {v.std()/v.mean():.3f}  -> {name}")

    # N=0：完全不用通行时长（均匀权重）
    uni = np.zeros((n_cell, n_cell), dtype=np.float32)
    for ek in common:
        (r1, c1), (r2, c2) = ek
        i, j = r1 * G + c1, r2 * G + c2
        uni[i, j] = uni[j, i] = 1.0
    np.savez_compressed(os.path.join(OUT, f"adj_N000_g{G}.npz"), adj=uni)
    meta.append(dict(N=0, draw=0, file=f"adj_N000_g{G}.npz", measurements=0,
                     weight_cv=0.0, edges=int((uni > 0).sum() // 2)))
    print(f"  N=  0（均匀，不用通行时长）  边 {int((uni>0).sum()//2)}")

    json.dump(meta, open(os.path.join(OUT, "sweep_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print()
    print("输出:", OUT)


if __name__ == "__main__":
    main()
