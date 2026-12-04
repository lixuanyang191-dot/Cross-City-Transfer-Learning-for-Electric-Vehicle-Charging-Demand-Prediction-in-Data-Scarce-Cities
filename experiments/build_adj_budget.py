# -*- coding: utf-8 -*-
"""低预算图：总共只测 B 次路线（B < 174 时只能覆盖部分边）。

规则：
  * 随机选 B 条边，每条用某一次快照的通行时长测一次
  * 未测的边权重设为 1.0（归一化后即"平均强度"），等价于对该边没有信息
  * 整体归一到均值 1

与 build_adj_sweep.py 的口径衔接：
  B = 0    → 全部边未测，纯均匀（等价于 u174）
  B = 174  → 每条边测 1 次（等价于 N=1 快照）
  B > 174  → 见 build_adj_sweep.py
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
BS = [0, 10, 25, 50, 87, 130]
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
    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    n_cell = G * G
    print(f"快照 {len(keys)} 个，边 {len(common)} 条")

    meta = json.load(open(os.path.join(OUT, "sweep_meta.json"), encoding="utf-8"))
    meta = [m for m in meta if m["N"] != 0]      # 去掉旧的 N=0，统一由本脚本生成

    for B in BS:
        n_meas = min(B, len(common))
        for draw in range(DRAWS):
            rng = np.random.default_rng(9100 + B * 13 + draw)
            A = np.zeros((n_cell, n_cell), dtype=np.float32)
            if n_meas > 0:
                pick = rng.choice(len(common), size=n_meas, replace=False)
                snap = keys[rng.integers(len(keys))]
                for idx in pick:
                    ek = common[idx]
                    if ek not in data[snap]:
                        continue
                    w = 1.0 / data[snap][ek]
                    (r1, c1), (r2, c2) = ek
                    i, j = r1 * G + c1, r2 * G + c2
                    A[i, j] = A[j, i] = w
            # 未测的边 → 用**已测权重的均值**填补（同一量纲下的"平均强度"）。
            # 注意不能用常数 1.0：真实权重是 1/通行时长 ~ 1e-3，混进来会差三个数量级。
            if n_meas > 0:
                meas = A[A > 0]
                fill = float(meas.mean()) if meas.size else 1.0
            else:
                fill = 1.0
            for ek in common:
                (r1, c1), (r2, c2) = ek
                i, j = r1 * G + c1, r2 * G + c2
                if A[i, j] == 0:
                    A[i, j] = A[j, i] = fill
            v = A[A > 0]
            A = A / v.mean()
            name = f"adjB_{B:03d}_d{draw}_g{G}.npz"
            np.savez_compressed(os.path.join(OUT, name), adj=A)
            n_measured = int(n_meas)
            meta.append(dict(N=None, B=B, draw=draw, file=name,
                             measurements=n_measured,
                             weight_cv=float(v.std() / v.mean()),
                             edges=int((A > 0).sum() // 2),
                             note="部分覆盖，未测边=平均权重"))
            print(f"  B={B:3d} draw={draw}  实测边 {n_measured:3d}/{len(common)}  "
                  f"权重CV {v.std()/v.mean():.3f}  -> {name}")

    json.dump(meta, open(os.path.join(OUT, "sweep_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print()
    print(f"meta 条目 {len(meta)}，输出 {OUT}")


if __name__ == "__main__":
    main()
