# -*- coding: utf-8 -*-
"""从一周的百度真实路况快照构建「时段邻接矩阵库」。

输出 npz，key 'adj' 形状 (T, 225, 225)，T = 24（每小时一张）：
  bank_hourly_time.npz     权重 = 1/通行时间，逐小时平均
  bank_static_time.npz     T=1，全部快照平均（基线）
  bank_hourly_uniform.npz  权重 = 1（边集固定，用于隔离"权重"这一个变量）

注意：四个邻域的**边集在所有时段完全相同**（我们每小时采的都是同一批 174 条边），
所以这里的"时段动态图"实际是"时段动态权重"，拓扑不变。
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

HOME = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HOME, "conn_data", "szh_hourly")
OUT = os.path.join(HOME, "adjacency_bank")
G = 15


def load():
    """返回 {(ymd, hour): {edge_key: dur_s}}，edge_key 为无向格网对。"""
    data = {}
    for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        m = re.match(r"(\d{8})_(\d{2})\.json", os.path.basename(f))
        if not m:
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
    # 限定在补采机制生效之后（2026-11-30 起），那时每个快照都有全部 174 条边。
    # 若用全部快照取交集，会被补采前有缺失的日子筛到只剩 89 条。
    data = {k: v for k, v in data.items() if k[0] >= "20261130"}
    keys = sorted(data)
    print(f"快照 {len(keys)} 个（限定 11-30 起）：{keys[0]} … {keys[-1]}")
    days = sorted({k[0] for k in keys})
    print(f"覆盖日期 {len(days)} 天：{days}")

    # 只保留所有快照都有的边，保证 24 张图拓扑一致
    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    print(f"所有快照共有的边：{len(common)} 条")

    os.makedirs(OUT, exist_ok=True)
    n = G * G

    def to_mat(wmap):
        A = np.zeros((n, n), dtype=np.float32)
        for ek, w in wmap.items():
            (r1, c1), (r2, c2) = ek
            i, j = r1 * G + c1, r2 * G + c2
            A[i, j] = A[j, i] = float(w)
        return A

    # ---- 逐小时（权重 = 1/通行时间，跨日平均）
    hourly = np.zeros((24, n, n), dtype=np.float32)
    hourly_u = np.zeros((24, n, n), dtype=np.float32)
    for h in range(24):
        ks = [k for k in keys if k[1] == h]
        if not ks:
            continue
        w = {}
        for ek in common:
            vals = [1.0 / data[k][ek] for k in ks if ek in data[k]]
            if vals:
                w[ek] = float(np.mean(vals))
        A = to_mat(w)
        v = A[A > 0]
        hourly[h] = A / v.mean()
        Au = to_mat({ek: 1.0 for ek in w})
        hourly_u[h] = Au
        print(f"  {h:02d}:00  快照 {len(ks):2d}  权重 CV {v.std()/v.mean():.3f}")

    # ---- 静态平均
    w_all = {}
    for ek in common:
        vals = [1.0 / data[k][ek] for k in keys if ek in data[k]]
        w_all[ek] = float(np.mean(vals))
    A_static = to_mat(w_all)
    A_static = A_static / A_static[A_static > 0].mean()

    np.savez_compressed(os.path.join(OUT, "bank_hourly_time.npz"), adj=hourly)
    np.savez_compressed(os.path.join(OUT, "bank_hourly_uniform.npz"), adj=hourly_u)
    np.savez_compressed(os.path.join(OUT, "bank_static_time.npz"), adj=A_static[None])

    # ---- 时段图之间的差异
    print()
    print("=== 逐小时图 与 静态平均图 的差异（归一化后逐边相对差）===")
    for h in range(24):
        d = np.abs(hourly[h] - A_static[None][0]) / np.maximum(A_static[None][0], 1e-9)
        m = A_static[None][0] > 0
        print(f"  {h:02d}:00  中位 {np.median(d[m])*100:5.2f}%  p90 {np.percentile(d[m],90)*100:5.2f}%")

    print()
    print("输出目录:", OUT)
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        print(f"  {f:<28} {os.path.getsize(p)/1024:7.1f} KB")


if __name__ == "__main__":
    main()
