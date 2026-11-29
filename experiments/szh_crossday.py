# -*- coding: utf-8 -*-
"""跨日可重复性检验：同一小时在不同日期之间，空间残差是否一致？

这是判定"时段变化是系统性规律还是瞬时波动"的决定性检验：
  * 残差定义：每个(日,时)的边权 / 该(日,时)的整体水平 - 1，即去掉全局缩放后的空间偏离
  * 若同一小时跨日的残差相关显著为正 → 该时刻存在稳定的"空间画像"，时段图有依据
  * 若接近 0 → 只是噪声，时段图无意义

同时给出「同日不同时」的相关作为参照：它反映时间自相关，必然较高。
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HOME = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HOME, "conn_data", "szh_hourly")


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
        name = os.path.basename(f)
        if name.startswith("_"):
            continue
        m = re.match(r"(\d{8})_(\d{2})\.json", name)
        if not m:
            continue
        d = json.load(open(f, encoding="utf-8"))
        if "edges" not in d:
            continue
        R = {}
        for e in d["edges"]:
            if not e.get("ok"):
                continue
            a, b = (e["r1"], e["c1"]), (e["r2"], e["c2"])
            ek = tuple(sorted([a, b]))
            R.setdefault(ek, e)
        data[(m.group(1), int(m.group(2)))] = R
    return data


def main():
    data = load()
    keys = sorted(data)
    print(f"共 {len(keys)} 个(日,时)快照，{keys[0]} … {keys[-1]}")

    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    print(f"所有快照都有效的无向边：{len(common)} 条\n")

    T = np.array([[data[k][e]["dur_s"] for e in common] for k in keys], float)
    W = 1.0 / T

    # 双向分解：W[i,j] ≈ hour_scale[i] * edge_scale[j] * (1 + 交互项)
    # 必须同时去掉「时段整体水平」与「每条边的固有水平」，否则残差里全是
    # 边与边之间的数量级差异，跨时段相关会虚高到 0.98。
    hour_scale = W.mean(1)
    Wn = W / hour_scale[:, None]          # 去掉时段整体水平
    edge_scale = Wn.mean(0)               # 每条边的固有水平
    resid = Wn / edge_scale[None, :] - 1.0   # 真正的交互项

    # 标准化残差，便于算相关
    Rz = (resid - resid.mean(1, keepdims=True)) / (resid.std(1, keepdims=True) + 1e-12)
    C = np.corrcoef(Rz)

    days = sorted({k[0] for k in keys})
    print(f"日期: {days}\n")

    # ---- 跨日同小时
    print("=" * 78)
    print("核心检验：同一小时、不同日期 的残差相关")
    print("=" * 78)
    print(f"{'小时':<6}{'日期对':<22}{'残差相关':>10}{'速度(km/h)':>22}")
    print("-" * 78)
    cross = []
    for h in range(24):
        idx = [i for i, k in enumerate(keys) if k[1] == h]
        if len(idx) < 2:
            continue
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                c = float(C[i, j])
                sp_i = float(np.median([data[keys[i]][e]["speed_path_kmh"] for e in common]))
                sp_j = float(np.median([data[keys[j]][e]["speed_path_kmh"] for e in common]))
                cross.append(c)
                print(f"{h:02d}:00   {keys[i][0]} vs {keys[j][0]:<10}{c:>10.3f}"
                      f"{sp_i:>11.1f} /{sp_j:>8.1f}")
    print()
    if cross:
        ca = np.array(cross)
        print(f"  跨日同小时相关：mean {ca.mean():+.4f}  median {np.median(ca):+.4f}  "
              f"min {ca.min():+.4f}  max {ca.max():+.4f}  n={len(ca)}")
        pos = (ca > 0).mean() * 100
        print(f"  为正的比例：{pos:.0f}%")

    # ---- 参照：同日相邻小时
    print()
    print("=" * 78)
    print("参照：同一日期内相邻小时 的残差相关（反映时间自相关）")
    print("=" * 78)
    adj = []
    for i in range(len(keys) - 1):
        if keys[i][0] == keys[i + 1][0] and keys[i + 1][1] - keys[i][1] == 1:
            adj.append(float(C[i, i + 1]))
    if adj:
        aa = np.array(adj)
        print(f"  mean {aa.mean():+.4f}  median {np.median(aa):+.4f}  "
              f"min {aa.min():+.4f}  max {aa.max():+.4f}  n={len(aa)}")

    # ---- 参照：同日相隔 12 小时
    print()
    far = []
    for i, k in enumerate(keys):
        for j, k2 in enumerate(keys):
            if j <= i:
                continue
            if k[0] == k2[0] and abs(k[1] - k2[1]) == 12:
                far.append(float(C[i, j]))
    if far:
        ff = np.array(far)
        print(f"参照：同日相隔 12 小时：mean {ff.mean():+.4f}  median {np.median(ff):+.4f}  n={len(ff)}")

    # ---- 逐小时的结构偏差（按日期分开）
    print()
    print("=" * 78)
    print("结构偏差按(日期,小时) —— 看同一天内是否存在峰值时段")
    print("=" * 78)
    dev = np.abs(resid)
    byday = defaultdict(list)
    for i, k in enumerate(keys):
        byday[k[0]].append((k[1], float(np.median(dev[i]) * 100),
                            float(np.median([data[k][e]["speed_path_kmh"] for e in common]))))
    for day in sorted(byday):
        print(f"  {day}:")
        for h, dv, sp in sorted(byday[day]):
            bar = "#" * int(dv * 3)
            print(f"    {h:02d}:00  {dv:5.2f}%  {sp:5.1f} km/h  {bar}")

    # ---- 判定
    print()
    print("=" * 78)
    print("判定")
    print("=" * 78)
    if cross:
        m = float(np.mean(cross))
        if m > 0.3:
            print(f"  跨日同小时残差相关均值 {m:+.3f} > 0.3")
            print("  => 同一时刻存在稳定的空间画像，时段动态图有依据。")
        elif m > 0.1:
            print(f"  跨日同小时残差相关均值 {m:+.3f}，介于 0.1–0.3")
            print("  => 存在弱但可辨的重复结构，时段图可能带来小幅收益。")
        else:
            print(f"  跨日同小时残差相关均值 {m:+.3f} ≈ 0")
            print("  => 同一时刻的空间偏离不重复，属于瞬时波动；时段动态图无稳定依据。")
        if adj and np.mean(adj) > 0.5 and m < 0.3:
            print("  注意：同日相邻小时相关很高而跨日同小时很低，")
            print("        说明残差主要是「一次拥堵事件在数小时内延续」，而非每日重复的规律。")

    out = os.path.join(D, "_crossday.json")
    json.dump({"n_snapshots": len(keys), "n_edges": len(common),
               "cross_day_same_hour": {"mean": float(np.mean(cross)) if cross else None,
                                       "median": float(np.median(cross)) if cross else None,
                                       "values": cross},
               "same_day_adjacent": adj,
               "same_day_12h": far},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已保存:", out)


if __name__ == "__main__":
    main()
