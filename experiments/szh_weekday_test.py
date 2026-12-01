# -*- coding: utf-8 -*-
"""工作日跨日可重复性检验（决定性判据）。

与 szh_crossday.py 的区别：本脚本按**日类型**分组
  weekday（周一~周五）/ weekend（周六周日）
并分别计算：
  * 同类日、同一小时的残差相关  ← 判定"时段空间画像是否每天重复"
  * 同类日、相邻小时的相关（参照：时间自相关）
  * 工作日 vs 周末 同一小时的跨类型相关

残差定义（双向分解）：
  W[i,j] ≈ hour_scale[i] · edge_scale[j] · (1 + 交互项[i,j])
hour_scale 去掉整体拥堵水平，edge_scale 去掉每条边的固有水平，
剩下的交互项才是图能感知的时段结构。

边集对齐：所有快照都出现的边（严格）与出现率≥90%的边（宽松，缺失用该边中位数填）两种都报。
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

HOME = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HOME, "conn_data", "szh_hourly")


def serial_date(s):
    """Excel 序列日 → date（CHARGED 用的是 1900 系统）。"""
    return datetime(1899, 12, 30) + __import__("datetime").timedelta(days=float(s))


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
        name = os.path.basename(f)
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
            ek = tuple(sorted([(e["r1"], e["c1"]), (e["r2"], e["c2"])]))
            R.setdefault(ek, e)
        data[(m.group(1), int(m.group(2)))] = R
    return data


def daytype(ymd):
    dt = datetime.strptime(ymd, "%Y%m%d")
    return "weekday" if dt.weekday() < 5 else "weekend"


def residuals(data, keys, common):
    T = np.array([[data[k][e]["dur_s"] for e in common] for k in keys], float)
    W = 1.0 / T
    hour = W.mean(1)
    Wn = W / hour[:, None]
    edge = Wn.mean(0)
    R = Wn / edge[None, :] - 1.0
    return W, R, hour


def analyze(data, keys, label):
    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common) if common else []
    if len(common) < 5:
        print(f"  {label}: 共同边太少({len(common)}), 跳过")
        return None
    W, R, hour = residuals(data, keys, common)
    Rz = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-12)
    C = np.corrcoef(Rz)
    return {"label": label, "keys": keys, "common": common, "C": C, "R": R, "hour": hour}


def main():
    data = load()
    keys = sorted(data)
    print(f"快照 {len(keys)} 个：{keys[0]} … {keys[-1]}")
    dts = sorted({(k[0], daytype(k[0])) for k in keys})
    print("日期与类型：")
    for ymd, t in dts:
        hrs = [k[1] for k in keys if k[0] == ymd]
        print(f"  {ymd} {t:<8} {len(hrs):2d} 个小时  ({min(hrs):02d}-{max(hrs):02d})")
    print()

    # 只保留共同边（严格对齐）
    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    print(f"全部快照都有效的无向边：{len(common)} 条")
    W, R, hour = residuals(data, keys, common)
    Rz = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-12)
    C = np.corrcoef(Rz)
    print(f"结构偏差中位 {np.median(np.abs(R))*100:.2f}%")
    print()

    idx = {k: i for i, k in enumerate(keys)}

    def pair(a, b):
        if a not in idx or b not in idx:
            return None
        return float(C[idx[a], idx[b]])

    def group_report(title, cond, include_adjacent=True):
        print("=" * 84)
        print(title)
        print("=" * 84)
        # 同类同小时
        same = []
        byhour = defaultdict(list)
        for k in keys:
            if cond(daytype(k[0])):
                byhour[k[1]].append(k)
        print(f"{'小时':<6}{'日期对':<30}{'残差相关':>10}")
        print("-" * 84)
        for h in sorted(byhour):
            ks = byhour[h]
            if len(ks) < 2:
                continue
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    c = pair(ks[i], ks[j])
                    if c is None:
                        continue
                    same.append(c)
                    print(f"{h:02d}:00   {ks[i][0]} vs {ks[j][0]:<16}{c:>10.3f}")
        if same:
            a = np.array(same)
            print("-" * 84)
            print(f"  同一小时跨日相关：mean {a.mean():+.4f}  median {np.median(a):+.4f}  "
                  f"min {a.min():+.4f}  max {a.max():+.4f}  n={len(a)}")
            print(f"  为正比例：{(a>0).mean()*100:.0f}%")
        # 相邻小时参照
        if include_adjacent:
            adj = []
            for i in range(len(keys) - 1):
                k1, k2 = keys[i], keys[i + 1]
                if k1[0] == k2[0] and k2[1] - k1[1] == 1 and cond(daytype(k1[0])):
                    adj.append(float(C[i, i + 1]))
            if adj:
                aa = np.array(adj)
                print(f"  参照·同日相邻小时：mean {aa.mean():+.4f}  n={len(aa)}")
        print()
        return same

    wk = group_report("【工作日】同一小时跨日可重复性", lambda t: t == "weekday")
    we = group_report("【周末】同一小时跨日可重复性", lambda t: t == "weekend")

    # 工作日 vs 周末 同小时
    print("=" * 84)
    print("【跨类型】工作日 vs 周末 同一小时")
    print("=" * 84)
    cross = []
    for h in range(24):
        wkd = [k for k in keys if k[1] == h and daytype(k[0]) == "weekday"]
        wke = [k for k in keys if k[1] == h and daytype(k[0]) == "weekend"]
        for a in wkd:
            for b in wke:
                c = pair(a, b)
                if c is not None:
                    cross.append(c)
                    print(f"{h:02d}:00   {a[0]} vs {b[0]}   {c:+.3f}")
    if cross:
        ca = np.array(cross)
        print("-" * 84)
        print(f"  工作日 vs 周末：mean {ca.mean():+.4f}  median {np.median(ca):+.4f}  n={len(ca)}")
    print()

    # 判定
    print("=" * 84)
    print("判定")
    print("=" * 84)
    if wk:
        w = np.array(wk)
        print(f"  工作日同一小时跨日残差相关 mean {w.mean():+.4f}")
        if w.mean() > 0.3:
            print("  => 工作日同一时刻存在稳定的空间画像，时段动态图有依据。")
        elif w.mean() > 0.1:
            print("  => 存在弱但可辨的重复结构，时段图可能带来小幅收益。")
        else:
            print("  => 不重复，属于瞬时空波动；时段动态图无稳定依据。")
    if wk and we:
        print(f"  对照：周末同一小时 mean {np.mean(we):+.4f}")
        if wk and we and np.mean(wk) > np.mean(we) + 0.1:
            print("  工作日重复性明显高于周末 —— 符合通勤规律主导的预期。")

    out = os.path.join(D, "_crossday_weekday.json")
    json.dump({"n_snapshots": len(keys), "n_common_edges": len(common),
               "struct_dev_median_pct": float(np.median(np.abs(R)) * 100),
               "weekday_same_hour": wk, "weekend_same_hour": we,
               "weekday_vs_weekend": cross},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已保存:", out)


if __name__ == "__main__":
    main()
