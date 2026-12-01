# -*- coding: utf-8 -*-
"""稳健性检验：放宽边集对齐，比较严格对齐与宽容对齐下的跨日相关。

严格：只用在所有快照都出现的边（89 条，无填补）
宽容：用在 ≥90% 快照出现的边（约 165 条），缺失值用该边跨快照中位数填补

中位数填补会把这些边的残差压向 0，因此宽容口径给出的是**保守下界**。
若两种口径结论一致，可信度显著提高。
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


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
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
            R.setdefault(ek, e)
        data[(m.group(1), int(m.group(2)))] = R
    return data


def daytype(ymd):
    return "weekday" if datetime.strptime(ymd, "%Y%m%d").weekday() < 5 else "weekend"


def build(data, keys, min_frac):
    """返回 W 矩阵（可能含填补）与边列表。"""
    allkeys = set()
    for k in keys:
        allkeys |= set(data[k])
    present = {e: sum(1 for k in keys if e in data[k]) for e in allkeys}
    use = sorted([e for e in allkeys if present[e] >= min_frac * len(keys)])
    T = np.full((len(keys), len(use)), np.nan)
    for i, k in enumerate(keys):
        for j, e in enumerate(use):
            if e in data[k]:
                T[i, j] = data[k][e]["dur_s"]
    filled = int(np.isnan(T).sum())
    # 缺失用该边跨快照中位数填补
    med = np.nanmedian(T, axis=0)
    for j in range(T.shape[1]):
        T[np.isnan(T[:, j]), j] = med[j]
    W = 1.0 / T
    return W, use, filled


def resid(W):
    hour = W.mean(1)
    Wn = W / hour[:, None]
    edge = Wn.mean(0)
    return Wn / edge[None, :] - 1.0


def corr_report(W, keys, cond_same, label):
    R = resid(W)
    Rz = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-12)
    C = np.corrcoef(Rz)
    idx = {k: i for i, k in enumerate(keys)}
    byhour = defaultdict(list)
    for k in keys:
        if cond_same(daytype(k[0])):
            byhour[k[1]].append(k)
    vals, detail = [], {}
    for h in sorted(byhour):
        ks = byhour[h]
        cs = []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                c = float(C[idx[ks[i]], idx[ks[j]]])
                vals.append(c); cs.append(c)
        if cs:
            detail[h] = float(np.mean(cs))
    a = np.array(vals)
    print(f"  {label:<24} n_edges={W.shape[1]:3d}  n_pairs={len(a):2d}  "
          f"mean {a.mean():+.4f}  median {np.median(a):+.4f}  正比例 {(a>0).mean()*100:3.0f}%")
    return a, detail


def main():
    data = load()
    keys = sorted(data)
    print(f"快照 {len(keys)} 个\n")
    for tag, frac in (("严格（出现在全部快照）", 1.0), ("宽容（≥90% 快照）", 0.90)):
        W, use, filled = build(data, keys, frac)
        print("=" * 92)
        print(f"{tag}：{len(use)} 条边，填补 {filled} 个值 "
              f"({filled/(W.shape[0]*W.shape[1])*100:.1f}%)")
        print("=" * 92)
        aw, dw = corr_report(W, keys, lambda t: t == "weekday", "工作日 同小时跨日")
        ae, de = corr_report(W, keys, lambda t: t == "weekend", "周末   同小时跨日")
        print(f"  结构偏差中位 {np.median(np.abs(resid(W)))*100:.2f}%")
        print()
        if dw and de:
            common_h = sorted(set(dw) & set(de))
            print("  逐小时（工作日 / 周末）：")
            for h in common_h:
                print(f"    {h:02d}:00   {dw[h]:+.3f} / {de[h]:+.3f}")
        print()


if __name__ == "__main__":
    main()
