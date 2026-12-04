# -*- coding: utf-8 -*-
"""最终版跨日检验：限定在「数据 100% 完整」的日期区间，用全部 174 条边、零填补。

2026-11-30 起补采机制生效，每个快照都有全部 174 条边（成功率 100%）。
因此把分析区间限定为 11-30 之后，可以得到无填补、无边集妥协的结论。

其中：
  工作日 = 11-30(周一) ~ 12-04(周五)
  周末   = 无（该区间内都是工作日）
对照组使用 11-28(周六) ~ 11-29(周日)，但这两天的数据有少量缺失，
故对其单独做中位数填补并单独报告，不与工作日口径混用。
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


def weekday(ymd):
    return datetime.strptime(ymd, "%Y%m%d").weekday()


def build(data, keys):
    """在给定快照集上建矩阵；仅用全部快照都有的边（零填补）。"""
    common = None
    for k in keys:
        s = set(data[k])
        common = s if common is None else (common & s)
    common = sorted(common)
    T = np.array([[data[k][e]["dur_s"] for e in common] for k in keys], float)
    W = 1.0 / T
    hour = W.mean(1)
    Wn = W / hour[:, None]
    edge = Wn.mean(0)
    R = Wn / edge[None, :] - 1.0
    return R, common, W


def main():
    data = load()
    # 完整区间：11-30 之后
    keys = sorted(k for k in data if k[0] >= "20261130")
    print(f"完整区间快照 {len(keys)} 个：{keys[0]} … {keys[-1]}")
    days = sorted({k[0] for k in keys})
    for d in days:
        hrs = sorted(k[1] for k in keys if k[0] == d)
        wd = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][weekday(d)]
        print(f"  {d} {wd}  {len(hrs)} 小时 ({min(hrs):02d}-{max(hrs):02d})")

    R, common, W = build(data, keys)
    Rz = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-12)
    C = np.corrcoef(Rz)
    idx = {k: i for i, k in enumerate(keys)}
    print()
    print(f"边数 {len(common)}（零填补）  结构偏差中位 {np.median(np.abs(R))*100:.2f}%")

    print()
    print("=" * 84)
    print("同小时跨日（工作日之间，全部配对）")
    print("=" * 84)
    byhour = defaultdict(list)
    for k in keys:
        byhour[k[1]].append(k)
    allv, perhour = [], {}
    for h in sorted(byhour):
        ks = byhour[h]
        cs = []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                cs.append(float(C[idx[ks[i]], idx[ks[j]]]))
        if not cs:
            continue
        allv.extend(cs)
        perhour[h] = (float(np.mean(cs)), len(cs))
    print(f"{'小时':<6}{'平均相关':>10}{'配对数':>8}")
    print("-" * 84)
    for h in sorted(perhour):
        m, n = perhour[h]
        bar = "#" * max(0, int(m * 40))
        print(f"{h:02d}:00{m:>12.3f}{n:>8}  {bar}")
    a = np.array(allv)
    print("-" * 84)
    print(f"  合计：mean {a.mean():+.4f}  median {np.median(a):+.4f}  "
          f"min {a.min():+.4f}  max {a.max():+.4f}  n={len(a)}")
    print(f"  为正比例 {(a>0).mean()*100:.1f}%")

    # 参照：同日相邻小时
    adj = []
    for i in range(len(keys) - 1):
        k1, k2 = keys[i], keys[i + 1]
        if k1[0] == k2[0] and k2[1] - k1[1] == 1:
            adj.append(float(C[i, i + 1]))
    if adj:
        aa = np.array(adj)
        print(f"  参照·同日相邻小时：mean {aa.mean():+.4f}  n={len(aa)}")

    # 参照：同日相隔 12 小时
    far = []
    for i, k in enumerate(keys):
        for j, k2 in enumerate(keys):
            if j > i and k[0] == k2[0] and abs(k[1] - k2[1]) == 12:
                far.append(float(C[i, j]))
    if far:
        ff = np.array(far)
        print(f"  参照·同日相隔12小时：mean {ff.mean():+.4f}  n={len(ff)}")

    # 周末对照（需填补）
    print()
    print("=" * 84)
    print("周末对照（11-28~11-29，数据有少量缺失，用中位数填补）")
    print("=" * 84)
    wk_keys = sorted(k for k in data if k[0] in ("20261128", "20261129"))
    allkeys = set()
    for k in wk_keys:
        allkeys |= set(data[k])
    present = {e: sum(1 for k in wk_keys if e in data[k]) for e in allkeys}
    use = sorted([e for e in allkeys if present[e] >= 0.9 * len(wk_keys)])
    T = np.full((len(wk_keys), len(use)), np.nan)
    for i, k in enumerate(wk_keys):
        for j, e in enumerate(use):
            if e in data[k]:
                T[i, j] = data[k][e]["dur_s"]
    med = np.nanmedian(T, axis=0)
    for j in range(T.shape[1]):
        T[np.isnan(T[:, j]), j] = med[j]
    Ww = 1.0 / T
    hw = Ww.mean(1); Wwn = Ww / hw[:, None]
    ew = Wwn.mean(0); Rw = Wwn / ew[None, :] - 1.0
    Rwz = (Rw - Rw.mean(1, keepdims=True)) / (Rw.std(1, keepdims=True) + 1e-12)
    Cw = np.corrcoef(Rwz)
    iw = {k: i for i, k in enumerate(wk_keys)}
    wv = []
    for h in range(24):
        ks = [k for k in wk_keys if k[1] == h]
        if len(ks) < 2:
            continue
        wv.append(float(Cw[iw[ks[0]], iw[ks[1]]]))
    wvv = np.array(wv)
    print(f"  边数 {len(use)}  同小时跨日：mean {wvv.mean():+.4f}  median {np.median(wvv):+.4f}  "
          f"n={len(wvv)}  正比例 {(wvv>0).mean()*100:.0f}%")

    # 工作日 vs 周末 同小时
    print()
    print("=" * 84)
    print("工作日 vs 周末（同小时）—— 用两套各自完整的边集做近似比较")
    print("=" * 84)
    print("  见前次分析；此处跳过以避免边集不一致带来的混淆。")

    # 判定
    print()
    print("=" * 84)
    print("判定")
    print("=" * 84)
    print(f"  工作日同小时跨日残差相关 mean {a.mean():+.4f}（n={len(a)}，{len(common)} 条边，零填补）")
    if a.mean() > 0.3:
        print("  => 同一时刻存在稳定空间画像，时段动态图有充分依据。")
    elif a.mean() > 0.1:
        print("  => 存在弱但可辨的重复结构。")
    else:
        print("  => 不重复，时段动态图无依据。")

    out = os.path.join(D, "_final_crossday.json")
    json.dump({"n_snapshots": len(keys), "n_edges": len(common),
               "struct_dev_median_pct": float(np.median(np.abs(R)) * 100),
               "weekday_same_hour": {"mean": float(a.mean()), "median": float(np.median(a)),
                                     "min": float(a.min()), "max": float(a.max()),
                                     "n": int(len(a)), "pos_frac": float((a > 0).mean())},
               "per_hour": {str(h): perhour[h][0] for h in perhour},
               "same_day_adjacent_mean": float(np.mean(adj)) if adj else None,
               "same_day_12h_mean": float(np.mean(far)) if far else None,
               "weekend_same_hour_mean": float(wvv.mean())},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已保存:", out)


if __name__ == "__main__":
    main()
