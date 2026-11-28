# -*- coding: utf-8 -*-
"""检验「邻居定义」：几何 4 邻域 vs kNN vs 时间阈值。

分层设计（全部用均匀权重，隔离"邻居是谁"这一个变量）：
  mlp        无邻居通道
  grid4      几何 4 邻域（论文现状）
  gknn4/6    几何距离最近的 k 个占用格  ← 与 grid4 对比 = "kNN 拓扑"的效应
  tknn4/6/8  通行时间最快的 k 个占用格  ← 与 gknn 对比 = "通行时间 vs 几何距离"的效应
  thr20      通行时间 ≤20 分钟的全部占用格

城市：LOA(87 格) 与 AMS(125 格) —— 数据量足够。
MEL/SPO/JHB 用 kNN 图后边数也够了，后续补充。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT = REPO / "experiments" / "knn_results.json"
ADJ = REPO / "experiments" / "adjacency_knn"
PY = sys.executable
SEEDS = [42, 43, 44, 45, 46, 47]
GRID = 15
import argparse as _ap

CITIES = ["LOA", "AMS"]
CONFIGS = ["mlp", "grid4", "gknn4", "gknn6", "tknn4", "tknn6", "tknn8", "thr20"]

_p = _ap.ArgumentParser()
_p.add_argument("--cities", default="")
_p.add_argument("--configs", default="")
_a, _ = _p.parse_known_args()
if _a.cities:
    CITIES = [x.strip() for x in _a.cities.split(",") if x.strip()]
if _a.configs:
    CONFIGS = [x.strip() for x in _a.configs.split(",") if x.strip()]


def load():
    return json.load(open(RESULT, encoding="utf-8")) if RESULT.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(city, tag, seed):
    rn = f"knn_{city}_{tag}_g{GRID}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "city": city, "tag": tag, "seed": seed,
                "metrics": p["metrics"], "cached": True})
        return
    gnn = "mlp" if tag == "mlp" else "mlp_plus_neighbour"
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", city,
            "--gnn-type", gnn, "--grid-size", str(GRID),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", "3e-3", "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features", "--run-name", rn]
    if tag != "mlp":
        args += ["--adjacency-npz", str(ADJ / f"adj_{tag}_{city}.npz")]
    logdir = REPO / "experiments" / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        rc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc != 0 or not mfile.exists():
        append({"run": rn, "city": city, "tag": tag, "seed": seed, "error": f"rc={rc}"})
        print(f"  {rn}: FAILED", flush=True); return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "city": city, "tag": tag, "seed": seed,
            "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f} ({dt:.0f}s)", flush=True)


def ms(xs):
    n = len(xs); m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0)


def report():
    rows = [r for r in load() if "metrics" in r]
    TT = {5: 2.776, 6: 2.571}
    for city in CITIES:
        T = {}
        for r in rows:
            if r["city"] == city:
                T.setdefault(r["tag"], {})[r["seed"]] = r["metrics"]
        if not T:
            continue
        print("=" * 88)
        print(f"{city} / grid {GRID} / 邻居定义对比（均匀权重）")
        print("=" * 88)
        print(f"{'config':<10}{'n':>3}{'R2_all':>18}{'MAE_all':>15}")
        for tag in CONFIGS:
            d = T.get(tag, {})
            if not d: continue
            v = [d[s]["r2_all"] for s in sorted(d)]
            mae = [d[s]["mae_all"] for s in sorted(d)]
            a, sa = ms(v); b, sb = ms(mae)
            print(f"{tag:<10}{len(v):>3}{a:>12.5f}±{sa:.5f}{b:>10.2f}±{sb:.2f}")
        print()
        for base_tag, note in (("grid4", "vs 几何4邻域"), ("gknn4", "vs 几何kNN4")):
            base = T.get(base_tag, {})
            if not base: continue
            print(f"  {note} 的配对差：")
            for tag in CONFIGS:
                if tag in ("mlp", base_tag): continue
                cur = T.get(tag, {})
                common = sorted(set(base) & set(cur))
                if len(common) < 2: continue
                ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
                m, sd = ms(ds)
                half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
                lo, hi = m - half, m + half
                v = "显著" if (lo > 0 or hi < 0) else "不显著"
                print(f"    {tag:<8} Δ={m:+.5f}  95%CI[{lo:+.5f},{hi:+.5f}]  "
                      f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}  {v}")
            print()


if __name__ == "__main__":
    if "--report" not in sys.argv:
        jobs = [(c, t, s) for c in CITIES for t in CONFIGS for s in SEEDS]
        print(f"共 {len(jobs)} 个 run", flush=True)
        for i, (c, t, s) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {c} {t} s{s}", flush=True)
            run_one(c, t, s)
        print("done", flush=True)
    report()
