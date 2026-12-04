# -*- coding: utf-8 -*-
"""时段动态图实验：静态邻接 vs 按时段查表。

6 个配置，均为 mlp_plus_neighbour，SZH 单城，drop-prev-volume + calendar 任务。

  mlp            无邻居通道（下界参照）
  grid4          均匀 4 邻域，全部 420 条边（论文默认）
  u174           均匀权重，仅 174 条两端有站点的边
  static_time    174 条边，24 小时平均的真实通行时间权重
  bank_time      174 条边，按时段查表的真实通行时间权重  ← 本实验的主角
  bank_uniform   174 条边，24 张完全相同的均匀图  ← 机制对照（应等于 u174）

关键比较：
  bank_time vs static_time   时段图是否带来增益（本实验要回答的问题）
  bank_uniform vs u174       索引机制本身是否引入副作用（应无差异）
  static_time vs u174        静态权重是否有用（此前已知 ≈ 0）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO, "用户模型神经网络")
OUT = os.path.join(REPO, "outputs")
BANK = os.path.join(REPO, "experiments", "adjacency_bank")
RESULT = os.path.join(REPO, "experiments", "bank_results.json")
PY = sys.executable

SEEDS = [42, 43, 44, 45, 46, 47]
PARALLEL = 8

CONFIGS = [
    ("mlp", {}),
    ("grid4", {}),
    ("u174", {"--adjacency-npz": os.path.join(BANK, "adj_u174_g15.npz")}),
    ("static_time", {"--adjacency-npz": os.path.join(BANK, "adj_static_time_g15.npz")}),
    ("bank_time", {"--adjacency-bank-npz": os.path.join(BANK, "bank_hourly_time.npz")}),
    ("bank_uniform", {"--adjacency-bank-npz": os.path.join(BANK, "bank_hourly_uniform.npz")}),
]


def load():
    return json.load(open(RESULT, encoding="utf-8")) if os.path.exists(RESULT) else []


def save(rows):
    json.dump(rows, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(tag, extra, seed):
    rn = f"bk_{tag}_s{seed}"
    mfile = os.path.join(OUT, rn, "metrics.json")
    if os.path.exists(mfile):
        p = json.load(open(mfile, encoding="utf-8"))
        return {"run": rn, "tag": tag, "seed": seed, "metrics": p["metrics"], "cached": True}
    gnn = "mlp" if tag == "mlp" else "mlp_plus_neighbour"
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "SZH",
            "--gnn-type", gnn, "--grid-size", "15",
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", "3e-3", "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "2", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features",
            "--run-name", rn]
    for k, v in extra.items():
        args += [k, v]
    logs = os.path.join(REPO, "experiments", "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(logs, rn + ".log"), "w", encoding="utf-8") as lf:
        rc = subprocess.run(args, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc != 0 or not os.path.exists(mfile):
        return {"run": rn, "tag": tag, "seed": seed, "error": f"rc={rc}", "seconds": dt}
    p = json.load(open(mfile, encoding="utf-8"))
    return {"run": rn, "tag": tag, "seed": seed, "metrics": p["metrics"], "seconds": dt}


def ms(xs):
    n = len(xs); m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0)


def report():
    rows = [r for r in load() if "metrics" in r]
    if not rows:
        print("无结果"); return
    T = {}
    for r in rows:
        T.setdefault(r["tag"], {})[r["seed"]] = r["metrics"]
    TT = {5: 2.776, 6: 2.571}
    print("=" * 92)
    print("SZH / grid 15 / drop-prev-volume + calendar / 静态邻接 vs 时段查表")
    print("=" * 92)
    print(f"{'config':<16}{'n':>3}{'R2_all':>18}{'MAE_all':>15}")
    for tag, _ in CONFIGS:
        d = T.get(tag, {})
        if not d:
            continue
        s = sorted(d)
        a, sa = ms([d[x]["r2_all"] for x in s])
        b, sb = ms([d[x]["mae_all"] for x in s])
        print(f"{tag:<16}{len(s):>3}{a:>12.5f}±{sa:.5f}{b:>10.2f}±{sb:.2f}")
    print()
    print("-" * 92)
    print("配对差（同 seed）")
    print("-" * 92)
    for base_tag, label in (("u174", "vs u174（同边集均匀）"),
                            ("static_time", "vs static_time（同时段无关的加权图）")):
        base = T.get(base_tag, {})
        if not base:
            continue
        print(f"  {label}:")
        for tag, _ in CONFIGS:
            if tag in ("mlp", "grid4", base_tag):
                continue
            cur = T.get(tag, {})
            common = sorted(set(base) & set(cur))
            if len(common) < 2:
                continue
            ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
            m, sd = ms(ds)
            half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
            lo, hi = m - half, m + half
            v = "显著" if (lo > 0 or hi < 0) else "不显著"
            print(f"    {tag:<14} Δ={m:+.5f}  95%CI[{lo:+.5f},{hi:+.5f}]  "
                  f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}  {v}")
        print()
    # vs mlp
    base = T.get("mlp", {})
    if base:
        print("  各配置 vs mlp（邻居通道本身的价值）:")
        for tag, _ in CONFIGS:
            if tag == "mlp":
                continue
            cur = T.get(tag, {})
            common = sorted(set(base) & set(cur))
            if len(common) < 2:
                continue
            ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
            m, sd = ms(ds)
            half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
            v = "显著" if (m - half > 0 or m + half < 0) else "不显著"
            print(f"    {tag:<14} Δ={m:+.5f}  95%CI[{m-half:+.5f},{m+half:+.5f}]  "
                  f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}  {v}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        jobs = [(t, e, s) for t, e in CONFIGS for s in SEEDS]
        print(f"共 {len(jobs)} 个 run，并行 {PARALLEL}", flush=True)
        rows = load()
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
            futs = {ex.submit(run_one, t, e, s): f"{t}_s{s}" for t, e, s in jobs}
            for f in as_completed(futs):
                r = f.result()
                rows = [x for x in rows if x.get("run") != r["run"]]
                rows.append(r)
                save(rows)
                if "error" in r:
                    print(f"  {r['run']}: {r['error']}", flush=True)
                else:
                    print(f"  {r['run']}: {r.get('seconds',0):.0f}s "
                          f"R2={r['metrics']['r2_all']:.5f}", flush=True)
        print(f"完成，用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    report()
