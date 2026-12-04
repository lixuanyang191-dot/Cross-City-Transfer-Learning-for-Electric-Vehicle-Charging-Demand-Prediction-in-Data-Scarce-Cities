# -*- coding: utf-8 -*-
"""统一的数据量曲线：从 0 条路线测量一直到 20184 条。

meta 里有两类条目：
  B 类（部分覆盖）  adjB_XXX_dY_*.npz      测量 B 条边各一次，未测边用均值填补
  N 类（完全覆盖）  adj_NNN_dY_*.npz       每条边测 N 次
两者用 measurements 字段统一到同一横轴。

用法：
  python run_curve_experiment.py            # 只跑 B 类（N 类已完成）
  python run_curve_experiment.py --all      # 两类都跑
  python run_curve_experiment.py --report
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
SW = os.path.join(REPO, "experiments", "adjacency_sweep")
RESULT = os.path.join(REPO, "experiments", "curve_results.json")
PY = sys.executable

SEEDS = [42, 43, 44, 45, 46, 47]
PARALLEL = 8


def load():
    return json.load(open(RESULT, encoding="utf-8")) if os.path.exists(RESULT) else []


def save(rows):
    json.dump(rows, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(meas, tag, fname, seed):
    rn = f"cv_{tag}_s{seed}"
    mfile = os.path.join(OUT, rn, "metrics.json")
    if os.path.exists(mfile):
        p = json.load(open(mfile, encoding="utf-8"))
        return {"run": rn, "measurements": meas, "tag": tag, "seed": seed,
                "metrics": p["metrics"], "cached": True}
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "SZH",
            "--gnn-type", "mlp_plus_neighbour", "--grid-size", "15",
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", "3e-3", "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "2", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features",
            "--adjacency-npz", os.path.join(SW, fname),
            "--run-name", rn]
    logs = os.path.join(REPO, "experiments", "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(logs, rn + ".log"), "w", encoding="utf-8") as lf:
        rc = subprocess.run(args, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc != 0 or not os.path.exists(mfile):
        return {"run": rn, "measurements": meas, "tag": tag, "seed": seed,
                "error": f"rc={rc}"}
    p = json.load(open(mfile, encoding="utf-8"))
    return {"run": rn, "measurements": meas, "tag": tag, "seed": seed,
            "metrics": p["metrics"], "seconds": dt}


def report():
    rows = [r for r in load() if "metrics" in r]
    if not rows:
        print("无结果"); return
    from collections import defaultdict
    G = defaultdict(list)
    for r in rows:
        G[r["measurements"]].append(r["metrics"])
    print("=" * 76)
    print(f"{'测量次数':>10}{'runs':>6}{'R2':>12}{'MAE':>12}{'RMSE':>12}")
    print("=" * 76)
    prev = None
    for m in sorted(G):
        v = G[m]
        f = lambda k: sum(x[k] for x in v) / len(v)
        r2, mae, rmse = f("r2_all"), f("mae_all"), f("rmse_all")
        d = "" if prev is None else f"  ΔR2={r2-prev:+.5f}"
        print(f"{m:>10}{len(v):>6}{r2:>12.5f}{mae:>12.2f}{rmse:>12.1f}{d}")
        prev = r2
    print()


if __name__ == "__main__":
    if "--report" not in sys.argv:
        meta = json.load(open(os.path.join(SW, "sweep_meta.json"), encoding="utf-8"))
        want_b = [m for m in meta if m.get("B") is not None]
        tasks = []
        for m in want_b:
            tag = f"B{m['B']:03d}_d{m['draw']}"
            for s in SEEDS:
                tasks.append((m["measurements"], tag, m["file"], s))
        # 已完成的 N 类结果并入同一份 JSON（从 sweep_results.json 迁入）
        rows = load()
        sp = os.path.join(REPO, "experiments", "sweep_results.json")
        if os.path.exists(sp):
            for r in json.load(open(sp, encoding="utf-8")):
                if "metrics" not in r:
                    continue
                tag = f"N{r['N']:03d}"
                m = {"run": f"cv_{tag}_s{r['seed']}", "measurements": r["N"] * 174,
                     "tag": tag, "seed": r["seed"], "metrics": r["metrics"], "cached": True}
                rows = [x for x in rows if x.get("run") != m["run"]]
                rows.append(m)
            save(rows)
        print(f"B 类待跑 {len(tasks)} 个 run，并行 {PARALLEL}", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
            futs = {ex.submit(run_one, m, t, f, s): t for m, t, f, s in tasks}
            for fu in as_completed(futs):
                r = fu.result()
                rows = [x for x in load() if x.get("run") != r["run"]]
                rows.append(r)
                save(rows)
                if "error" in r:
                    print(f"  {r['run']}: {r['error']}", flush=True)
                else:
                    print(f"  {r['run']} ({r['measurements']} 次): "
                          f"R2={r['metrics']['r2_all']:.5f}", flush=True)
        print(f"完成，用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    report()
