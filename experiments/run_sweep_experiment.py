# -*- coding: utf-8 -*-
"""数据量扫描：用 N 个快照（N x 174 次路线测量）估的图，预测精度如何变化。

配置：N ∈ {0,1,2,4,8,16,32,64,116}，每个 N 取 3 次独立随机子集（N=0 无抽样）。
N=0 即完全不用通行时长（均匀权重），作为「不用这个数据」的基准。

模型 mlp_plus_neighbour，SZH 单城，drop-prev-volume + calendar，6 seed。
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
RESULT = os.path.join(REPO, "experiments", "sweep_results.json")
PY = sys.executable

SEEDS = [42, 43, 44, 45, 46, 47]
PARALLEL = 8
NS = [0, 1, 2, 4, 8, 16, 32, 64, 116]


def load():
    return json.load(open(RESULT, encoding="utf-8")) if os.path.exists(RESULT) else []


def save(rows):
    json.dump(rows, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(N, draw, fname, seed):
    rn = f"sw_N{N:03d}_d{draw}_s{seed}"
    mfile = os.path.join(OUT, rn, "metrics.json")
    if os.path.exists(mfile):
        p = json.load(open(mfile, encoding="utf-8"))
        return {"run": rn, "N": N, "draw": draw, "seed": seed,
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
        return {"run": rn, "N": N, "draw": draw, "seed": seed, "error": f"rc={rc}"}
    p = json.load(open(mfile, encoding="utf-8"))
    return {"run": rn, "N": N, "draw": draw, "seed": seed,
            "metrics": p["metrics"], "seconds": dt}


def report():
    rows = [r for r in load() if "metrics" in r]
    if not rows:
        print("无结果"); return
    print("=" * 78)
    print(f"{'N':>5}{'测量次数':>10}{'runs':>6}{'R2':>12}{'MAE':>12}{'RMSE':>12}")
    print("=" * 78)
    for N in NS:
        v = [r["metrics"] for r in rows if r["N"] == N]
        if not v:
            continue
        n = len(v)
        r2 = [m["r2_all"] for m in v]
        mae = [m["mae_all"] for m in v]
        rmse = [m["rmse_all"] for m in v]
        f = lambda xs: (sum(xs) / len(xs), (max(xs) - min(xs)) / 2)
        a, _ = f(r2); b, _ = f(mae); c, _ = f(rmse)
        print(f"{N:>5}{N*174:>10}{n:>6}{a:>12.5f}{b:>12.2f}{c:>12.2f}")
    print()


if __name__ == "__main__":
    if "--report" not in sys.argv:
        meta = json.load(open(os.path.join(SW, "sweep_meta.json"), encoding="utf-8"))
        jobs = []
        for m in meta:
            if m["N"] == 0:
                jobs.append((0, 0, m["file"]))
            else:
                jobs.append((m["N"], m["draw"], m["file"]))
        tasks = [(N, d, f, s) for (N, d, f) in jobs for s in SEEDS]
        print(f"共 {len(tasks)} 个 run，并行 {PARALLEL}", flush=True)
        rows = load()
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
            futs = {ex.submit(run_one, N, d, f, s): f"N{N}_d{d}_s{s}" for N, d, f, s in tasks}
            for fu in as_completed(futs):
                r = fu.result()
                rows = [x for x in rows if x.get("run") != r["run"]]
                rows.append(r)
                save(rows)
                if "error" in r:
                    print(f"  {r['run']}: {r['error']}", flush=True)
                else:
                    print(f"  {r['run']}: R2={r['metrics']['r2_all']:.5f} "
                          f"MAE={r['metrics']['mae_all']:.1f}", flush=True)
        print(f"完成，用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    report()
