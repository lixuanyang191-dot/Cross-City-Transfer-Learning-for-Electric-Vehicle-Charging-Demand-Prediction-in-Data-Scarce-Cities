# -*- coding: utf-8 -*-
"""补两个缺口：gate_lightgcn 的 grid-15 基线；以及 grid=45 验证趋势是否继续。"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT_JSON = REPO / "experiments" / "gridsize_results.json"
PY = sys.executable
LR = "3e-3"

JOBS = [(45, m, s) for m in ("mlp", "cnn_res") for s in (45, 46, 47)]


def load():
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


n = 0
for grid, model, seed in JOBS:
    n += 1
    rn = f"gs{grid}_{model}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    print(f"[{n}/{len(JOBS)}] {rn}", flush=True)
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "grid": grid, "model": model, "seed": seed,
                "metrics": p["metrics"], "cached": True})
        continue
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "LOA",
            "--gnn-type", model, "--grid-size", str(grid),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", LR, "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--run-name", rn]
    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "grid": grid, "model": model, "seed": seed,
                "error": f"rc={proc.returncode}", "seconds": dt})
        print(f"    FAILED rc={proc.returncode}", flush=True)
        continue
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "grid": grid, "model": model, "seed": seed,
            "metrics": p["metrics"], "seconds": dt})
    print(f"    R2_all={p['metrics']['r2_all']:.5f}  ({dt:.0f}s)", flush=True)

print("fill-in done", flush=True)
