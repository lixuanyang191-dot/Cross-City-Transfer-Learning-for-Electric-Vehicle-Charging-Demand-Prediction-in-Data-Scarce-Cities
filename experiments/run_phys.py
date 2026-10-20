# -*- coding: utf-8 -*-
"""phys_lightgcn 实验：sanity check + 网格扫描 + t 敏感性。

1. Sanity：phys(t=0.5, keep=1/3) 应当与 sp_lightgcn 逐位等价
2. 主实验：t=0.1, keep=1/3，grid 15/25/35/45，seed 42-44
3. 敏感性：grid 45，t ∈ {0.0, 0.25}，seed 42-44
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT_JSON = REPO / "experiments" / "phys_results.json"
PY = sys.executable
LR = "3e-3"
SEEDS = [42, 43, 44]

GRIDS_MAIN = [15, 25, 35, 45]
T_MAIN = 0.1
T_SENS = [0.0, 0.25]
GRID_SENS = 45


# ---------------------------------------------------------------- sanity
def sanity():
    import torch
    from stable_gcn_mlp.config import Config
    from stable_gcn_mlp.model import GCNMLP
    x = torch.randn(4, 225, 7)
    a = GCNMLP(Config(gnn_type="sp_lightgcn").model_spec()); a.eval()
    cfg = Config(gnn_type="phys_lightgcn")
    cfg.phys_t = 0.5
    b = GCNMLP(cfg.model_spec()); b.eval()
    b.mlp.load_state_dict(a.mlp.state_dict())
    with torch.no_grad():
        d = (a(x) - b(x)).abs().max().item()
    print("sanity: phys(t=0.5) vs sp_lightgcn  max|d| = %.3e  -> %s"
          % (d, "等价" if d < 1e-6 else "不等价"), flush=True)
    return d < 1e-6


# ---------------------------------------------------------------- runner
def load():
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(grid, t, seed, keep=1.0 / 3.0):
    rn = f"phys_t{t:g}_g{grid}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "grid": grid, "t": t, "keep": keep, "seed": seed,
                "metrics": p["metrics"], "cached": True})
        print(f"  {rn}: cached", flush=True)
        return
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "LOA",
            "--gnn-type", "phys_lightgcn", "--grid-size", str(grid),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", LR, "--batch-size", "16", "--max-hours", "400",
            "--phys-t", str(t), "--phys-keep", str(keep),
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--run-name", rn]
    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "grid": grid, "t": t, "keep": keep, "seed": seed,
                "error": f"rc={proc.returncode}"})
        print(f"  {rn}: FAILED rc={proc.returncode}", flush=True)
        return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "grid": grid, "t": t, "keep": keep, "seed": seed,
            "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f}  ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    ok = sanity()
    print(flush=True)
    jobs = [(g, T_MAIN, s) for g in GRIDS_MAIN for s in SEEDS]
    jobs += [(GRID_SENS, t, s) for t in T_SENS for s in SEEDS]
    print(f"共 {len(jobs)} 个 run", flush=True)
    for i, (g, t, s) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}]", flush=True)
        run_one(g, t, s)
    print("phys done", flush=True)
