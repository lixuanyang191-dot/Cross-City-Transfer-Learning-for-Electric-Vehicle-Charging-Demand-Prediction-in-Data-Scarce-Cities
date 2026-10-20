# -*- coding: utf-8 -*-
"""决定性实验：把 cnn_res 的训练预算放大 6 倍（25 → 150 epoch），
看卷积核是否终于学到东西。

三个判据：
  1. 各向异性是否显著低于随机基线（真学到对称/径向结构）
  2. 跨 seed 相关性是否升到 >0.5（真学到共享空间先验）
  3. ||cnn(x)||/||x|| 是否显著上升（卷积分支开始起作用）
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
PY = sys.executable

GRID = 45
EPOCHS = 150
LR = "3e-3"
SEEDS = [42, 43, 44]
MODEL = "cnn_res"

logdir = REPO / "experiments" / "logs"
logdir.mkdir(parents=True, exist_ok=True)

for i, seed in enumerate(SEEDS, 1):
    rn = f"ep{EPOCHS}_{MODEL}_gs{GRID}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    print(f"[{i}/{len(SEEDS)}] {rn}", flush=True)
    if mfile.exists():
        print("    cached", flush=True)
        continue
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "LOA",
            "--gnn-type", MODEL, "--grid-size", str(GRID),
            "--lightgcn-layers", "3", "--epochs", str(EPOCHS),
            "--learning-rate", LR, "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--run-name", rn]
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        print(f"    FAILED rc={proc.returncode} ({dt:.0f}s)", flush=True)
        continue
    p = json.load(open(mfile, encoding="utf-8"))
    print(f"    R2_all={p['metrics']['r2_all']:.5f}  best_epoch={p['history']['best_epoch']}/{EPOCHS}  ({dt:.0f}s)",
          flush=True)

print("done", flush=True)
