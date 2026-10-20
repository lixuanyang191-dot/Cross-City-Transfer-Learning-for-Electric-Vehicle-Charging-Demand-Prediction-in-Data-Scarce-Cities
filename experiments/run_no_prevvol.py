# -*- coding: utf-8 -*-
"""去掉 prev_volume 后重跑算子对比。

两个变体：
  drop    : 只去掉 prev_volume（只剩静态地理特征，输出退化为逐格常数）
  dropcal : 去掉 prev_volume + 加 hour_of_day 通道（任务 = f(static, hour)）

6 个算子 × 2 变体 × 3 seed @ grid 15。

用法:
    python experiments/run_no_prevvol.py
    python experiments/run_no_prevvol.py --report
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT_JSON = REPO / "experiments" / "no_prevvol_results.json"
PY = sys.executable
LR = "3e-3"
GRID = 15
SEEDS = [42, 43, 44]

VARIANTS = {
    "drop": ["--drop-prev-volume"],
    "dropcal": ["--drop-prev-volume", "--calendar-features"],
}
MODELS = ["mlp", "lightgcn", "phys_lightgcn", "chanmix_lightgcn",
          "gate_lightgcn", "cnn_res"]


def load():
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(variant, model, seed, grid=GRID):
    rn = f"npv_{variant}_{model}_g{grid}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "variant": variant, "model": model, "grid": grid,
                "seed": seed, "metrics": p["metrics"], "cached": True})
        print(f"  {rn}: cached", flush=True)
        return
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "LOA",
            "--gnn-type", model, "--grid-size", str(grid),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", LR, "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--run-name", rn] + VARIANTS[variant]
    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "variant": variant, "model": model, "grid": grid,
                "seed": seed, "error": f"rc={proc.returncode}"})
        print(f"  {rn}: FAILED rc={proc.returncode}", flush=True)
        return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "variant": variant, "model": model, "grid": grid,
            "seed": seed, "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f}  MAE={p['metrics']['mae_all']:.3f}  ({dt:.0f}s)",
          flush=True)


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0)


def report():
    rows = [r for r in load() if "metrics" in r]
    T = {}
    for r in rows:
        T.setdefault((r["variant"], r["model"]), {})[r["seed"]] = r["metrics"]
    T403 = 4.303
    for variant, label in (("drop", "drop：仅去掉 prev_volume（逐格常数）"),
                           ("dropcal", "dropcal：去掉 prev_volume + hour_of_day")):
        if not any(k[0] == variant for k in T):
            continue
        print("=" * 96)
        print(label)
        print("=" * 96)
        print(f"{'model':<20}{'n':>3}{'R2_all':>19}{'MAE_all':>17}")
        for m in MODELS:
            d = T.get((variant, m), {})
            if not d:
                continue
            v = [d[s]["r2_all"] for s in sorted(d)]
            a, sd = ms(v)
            mae, _ = ms([d[s]["mae_all"] for s in sorted(d)])
            print(f"{m:<20}{len(v):>3}{a:>11.5f}±{sd:.5f}{mae:>10.3f}")
        base = T.get((variant, "mlp"), {})
        if base:
            print("\n  配对差 ΔR2 相对 mlp（同 seed）:")
            for m in MODELS:
                if m == "mlp":
                    continue
                cur = T.get((variant, m), {})
                common = sorted(set(base) & set(cur))
                if len(common) < 2:
                    continue
                ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
                a, sd = ms(ds)
                half = T403 * sd / (len(ds) ** 0.5)
                lo, hi = a - half, a + half
                verdict = "打平" if lo <= 0 <= hi else ("更好" if a > 0 else "更差")
                print(f"    {m:<20} Δ={a:+.5f}  95%CI[{lo:+.5f}, {hi:+.5f}]  "
                      f"胜 {sum(1 for x in ds if x > 0)}/{len(ds)}  -> {verdict}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        jobs = [(v, m, s) for v in VARIANTS for m in MODELS for s in SEEDS]
        print(f"共 {len(jobs)} 个 run", flush=True)
        for i, (v, m, s) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {v}/{m}/s{s}", flush=True)
            run_one(v, m, s)
        print("done", flush=True)
    report()
