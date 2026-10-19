# -*- coding: utf-8 -*-
"""三网络对比实验：固定核 LightGCN vs 21 参数通道调制 vs CNN。

设计原则
--------
* 三个模型共用**同一个 9345 参数 MLP 头**，只换空间算子 —— 这是"空间算子
  该不该学"的干净消融，不把头部容量混进来。
* chanmix_lightgcn 初始化时与 lightgcn 逐位相等（max|Δ|=0），所以它测到的任何
  差异都只能归因于"学习混合权重"本身。
* 单城 LOA、400h 窗口、同一划分、同一 seed 集合 —— 配对比较。
* 每个模型单独扫学习率，避免"比的是调参运气"。

用法
----
    python experiments/run_three_networks.py --stage a
    python experiments/run_three_networks.py --stage b
    python experiments/run_three_networks.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT_JSON = REPO / "experiments" / "three_networks_results.json"

PY = sys.executable

# ----------------------------------------------------------------------------- grid
MODELS_A = ["mlp", "lightgcn", "sp_lightgcn", "chanmix_lightgcn", "cnn"]
SEEDS_A = [42, 43, 44, 45, 46, 47]

MODELS_B = ["mlp", "lightgcn", "chanmix_lightgcn", "cnn"]
LRS_B = ["3e-4", "1e-3", "3e-3"]
SEEDS_B = [42, 43]

# Stage C: every model at its own best learning rate (stage B found 3e-3 for all),
# 6 seeds, so the final comparison is not confounded by unequal tuning.
MODELS_C = ["mlp", "lightgcn", "sp_lightgcn", "chanmix_lightgcn", "cnn", "cnn_res"]
LR_C = "3e-3"

BASE_ARGS = dict(
    city="LOA",
    epochs=25,
    batch_size=16,
    lightgcn_layers=3,
    max_hours=400,
    threads=1,
)


def run_one(model: str, seed: int, lr: str, run_name: str, extra: dict | None = None) -> dict:
    """Run one configuration; return the parsed metrics (or an error record)."""
    mdir = OUT / run_name
    mfile = mdir / "metrics.json"
    if mfile.exists():
        try:
            return {"run": run_name, "model": model, "seed": seed, "lr": lr,
                    "metrics": json.load(open(mfile, encoding="utf-8"))["metrics"],
                    "history": json.load(open(mfile, encoding="utf-8"))["history"],
                    "cached": True}
        except Exception:
            pass

    args = [
        PY, "-m", "stable_gcn_mlp.run_single",
        "--data-root", DATA_ROOT,
        "--city", BASE_ARGS["city"],
        "--gnn-type", model,
        "--lightgcn-layers", str(BASE_ARGS["lightgcn_layers"]),
        "--epochs", str(BASE_ARGS["epochs"]),
        "--batch-size", str(BASE_ARGS["batch_size"]),
        "--learning-rate", lr,
        "--max-hours", str(BASE_ARGS["max_hours"]),
        "--seed", str(seed),
        "--threads", str(BASE_ARGS["threads"]),
        "--log-every", "0",
        "--run-name", run_name,
    ]
    if extra:
        for k, v in extra.items():
            args += [k, str(v)]

    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{run_name}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0

    if proc.returncode != 0 or not mfile.exists():
        return {"run": run_name, "model": model, "seed": seed, "lr": lr,
                "error": f"rc={proc.returncode}", "seconds": dt}

    payload = json.load(open(mfile, encoding="utf-8"))
    return {"run": run_name, "model": model, "seed": seed, "lr": lr,
            "metrics": payload["metrics"], "history": payload["history"],
            "seconds": dt, "n_params": payload.get("n_parameters")}


def load_results() -> list:
    if RESULT_JSON.exists():
        return json.load(open(RESULT_JSON, encoding="utf-8"))
    return []


def save_results(rows: list) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def append(row: dict) -> None:
    rows = load_results()
    rows = [r for r in rows if r.get("run") != row["run"]]
    rows.append(row)
    save_results(rows)


def stage_a() -> None:
    total = len(MODELS_A) * len(SEEDS_A)
    n = 0
    for model in MODELS_A:
        for seed in SEEDS_A:
            n += 1
            rn = f"three_{model}_s{seed}"
            print(f"[{n}/{total}] {rn}", flush=True)
            append(run_one(model, seed, "1e-3", rn))
    print("stage A done", flush=True)


def stage_b() -> None:
    total = len(MODELS_B) * len(LRS_B) * len(SEEDS_B)
    n = 0
    for model in MODELS_B:
        for lr in LRS_B:
            for seed in SEEDS_B:
                n += 1
                rn = f"lr_{model}_{lr}_s{seed}".replace("e-", "e")
                print(f"[{n}/{total}] {rn}", flush=True)
                append(run_one(model, seed, lr, rn))
    print("stage B done", flush=True)


def stage_c() -> None:
    total = len(MODELS_C) * len(SEEDS_A)
    n = 0
    for model in MODELS_C:
        for seed in SEEDS_A:
            n += 1
            rn = f"tuned_{model}_s{seed}"
            print(f"[{n}/{total}] {rn}", flush=True)
            append(run_one(model, seed, LR_C, rn))
    print("stage C done", flush=True)


# ----------------------------------------------------------------------------- report
def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, var ** 0.5


def paired_delta(rows, model_a, model_b, key="r2_all", seeds=None):
    """Δ = b − a, paired on seed."""
    by = {}
    for r in rows:
        if "metrics" not in r:
            continue
        by.setdefault(r["model"], {}).setdefault(r["seed"], {})[key] = r["metrics"].get(key)
    a = by.get(model_a, {})
    b = by.get(model_b, {})
    common = sorted(set(a) & set(b))
    if seeds:
        common = [s for s in common if s in seeds]
    ds = [b[s][key] - a[s][key] for s in common if None not in (a[s][key], b[s][key])]
    if len(ds) < 2:
        return None
    m, sd = mean_std(ds)
    wins = sum(1 for d in ds if d > 0)
    return dict(mean=m, std=sd, n=len(ds), wins=wins, deltas=ds)


def report() -> None:
    rows = [r for r in load_results() if "metrics" in r]
    if not rows:
        print("no results yet")
        return

    print("=" * 96)
    print("STAGE A — LOA / 400h / 25ep / lr=1e-3 / paired over seeds")
    print("=" * 96)
    print(f"{'model':<20}{'n':>3}{'R2_all':>18}{'MAE_all':>18}{'R2_active':>18}")
    for model in MODELS_A:
        sub = [r for r in rows if r["model"] == model and r["lr"] == "1e-3"
               and r["run"].startswith("three_")]
        if not sub:
            continue
        r2 = [r["metrics"]["r2_all"] for r in sub]
        mae = [r["metrics"]["mae_all"] for r in sub]
        r2a = [r["metrics"].get("r2_active", float("nan")) for r in sub]
        m, s = mean_std(r2)
        m2, s2 = mean_std(mae)
        m3, s3 = mean_std(r2a)
        print(f"{model:<20}{len(sub):>3}{m:>10.5f}±{s:.5f}{m2:>10.3f}±{s2:.3f}{m3:>10.5f}±{s3:.5f}")

    print()
    print("-" * 96)
    print("配对差 ΔR2_all 相对 mlp（同 seed），95% CI 用 t 分布")
    print("-" * 96)
    T = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
    for model in MODELS_A:
        if model == "mlp":
            continue
        d = paired_delta(rows, "mlp", model)
        if not d:
            continue
        tcrit = T.get(d["n"], 2.0)
        half = tcrit * d["std"] / (d["n"] ** 0.5)
        lo, hi = d["mean"] - half, d["mean"] + half
        sig = "含0" if lo <= 0 <= hi else ("更好" if d["mean"] > 0 else "更差")
        print(f"  {model:<20} Δ={d['mean']:+.5f}  [{lo:+.5f}, {hi:+.5f}]  "
              f"n={d['n']} 胜出 {d['wins']}/{d['n']}  -> {sig}")

    print()
    print("-" * 96)
    print("STAGE B — 每个模型自己的学习率扫描（按 R2_all 取最优 lr）")
    print("-" * 96)
    for model in MODELS_B:
        print(f"  {model}")
        for lr in LRS_B:
            sub = [r for r in rows if r["model"] == model and r["lr"] == lr
                   and r["run"].startswith("lr_")]
            if not sub:
                continue
            m, s = mean_std([r["metrics"]["r2_all"] for r in sub])
            print(f"      lr={lr:<6} n={len(sub)}  R2_all={m:.5f}±{s:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b", "c", "report", "all"], default="report")
    a = ap.parse_args()
    if a.stage in ("a", "all"):
        stage_a()
    if a.stage in ("b", "all"):
        stage_b()
    if a.stage in ("c", "all"):
        stage_c()
    if a.stage in ("report", "all"):
        report()
