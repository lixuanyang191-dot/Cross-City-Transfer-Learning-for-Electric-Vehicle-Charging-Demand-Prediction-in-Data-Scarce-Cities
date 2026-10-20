# -*- coding: utf-8 -*-
"""网格密度扫描：格子越大，"跨格充电"就越少，空间算子应该越没用。

假设：15x15 覆盖整个洛杉矶，每格约 13x13 km，格内需求已被聚合，
      跨格流动占比很低 ⇒ 空间算子没有可学的耦合。
      把格子变小（grid 25 / 35 / 45），跨格流动的相对占比上升，
      图模型相对 mlp 的劣势应当收窄、甚至反转。

做法：只变 grid_size，其余完全不变（LOA / 400h / 25ep / lr 3e-3 / batch 16 /
      threads 1 / 同一 seed 集合），所以任何差异都归因于网格密度。

grid=15 的基线直接复用 experiments/three_networks_results.json 里 lr=3e-3 的
`tuned_*` run（seed 42-47），无需重跑。

用法:
    python experiments/run_gridsize_sweep.py --grids 25 35 --seeds 42 43 44
    python experiments/run_gridsize_sweep.py --report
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
RESULT_JSON = REPO / "experiments" / "gridsize_results.json"
THREE_JSON = REPO / "experiments" / "three_networks_results.json"
PY = sys.executable

MODELS = ["mlp", "lightgcn", "sp_lightgcn", "chanmix_lightgcn", "gate_lightgcn", "cnn_res"]
LR = "3e-3"


def run_one(grid: int, model: str, seed: int) -> dict:
    rn = f"gs{grid}_{model}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        return {"run": rn, "grid": grid, "model": model, "seed": seed,
                "metrics": p["metrics"], "cached": True}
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
        return {"run": rn, "grid": grid, "model": model, "seed": seed,
                "error": f"rc={proc.returncode}", "seconds": dt}
    p = json.load(open(mfile, encoding="utf-8"))
    return {"run": rn, "grid": grid, "model": model, "seed": seed,
            "metrics": p["metrics"], "seconds": dt}


def load(path: Path) -> list:
    return json.load(open(path, encoding="utf-8")) if path.exists() else []


def append(row: dict) -> None:
    rows = [r for r in load(RESULT_JSON) if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    return m, (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def collect() -> dict:
    """{(grid, model): {seed: r2_all}} — grid 15 来自 tuned_*，其余来自 gs*_"""
    table: dict = {}
    for r in load(THREE_JSON):
        if "metrics" in r and r["run"].startswith("tuned_"):
            table.setdefault((15, r["model"]), {})[r["seed"]] = r["metrics"]["r2_all"]
    for r in load(RESULT_JSON):
        if "metrics" in r:
            table.setdefault((r["grid"], r["model"]), {})[r["seed"]] = r["metrics"]["r2_all"]
    return table


def report(grids: list, seeds: list) -> None:
    table = collect()
    T = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}

    print("=" * 104)
    print("R2_all by grid density (LOA, 400h, 25ep, lr=3e-3, paired seeds)")
    print("=" * 104)
    hdr = f"{'model':<20}" + "".join(f"{'grid ' + str(g):>16}" for g in grids)
    print(hdr)
    for model in MODELS:
        line = f"{model:<20}"
        for g in grids:
            d = table.get((g, model), {})
            vals = [d[s] for s in d]
            if not vals:
                line += f"{'-':>16}"
                continue
            m, s = ms(vals)
            line += f"{m:>10.4f}±{s:.4f}"
        print(line)
    print()
    print("cells: " + "  ".join(f"grid {g} = {g*g}" for g in grids))
    print()

    print("-" * 104)
    print("核心问题：图模型相对 mlp 的差距，随网格加密怎么变？（Δ = model - mlp，同 seed 配对）")
    print("-" * 104)
    for model in MODELS:
        if model == "mlp":
            continue
        print(f"  {model}")
        for g in grids:
            base = table.get((g, "mlp"), {})
            cur = table.get((g, model), {})
            common = sorted(set(base) & set(cur))
            ds = [cur[s] - base[s] for s in common]
            if len(ds) < 2:
                continue
            m, s = ms(ds)
            half = T.get(len(ds), 2.0) * s / (len(ds) ** 0.5)
            lo, hi = m - half, m + half
            v = "打平" if lo <= 0 <= hi else ("更好" if m > 0 else "更差")
            print(f"      grid {g:<3} n={len(ds)}  Δ={m:+.4f}  95%CI[{lo:+.4f}, {hi:+.4f}]  "
                  f"胜 {sum(1 for x in ds if x > 0)}/{len(ds)}  -> {v}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", type=int, nargs="+", default=[25, 35])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        total = len(a.grids) * len(MODELS) * len(a.seeds)
        n = 0
        for g in a.grids:
            for model in MODELS:
                for seed in a.seeds:
                    n += 1
                    print(f"[{n}/{total}] gs{g} {model} s{seed}", flush=True)
                    append(run_one(g, model, seed))
        print("grid sweep done", flush=True)
    report(sorted(set(a.grids) | {15}), a.seeds)
