# -*- coding: utf-8 -*-
"""汇总 phys_lightgcn 与各基线在各网格密度下的配对对比。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments"


def load(name):
    p = EXP / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else []


def table():
    """{(grid, model): {seed: r2}}"""
    T = {}
    # grid 15 的基线来自 tuned_*
    for r in load("three_networks_results.json"):
        if "metrics" in r and r["run"].startswith("tuned_"):
            T.setdefault((15, r["model"]), {})[r["seed"]] = r["metrics"]["r2_all"]
    for r in load("gridsize_results.json"):
        if "metrics" in r:
            T.setdefault((r["grid"], r["model"]), {})[r["seed"]] = r["metrics"]["r2_all"]
    for r in load("phys_results.json"):
        if "metrics" in r:
            tag = "phys" if abs(r["t"] - 0.1) < 1e-9 else f"phys_t{r['t']:g}"
            T.setdefault((r["grid"], tag), {})[r["seed"]] = r["metrics"]["r2_all"]
    return T


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0)


def main():
    T = table()
    seeds = [42, 43, 44]
    grids = [15, 25, 35, 45]
    models = ["mlp", "sp_lightgcn", "phys", "chanmix_lightgcn", "gate_lightgcn", "cnn_res"]

    print("=" * 104)
    print("R2_all（LOA / 400h / 25ep / lr=3e-3 / seed 42-44 配对）")
    print("=" * 104)
    print(f"{'model':<20}" + "".join(f"{'grid ' + str(g):>20}" for g in grids))
    for m in models:
        line = f"{m:<20}"
        for g in grids:
            d = T.get((g, m), {})
            v = [d[s] for s in seeds if s in d]
            if not v:
                line += f"{'-':>20}"
                continue
            a, s = ms(v)
            line += f"{a:>11.5f}±{s:.4f}"
        print(line)
    print()

    print("-" * 104)
    print("Δ = model − mlp（同 seed 配对，n=3，t(2)=4.303）")
    print("-" * 104)
    for m in models:
        if m == "mlp":
            continue
        print(f"  {m}")
        for g in grids:
            base = T.get((g, "mlp"), {})
            cur = T.get((g, m), {})
            common = [s for s in seeds if s in base and s in cur]
            if len(common) < 2:
                continue
            ds = [cur[s] - base[s] for s in common]
            a, s = ms(ds)
            half = 4.303 * s / (len(ds) ** 0.5)
            lo, hi = a - half, a + half
            v = "打平" if lo <= 0 <= hi else ("更好" if a > 0 else "更差")
            wins = sum(1 for x in ds if x > 0)
            print(f"      grid {g:<3} Δ={a:+.5f}  95%CI[{lo:+.5f}, {hi:+.5f}]  "
                  f"胜 {wins}/{len(ds)}  -> {v}")
        print()

    print("-" * 104)
    print("t 敏感性（grid 45）：t = w1/(w1+w2)，越小径向衰减越平（t=0.5 即 sp_lightgcn）")
    print("-" * 104)
    for tag in ["phys_t0", "phys", "phys_t0.25"]:
        d = T.get((45, tag), {})
        v = [d[s] for s in seeds if s in d]
        if v:
            a, s = ms(v)
            print(f"  {tag:<14} R2={a:.5f}±{s:.4f}   （mlp={ms([T[(45,'mlp')][x] for x in seeds])[0]:.5f}）")


if __name__ == "__main__":
    main()
