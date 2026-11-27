# -*- coding: utf-8 -*-
"""用 API 加权邻接替换均匀 4 邻域，检验"真实连通性"是否带来增益。

城市 SZH（唯一有百度连通性数据的城市）。
任务：--drop-prev-volume --calendar-features（此前已验证空间信息在此任务上有用）。

对比阶梯（同为 mlp_plus_neighbour，只换邻接矩阵）：
  mlp                  无邻居通道（下界参照）
  mn_uniform420        均匀 4 邻域，全部 420 条边（论文现状）
  mn_uniform174        均匀，仅 174 条两端有站点的边（隔离"稀疏性"）
  mn_time              w = 1/通行时间
  mn_detour            w = 1/绕行比
  mn_speed             w = 有效速度（用户最初的设想）

6 配置 × 6 seed = 36 run。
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
RESULT_JSON = REPO / "experiments" / "connectivity_results.json"
PY = sys.executable
LR = "3e-3"
GRID = 15
CITY = "SZH"
SEEDS = [42, 43, 44, 45, 46, 47]

ADJ = REPO / "experiments" / "adjacency"

CONFIGS = [
    ("mlp", None, None),
    ("mn_uniform420", "mlp_plus_neighbour", None),
    ("mn_uniform174", "mlp_plus_neighbour", ADJ / "adj_uniform174_g15.npz"),
    ("mn_time", "mlp_plus_neighbour", ADJ / "adj_time_g15.npz"),
    ("mn_detour", "mlp_plus_neighbour", ADJ / "adj_detour_g15.npz"),
    ("mn_speed", "mlp_plus_neighbour", ADJ / "adj_speed_g15.npz"),
]


def load():
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_one(tag, gnn, adj, seed):
    rn = f"conn_{tag}_g{GRID}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "tag": tag, "gnn": gnn, "adj": str(adj) if adj else None,
                "seed": seed, "metrics": p["metrics"], "cached": True})
        print(f"  {rn}: cached", flush=True)
        return
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", CITY,
            "--gnn-type", gnn or "mlp", "--grid-size", str(GRID),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", LR, "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features",
            "--run-name", rn]
    if adj:
        args += ["--adjacency-npz", str(adj)]
    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "tag": tag, "gnn": gnn, "adj": str(adj) if adj else None,
                "seed": seed, "error": f"rc={proc.returncode}"})
        print(f"  {rn}: FAILED rc={proc.returncode}", flush=True)
        return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "tag": tag, "gnn": gnn, "adj": str(adj) if adj else None,
            "seed": seed, "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f} ({dt:.0f}s)", flush=True)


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
    print("=" * 92)
    print(f"SZH / grid {GRID} / drop-prev-volume + calendar / mlp_plus_neighbour 换邻接")
    print("=" * 92)
    print(f"{'config':<18}{'n':>3}{'R2_all':>18}{'MAE_all':>14}{'R2_active':>18}")
    for tag, _, _ in CONFIGS:
        d = T.get(tag, {})
        if not d:
            continue
        v = [d[s]["r2_all"] for s in sorted(d)]
        mae = [d[s]["mae_all"] for s in sorted(d)]
        ra = [d[s].get("r2_active", float("nan")) for s in sorted(d)]
        a, sa = ms(v); b, sb = ms(mae); c, sc = ms(ra)
        print(f"{tag:<18}{len(v):>3}{a:>11.5f}±{sa:.5f}{b:>9.3f}±{sb:.3f}{c:>11.5f}±{sc:.5f}")
    print()
    print("-" * 92)
    print("配对差 ΔR2_all（同 seed），基准 mlp；t(5)=2.571")
    print("-" * 92)
    base = T.get("mlp", {})
    T6 = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447}
    for tag, _, _ in CONFIGS:
        if tag == "mlp":
            continue
        cur = T.get(tag, {})
        common = sorted(set(base) & set(cur))
        if len(common) < 2:
            continue
        ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
        m, sd = ms(ds)
        half = T6.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
        lo, hi = m - half, m + half
        v = "打平" if lo <= 0 <= hi else ("更好" if m > 0 else "更差")
        print(f"  {tag:<18} Δ={m:+.5f}  95%CI[{lo:+.5f}, {hi:+.5f}]  "
              f"胜 {sum(1 for x in ds if x > 0)}/{len(ds)}  -> {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        jobs = [(t, g, adj, s) for t, g, adj in CONFIGS for s in SEEDS]
        print(f"共 {len(jobs)} 个 run，城市 {CITY}", flush=True)
        for i, (t, g, adj, s) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {t} s{s}", flush=True)
            run_one(t, g, adj, s)
        print("done", flush=True)
    report()
