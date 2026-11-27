# -*- coding: utf-8 -*-
"""对照实验：随机权重 vs 真实 API 权重。

目的：排除"任何非均匀权重都能带来同样增益"这一替代解释。
若随机打乱的权重也得到 +0.0014，则增益并非来自真实连通性。

三种对照（边集完全相同 174 条，只有权重不同）：
  mn_shuf0/1/2   : 把时间权重的取值在多条边上随机置换（3 个不同置换）
  mn_dir         : 仅按方向给权重（纵向 2.67km 与横向 5.11km 不同），
                   等价于"只知道距离、不知道真实连通性"
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
OUT = REPO / "outputs"
RESULT_JSON = REPO / "experiments" / "connectivity_results.json"
ADJ = REPO / "experiments" / "adjacency"
PY = sys.executable
SEEDS = [42, 43, 44, 45, 46, 47]
GRID = 15


def load():
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def build_controls():
    base = np.load(ADJ / f"adj_time_g{GRID}.npz")["adj"]
    iu = np.triu_indices(base.shape[0], k=1)
    vals = base[iu]
    nz = vals > 0
    real = vals[nz]
    print(f"基础边权: {len(real)} 条，mean={real.mean():.4f} CV={real.std(ddof=1)/real.mean():.3f}")

    out = []
    for k in range(3):
        rng = np.random.default_rng(1000 + k)
        perm = rng.permutation(real) / real.mean()
        A = np.zeros_like(base)
        tmp = vals.copy()
        tmp[nz] = perm
        A[iu] = tmp
        A = A + A.T
        p = ADJ / f"adj_shuf{k}_g{GRID}.npz"
        np.savez_compressed(p, adj=A.astype(np.float32))
        out.append((f"mn_shuf{k}", p))
        print(f"  shuf{k}: 保存 {p.name}")

    # 方向对照：纵向(2.67km)与横向(5.11km)分别给固定权重
    A = np.zeros_like(base)
    for i in range(base.shape[0]):
        for j in range(base.shape[0]):
            if base[i, j] <= 0:
                continue
            dr = abs(i // GRID - j // GRID)
            dc = abs(i % GRID - j % GRID)
            A[i, j] = 1.0 if (dr == 1 and dc == 0) else 0.5   # 纵向短边权重更高
    p = ADJ / f"adj_dir_g{GRID}.npz"
    np.savez_compressed(p, adj=A.astype(np.float32))
    out.append(("mn_dir", p))
    print(f"  dir: 保存 {p.name}（纵向 1.0 / 横向 0.5）")
    return out


def run_one(tag, adj, seed):
    rn = f"conn_{tag}_g{GRID}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "tag": tag, "gnn": "mlp_plus_neighbour",
                "adj": str(adj), "seed": seed, "metrics": p["metrics"], "cached": True})
        print(f"  {rn}: cached", flush=True)
        return
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", "SZH",
            "--gnn-type", "mlp_plus_neighbour", "--grid-size", str(GRID),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", "3e-3", "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features",
            "--adjacency-npz", str(adj), "--run-name", rn]
    logdir = REPO / "experiments" / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "tag": tag, "gnn": "mlp_plus_neighbour",
                "adj": str(adj), "seed": seed, "error": f"rc={proc.returncode}"})
        print(f"  {rn}: FAILED", flush=True); return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "tag": tag, "gnn": "mlp_plus_neighbour",
            "adj": str(adj), "seed": seed, "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f} ({dt:.0f}s)", flush=True)


def report():
    rows = [r for r in load() if "metrics" in r]
    T = {}
    for r in rows:
        T.setdefault(r["tag"], {})[r["seed"]] = r["metrics"]
    def ms(xs):
        n = len(xs); m = sum(xs) / n
        return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0)
    TT = {5: 2.776, 6: 2.571}
    print("=" * 90)
    print("对照实验：真实权重 vs 随机权重 vs 方向权重（SZH，6 seed，同边集）")
    print("=" * 90)
    print(f"{'config':<14}{'n':>3}{'R2_all':>18}")
    for tag in ["mn_uniform174", "mn_time", "mn_shuf0", "mn_shuf1", "mn_shuf2", "mn_dir"]:
        d = T.get(tag, {})
        if not d: continue
        v = [d[s]["r2_all"] for s in sorted(d)]
        m, sd = ms(v)
        print(f"{tag:<14}{len(v):>3}{m:>12.5f}±{sd:.5f}")
    print()
    base = T.get("mn_uniform174", {})
    print("-" * 90)
    print("vs mn_uniform174（均匀同边集）的配对差")
    print("-" * 90)
    for tag in ["mn_time", "mn_shuf0", "mn_shuf1", "mn_shuf2", "mn_dir"]:
        cur = T.get(tag, {})
        common = sorted(set(base) & set(cur))
        if len(common) < 2: continue
        ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
        m, sd = ms(ds)
        half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
        lo, hi = m - half, m + half
        v = "显著" if (lo > 0 or hi < 0) else "不显著"
        print(f"  {tag:<14} Δ={m:+.5f}  95%CI[{lo:+.5f},{hi:+.5f}]  "
              f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}  {v}")
    print()
    print("判读：若 mn_time 显著 > 随机权重，则增益确实来自真实连通性；")
    print("      若随机权重也显著 > 均匀，说明'打破均匀'本身就有正则效应。")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        ctrls = build_controls()
        jobs = [(t, p, s) for t, p in ctrls for s in SEEDS]
        print(f"\n共 {len(jobs)} 个 run", flush=True)
        for i, (t, p, s) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {t} s{s}", flush=True)
            run_one(t, p, s)
        print("done", flush=True)
        report()
