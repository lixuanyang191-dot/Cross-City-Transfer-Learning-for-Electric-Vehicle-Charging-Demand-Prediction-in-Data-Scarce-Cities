# -*- coding: utf-8 -*-
"""在 TravelTime 覆盖的境外城市上检验「真实连通性作为边权」是否有增益。

城市：AMS（208 边）与 LOA（109 边）——边数足够；MEL/SPO/JHB 边数太少，仅供参考。

对比（均为 mlp_plus_neighbour，只换邻接）：
  mlp                无邻居通道
  mn_u420            均匀 4 邻域，全部 420 条边（论文现状）
  mn_uocc            均匀，仅"两端有站点且可路由"的边
  mn_tt              24 小时平均的 w = 1/通行时间
  mn_tdir            方向权重对照（纵向 2.67km=1.0 / 横向 5.11km=0.5）
  mn_tshuf           随机置换对照（3 个置换）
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
RESULT = REPO / "experiments" / "tt_connectivity_results.json"
ADJ = REPO / "experiments" / "adjacency_tt"
PY = sys.executable
SEEDS = [42, 43, 44, 45, 46, 47]
GRID = 15
CITIES = ["AMS", "LOA"]
N_SHUF = 3

CONFIGS = [
    ("mlp", None),
    ("mn_u420", None),
    ("mn_uocc", "occ"),
    ("mn_tt", "time"),
    ("mn_tdir", "dir"),
] + [(f"mn_tshuf{k}", f"shuf{k}") for k in range(N_SHUF)]


def load():
    return json.load(open(RESULT, encoding="utf-8")) if RESULT.exists() else []


def append(row):
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    json.dump(rows, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def build_controls(city):
    """方向权重 + 随机置换，写到 adjacency_tt 目录。"""
    base = np.load(ADJ / f"adj_tt_{city}_time_g{GRID}.npz")["adj"]
    iu = np.triu_indices(base.shape[0], k=1)
    vals = base[iu]
    nz = vals > 0
    real = vals[nz]

    out = {}
    # 方向权重
    A = np.zeros_like(base)
    for i in range(base.shape[0]):
        for j in range(base.shape[0]):
            if base[i, j] <= 0:
                continue
            dr = abs(i // GRID - j // GRID)
            dc = abs(i % GRID - j % GRID)
            A[i, j] = 1.0 if (dr == 1 and dc == 0) else 0.5
    p = ADJ / f"adj_tt_{city}_dir_g{GRID}.npz"
    np.savez_compressed(p, adj=A.astype(np.float32))
    out["dir"] = p

    # 随机置换
    for k in range(N_SHUF):
        rng = np.random.default_rng(2000 + k)
        perm = rng.permutation(real) / real.mean()
        A = np.zeros_like(base)
        tmp = vals.copy()
        tmp[nz] = perm
        A[iu] = tmp
        A = A + A.T
        p = ADJ / f"adj_tt_{city}_shuf{k}_g{GRID}.npz"
        np.savez_compressed(p, adj=A.astype(np.float32))
        out[f"shuf{k}"] = p
    return out


def run_one(city, tag, adj, seed):
    rn = f"tt_{city}_{tag}_g{GRID}_s{seed}"
    mfile = OUT / rn / "metrics.json"
    if mfile.exists():
        p = json.load(open(mfile, encoding="utf-8"))
        append({"run": rn, "city": city, "tag": tag, "seed": seed,
                "metrics": p["metrics"], "cached": True})
        return
    gnn = "mlp" if tag == "mlp" else "mlp_plus_neighbour"
    args = [PY, "-m", "stable_gcn_mlp.run_single",
            "--data-root", DATA_ROOT, "--city", city,
            "--gnn-type", gnn, "--grid-size", str(GRID),
            "--lightgcn-layers", "3", "--epochs", "25",
            "--learning-rate", "3e-3", "--batch-size", "16", "--max-hours", "400",
            "--seed", str(seed), "--threads", "1", "--log-every", "0",
            "--drop-prev-volume", "--calendar-features", "--run-name", rn]
    if adj:
        args += ["--adjacency-npz", str(adj)]
    logdir = REPO / "experiments" / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{rn}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        append({"run": rn, "city": city, "tag": tag, "seed": seed,
                "error": f"rc={proc.returncode}"})
        print(f"  {rn}: FAILED", flush=True)
        return
    p = json.load(open(mfile, encoding="utf-8"))
    append({"run": rn, "city": city, "tag": tag, "seed": seed,
            "metrics": p["metrics"], "seconds": dt})
    print(f"  {rn}: R2={p['metrics']['r2_all']:.5f} ({dt:.0f}s)", flush=True)


def ms(xs):
    n = len(xs); m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0)


def report():
    rows = [r for r in load() if "metrics" in r]
    if not rows:
        print("无结果"); return
    TT = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}
    for city in CITIES:
        T = {}
        for r in rows:
            if r["city"] == city:
                T.setdefault(r["tag"], {})[r["seed"]] = r["metrics"]
        if not T:
            continue
        print("=" * 96)
        print(f"{city} / grid {GRID} / drop-prev-volume + calendar / 换邻接")
        print("=" * 96)
        print(f"{'config':<14}{'n':>3}{'R2_all':>18}{'MAE_all':>15}")
        for tag, _ in CONFIGS:
            d = T.get(tag, {})
            if not d:
                continue
            v = [d[s]["r2_all"] for s in sorted(d)]
            mae = [d[s]["mae_all"] for s in sorted(d)]
            a, sa = ms(v); b, sb = ms(mae)
            print(f"{tag:<14}{len(v):>3}{a:>12.5f}±{sa:.5f}{b:>10.2f}±{sb:.2f}")
        print()
        base = T.get("mn_uocc", {})
        print("-" * 96)
        print("vs mn_uocc（同边集均匀权重）的配对差")
        print("-" * 96)
        for tag, _ in CONFIGS:
            if tag in ("mlp", "mn_u420", "mn_uocc"):
                continue
            cur = T.get(tag, {})
            common = sorted(set(base) & set(cur))
            if len(common) < 2:
                continue
            ds = [cur[s]["r2_all"] - base[s]["r2_all"] for s in common]
            m, sd = ms(ds)
            half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
            lo, hi = m - half, m + half
            v = "显著" if (lo > 0 or hi < 0) else "不显著"
            print(f"  {tag:<12} Δ={m:+.5f}  95%CI[{lo:+.5f},{hi:+.5f}]  "
                  f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}  {v}")
        # vs mlp
        b2 = T.get("mlp", {})
        if b2:
            print()
            for tag in ("mn_u420", "mn_uocc"):
                cur = T.get(tag, {})
                common = sorted(set(b2) & set(cur))
                if len(common) < 2:
                    continue
                ds = [cur[s]["r2_all"] - b2[s]["r2_all"] for s in common]
                m, sd = ms(ds)
                half = TT.get(len(ds), 2.0) * sd / (len(ds) ** 0.5)
                print(f"  {tag:<12} vs mlp  Δ={m:+.5f}  95%CI[{m-half:+.5f},{m+half:+.5f}]  "
                      f"胜 {sum(1 for x in ds if x>0)}/{len(ds)}")
        print()


if __name__ == "__main__":
    if "--report" not in sys.argv:
        jobs = []
        for city in CITIES:
            ctrl = build_controls(city)
            for tag, kind in CONFIGS:
                for s in SEEDS:
                    adj = None
                    if kind == "occ":
                        adj = ADJ / f"adj_tt_{city}_uniform_g{GRID}.npz"
                    elif kind == "time":
                        adj = ADJ / f"adj_tt_{city}_time_g{GRID}.npz"
                    elif kind in ctrl:
                        adj = ctrl[kind]
                    jobs.append((city, tag, adj, s))
        print(f"共 {len(jobs)} 个 run", flush=True)
        for i, (city, tag, adj, s) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {city} {tag} s{s}", flush=True)
            run_one(city, tag, adj, s)
        print("done", flush=True)
    report()
