# -*- coding: utf-8 -*-
"""跨城市迁移版：5 源城 → SZH，2% 微调预算，比较五个空间算子。

模型：mlp / lightgcn / chanmix_lightgcn / gate_lightgcn / cnn (+ cnn_res 作为公平版 CNN)

设置沿用上游 `docs/复现清单.md` 的权威命令：
    5 源城 (LOA,AMS,JHB,MEL,SPO) → SZH, 2% 微调, pretrain 150ep, finetune 50ep,
    finetune lr 3e-4, --threads 1, 单线程。

三个协议一次跑出：TO(仅目标), PO(仅预训练), FT(微调)。

用法:
    python experiments/run_transfer_three_networks.py --seeds 42 43 44
    python experiments/run_transfer_three_networks.py --report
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
RESULT_JSON = REPO / "experiments" / "transfer_results.json"
PY = sys.executable

MODELS = ["mlp", "lightgcn", "chanmix_lightgcn", "gate_lightgcn", "cnn", "cnn_res"]

BASE = [
    "--data-root", DATA_ROOT,
    "--pretrain-cities", "LOA,AMS,JHB,MEL,SPO",
    "--finetune-city", "SZH",
    "--epochs", "150",
    "--finetune-epochs", "50",
    "--finetune-learning-rate", "3e-4",
    "--finetune-ratio", "0.02",
    "--threads", "1",
    "--log-every", "0",
    # 默认 'source' 会用源城 scaler 变换目标城特征，实测 prev_volume 有 26% 被截断，
    # 于是 PO 的 R² 量的是 scaler 错配而不是迁移质量（上游缺陷档案 C2）。
    # 'target' 只用目标城的特征统计量（不含需求标签，且与 FT 看见的特征范围一致）。
    "--zero-shot-feature-scope", "target",
]


def dig(d, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def run_one(model: str, seed: int, run_name: str) -> dict:
    mfile = OUT / run_name / "metrics.json"
    if mfile.exists():
        payload = json.load(open(mfile, encoding="utf-8"))
        return {"run": run_name, "model": model, "seed": seed,
                "metrics": payload["metrics"], "cached": True}

    args = [PY, "-m", "stable_gcn_mlp.run_transfer",
            "--gnn-type", model, "--seed", str(seed),
            "--run-name", run_name] + BASE
    logdir = REPO / "experiments" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logdir / f"{run_name}.log", "w", encoding="utf-8") as lf:
        proc = subprocess.run(args, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0 or not mfile.exists():
        return {"run": run_name, "model": model, "seed": seed,
                "error": f"rc={proc.returncode}", "seconds": dt}
    payload = json.load(open(mfile, encoding="utf-8"))
    return {"run": run_name, "model": model, "seed": seed,
            "metrics": payload["metrics"], "seconds": dt}


def load() -> list:
    return json.load(open(RESULT_JSON, encoding="utf-8")) if RESULT_JSON.exists() else []


def save(rows: list) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(RESULT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def append(row: dict) -> None:
    rows = [r for r in load() if r.get("run") != row["run"]]
    rows.append(row)
    save(rows)


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    return m, (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def report() -> None:
    rows = [r for r in load() if "metrics" in r]
    if not rows:
        print("no results yet")
        return
    protos = [("finetune", "FT 微调"), ("pretrain_only", "PO 仅预训练"), ("target_only", "TO 仅目标")]
    for key, label in protos:
        print("=" * 96)
        print(f"{label}  — 5 源城 → SZH, 2% 微调预算")
        print("=" * 96)
        print(f"{'model':<20}{'n':>3}{'R2_all':>19}{'MAE_all':>17}{'rho2':>19}")
        got = {}
        for model in MODELS:
            sub = [r for r in rows if r["model"] == model and r["run"].startswith("tr_")]
            vals, maes, rhos = [], [], []
            for r in sub:
                m = r["metrics"].get(key) or {}
                if not m:
                    continue
                if m.get("r2_all") is None:
                    continue
                vals.append(m["r2_all"])
                if m.get("mae_all") is not None:
                    maes.append(m["mae_all"])
                rho = m.get("shape_quality_all")
                if rho is None:
                    rho = m.get("shape_quality") or m.get("rho2")
                if rho is not None:
                    rhos.append(rho)
            if not vals:
                continue
            got[model] = sub
            a, sa = ms(vals)
            b, sb = ms(maes) if maes else (float("nan"), 0.0)
            c, sc = ms(rhos) if rhos else (float("nan"), 0.0)
            print(f"{model:<20}{len(vals):>3}{a:>11.5f}±{sa:.5f}{b:>10.3f}±{sb:.3f}{c:>11.5f}±{sc:.5f}")

        if "mlp" in got:
            print("\n  配对差 ΔR2_all 相对 mlp（同 seed）：")
            T = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
            base = {}
            for r in got["mlp"]:
                m = r["metrics"].get(key) or {}
                if m.get("r2_all") is not None:
                    base[r["seed"]] = m["r2_all"]
            for model in MODELS:
                if model == "mlp" or model not in got:
                    continue
                cur = {}
                for r in got[model]:
                    m = r["metrics"].get(key) or {}
                    if m.get("r2_all") is not None:
                        cur[r["seed"]] = m["r2_all"]
                common = sorted(set(base) & set(cur))
                ds = [cur[s] - base[s] for s in common]
                if len(ds) < 2:
                    continue
                a, sa = ms(ds)
                half = T.get(len(ds), 2.0) * sa / (len(ds) ** 0.5)
                lo, hi = a - half, a + half
                v = "打平(含0)" if lo <= 0 <= hi else ("更好" if a > 0 else "更差")
                print(f"    {model:<20} Δ={a:+.5f}  95%CI[{lo:+.5f}, {hi:+.5f}]  "
                      f"胜 {sum(1 for d in ds if d > 0)}/{len(ds)}  -> {v}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--models", type=str, nargs="+", default=MODELS)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    if not a.report:
        total = len(a.models) * len(a.seeds)
        n = 0
        for model in a.models:
            for seed in a.seeds:
                n += 1
                rn = f"tr_{model}_s{seed}"
                print(f"[{n}/{total}] {rn}", flush=True)
                append(run_one(model, seed, rn))
        print("transfer grid done", flush=True)
    report()
