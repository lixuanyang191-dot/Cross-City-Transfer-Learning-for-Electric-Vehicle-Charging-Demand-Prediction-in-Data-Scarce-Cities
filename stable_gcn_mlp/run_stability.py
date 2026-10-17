#!/usr/bin/env python3
"""Hyper-parameter stability sweep.

Question this answers
---------------------
"How much does the headline number move when I change a hyper-parameter, compared to
the irreducible cross-seed noise?"

For every configuration in the sweep we report ``mean +/- std`` over seeds, and for each
swept dimension we report the **spread across configurations** relative to the **spread
across seeds**.  A stable pipeline has ``spread_across_configs ~ spread_across_seeds``.

Usage
-----
    # one-parameter-at-a-time sweep, 3 seeds, LightGCN
    python -m stable_gcn_mlp.run_stability --city LOA --epochs 20 --max-hours 300

    # ranking stability between model variants (isolated vs graph propagation)
    python -m stable_gcn_mlp.run_stability --city LOA --epochs 20 --max-hours 300 \
        --gnn-types lightgcn,gcn_res,mlp --lr-grid 1e-3 --batch-grid 16
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cli import add_common_args, config_from_args
from .config import PROJECT_DIR
from .experiment import run_single


def _fmt(v: Optional[float], nd: int = 4) -> str:
    return "  n/a " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", type=str, default="LOA")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--lr-grid", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--batch-grid", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--epoch-grid", type=int, nargs="+", default=None,
                   help="optional sweep over training epochs")
    p.add_argument("--gnn-types", type=str, default="lightgcn",
                   help="comma-separated variants to compare (ranking stability)")
    p.add_argument("--metric", type=str, default="r2_all")
    p.add_argument("--report", type=Path, default=None)
    add_common_args(p)
    args = p.parse_args(argv)

    base_cfg = config_from_args(args)
    city = args.city.upper()
    variants = [v.strip() for v in args.gnn_types.split(",") if v.strip()]
    out_root = Path(args.output_dir) / f"stability_{city.lower()}_s{'_'.join(map(str, args.seeds))}"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print(f"STABILITY SWEEP | city={city} seeds={args.seeds} metric={args.metric}")
    print(f"  lr grid   : {args.lr_grid}")
    print(f"  batch grid: {args.batch_grid}")
    print(f"  variants  : {variants}")
    print("=" * 90, flush=True)

    records: List[Dict] = []

    def one(tag: str, gnn: str, seed: int, **train_over) -> Dict:
        cfg = copy.deepcopy(base_cfg)
        cfg.gnn_type = gnn
        cfg.seed = seed
        cfg.output_dir = out_root
        for k, v in train_over.items():
            setattr(cfg.train, k, v)
        run_name = f"{tag}_{gnn}_s{seed}"
        res = run_single(city, cfg, run_name=run_name)
        # keep the per-run directory but drop the bulky model file to save space
        model_file = out_root / run_name / "model.pt"
        if model_file.exists():
            model_file.unlink()
        rec = {
            "tag": tag,
            "gnn": gnn,
            "seed": seed,
            "lr": cfg.train.learning_rate,
            "batch": cfg.train.batch_size_hours,
            "epochs": cfg.train.epochs,
            "metric": res["metrics"].get(args.metric),
            "r2_all": res["metrics"].get("r2_all"),
            "mae_all": res["metrics"].get("mae_all"),
            "rmse_all": res["metrics"].get("rmse_all"),
            "wmape_all": res["metrics"].get("mape_all"),
            "r2_active": res["metrics"].get("r2_active"),
            "best_epoch": res["history"]["best_epoch"],
            "data_digest": res["data_digest"],
            "seconds": res["seconds"],
        }
        records.append(rec)
        print(f"  -> {run_name:52s} {args.metric}={_fmt(rec['metric'])} best_epoch={rec['best_epoch']}", flush=True)
        return rec

    t0 = time.time()
    # ------------------------------------------------------------------ baseline
    print("\n[1/4] baseline configuration", flush=True)
    base = [one("base", variants[0], s) for s in args.seeds]

    # ------------------------------------------------------------------ learning rate
    print("\n[2/4] learning-rate sweep", flush=True)
    lr_records: Dict[float, List[Dict]] = {}
    for lr in args.lr_grid:
        lr_records[lr] = [one(f"lr{lr:g}", variants[0], s, learning_rate=lr) for s in args.seeds]

    # ------------------------------------------------------------------ batch size
    print("\n[3/4] batch-size sweep", flush=True)
    bs_records: Dict[int, List[Dict]] = {}
    for bs in args.batch_grid:
        bs_records[bs] = [one(f"bs{bs}", variants[0], s, batch_size_hours=bs) for s in args.seeds]

    # ------------------------------------------------------------------ epochs (optional)
    ep_records: Dict[int, List[Dict]] = {}
    if args.epoch_grid:
        print("\n[4/4] epoch-budget sweep", flush=True)
        for ep in args.epoch_grid:
            ep_records[ep] = [one(f"ep{ep}", variants[0], s, epochs=ep) for s in args.seeds]
    else:
        print("\n[4/4] epoch-budget sweep skipped (pass --epoch-grid to enable)", flush=True)

    # ------------------------------------------------------------------ variant ranking
    variant_records: Dict[str, List[Dict]] = {}
    if len(variants) > 1:
        print("\n[extra] model-variant comparison (ranking stability)", flush=True)
        for v in variants:
            variant_records[v] = [one(f"variant_{v}", v, s) for s in args.seeds]

    # ====================================================================== analysis
    def stats(recs: Sequence[Dict], key: str) -> Dict[str, float]:
        vals = np.array([r[key] for r in recs if r.get(key) is not None], dtype=float)
        vals = vals[~np.isnan(vals)] if vals.size else vals
        if vals.size == 0:
            return {"mean": float("nan"), "std": float("nan"), "n": 0}
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n": int(vals.size),
        }

    seed_noise = stats(base, args.metric)["std"]
    print("\n" + "=" * 90)
    print(f"ANALYSIS  (metric = {args.metric})")
    print("=" * 90)
    print(f"  baseline across seeds : mean={_fmt(stats(base, args.metric)['mean'])}  "
          f"std={_fmt(seed_noise, 6)}  (n={stats(base, args.metric)['n']})")
    print()

    report: Dict[str, object] = {
        "city": city,
        "seeds": args.seeds,
        "metric": args.metric,
        "gnn_types": variants,
        "seed_noise_std": seed_noise,
        "records": records,
        "sweeps": {},
        "verdict": {},
    }

    def print_sweep(name: str, groups: Dict, key: str) -> None:
        print(f"  {name}:")
        means = []
        for g, recs in groups.items():
            st = stats(recs, args.metric)
            means.append(st["mean"])
            print(f"    {key}={str(g):<8} mean={_fmt(st['mean'])}  std={_fmt(st['std'], 6)}  n={st['n']}")
        spread = float(np.nanmax(means) - np.nanmin(means)) if means else float("nan")
        ratio = spread / seed_noise if seed_noise and seed_noise > 0 else float("inf")
        report["sweeps"][name] = {
            "groups": {str(g): stats(recs, args.metric) for g, recs in groups.items()},
            "spread_across_configs": spread,
            "ratio_to_seed_noise": ratio,
        }
        print(f"    spread across configs = {_fmt(spread)}  "
              f"({_fmt(ratio, 2)}x the cross-seed std)")
        print()

    print_sweep("learning_rate", lr_records, "lr")
    print_sweep("batch_size", bs_records, "bs")
    if ep_records:
        print_sweep("epochs", ep_records, "ep")
    if variant_records:
        print_sweep("gnn_type", variant_records, "gnn")

        # ------------------------------------------------------------------
        # Ranking stability.  This -- not the absolute spread -- is what decides
        # whether a *conclusion* survives a hyper-parameter change.  Two variants
        # are compared on BOTH r2 and mae, per seed.
        # ------------------------------------------------------------------
        print("  ranking stability (per seed):")
        names = list(variant_records.keys())
        pairs = []
        for other in names[1:]:
            r2_wins = 0
            mae_wins = 0
            n = 0
            for seed in args.seeds:
                a = next((r for r in variant_records[names[0]] if r["seed"] == seed), None)
                b = next((r for r in variant_records[other] if r["seed"] == seed), None)
                if not a or not b or None in (a["r2_all"], b["r2_all"], a["mae_all"], b["mae_all"]):
                    continue
                n += 1
                r2_good = a["r2_all"] > b["r2_all"]
                mae_good = a["mae_all"] < b["mae_all"]
                r2_wins += int(r2_good)
                mae_wins += int(mae_good)
                flag = "agree" if r2_good == mae_good else "R2/MAE DISAGREE"
                print(f"    seed {seed}: {names[0]}(R2 {a['r2_all']:.4f}, MAE {a['mae_all']:.2f}) vs "
                      f"{other}(R2 {b['r2_all']:.4f}, MAE {b['mae_all']:.2f}) -> {flag}")
            pairs.append({
                "a": names[0], "b": other, "n_seeds": n,
                "r2_wins_a": r2_wins, "mae_wins_a": mae_wins,
                "r2_all_seeds": r2_wins == n, "mae_all_seeds": mae_wins == n,
                "ranking_stable": (r2_wins in (0, n)) and (mae_wins in (0, n)),
            })
            consistency = (
                f"R2: {r2_wins}/{n} for {names[0]}, MAE: {mae_wins}/{n}"
            )
            verdict = "STABLE RANKING" if (r2_wins in (0, n) and mae_wins in (0, n)) else "RANKING FLIPS"
            print(f"    => {names[0]} vs {other}: {consistency} -> {verdict}")
            if r2_wins == 0 and mae_wins == 0:
                # not a stability defect: report it as the finding it is
                print(f"    NOTE: {other} wins on BOTH metrics in ALL {n} seeds. "
                      f"This is a finding, not noise -- the graph propagation is not "
                      f"helping at this data scale.")
        report["verdict"]["ranking_pairs"] = pairs

    # ------------------------------------------------------------------ verdict
    def ratio_for(name: str) -> float:
        sw = report["sweeps"].get(name)
        if not sw:
            return float("nan")
        return sw["ratio_to_seed_noise"]

    def verdict_for(name: str) -> str:
        r = ratio_for(name)
        if not np.isfinite(r):
            return "n/a"
        if r <= 3:
            return "low sensitivity"
        if r <= 10:
            return "moderate sensitivity"
        return "HIGH sensitivity (absolute numbers move)"

    print("=" * 90)
    print("VERDICT")
    print()
    print("  (a) 逐字节精度 precision -- 同配置同 seed 能否复现：见 check_reproducibility")
    print("  (b) 超参敏感性 sensitivity -- 换超参，绝对指标移动多少：")
    for name in ("learning_rate", "batch_size", "epochs", "gnn_type"):
        if name in report["sweeps"]:
            r = ratio_for(name)
            v = verdict_for(name)
            report["verdict"][name] = v
            print(f"        {name:15s} spread = {r:6.2f}x cross-seed std   -> {v}")
    print()
    print("  (c) 结论稳健性 ranking -- 换超参，结论会不会翻转：")
    if report["verdict"].get("ranking_pairs"):
        for pr in report["verdict"]["ranking_pairs"]:
            print(f"        {pr['a']} vs {pr['b']}: "
                  f"{'STABLE (same winner in every seed)' if pr['ranking_stable'] else 'FLIPS between seeds'}")
        report["verdict"]["ranking_conclusion"] = (
            "stable" if all(p["ranking_stable"] for p in report["verdict"]["ranking_pairs"]) else "unstable"
        )
    else:
        print("        (no multi-variant comparison requested; pass --gnn-types a,b)")
    print()
    print("  (c) 才是判断'结论能不能复现'的依据；(b) 大不等于 (c) 不稳。")
    print("=" * 90)

    report["seconds"] = time.time() - t0
    report_path = args.report or (out_root / "stability_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nreport -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
