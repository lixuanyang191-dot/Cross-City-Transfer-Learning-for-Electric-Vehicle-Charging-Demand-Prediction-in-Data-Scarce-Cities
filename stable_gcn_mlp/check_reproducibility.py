#!/usr/bin/env python3
"""Determinism checker.

Two questions, both answered with evidence rather than assertion:

1. **Bit-exact rerun** -- run the same configuration twice *in separate processes*
   and compare SHA-256 digests of the model parameters, the predictions and the data.
   If the architecture or the loader has a hidden RNG dependency, this fails.

2. **Cross-seed noise** -- run the same configuration with several seeds and report
   mean/std of every metric.  This is the *irreducible* variability; anything above it
   in the stability sweep is hyper-parameter sensitivity, not "randomness".

Usage
-----
    python -m stable_gcn_mlp.check_reproducibility --city LOA --epochs 3 --max-hours 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import PROJECT_DIR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _param_digest(model_path: Path) -> str:
    import torch

    blob = torch.load(model_path, map_location="cpu", weights_only=False)
    state = blob.get("model", blob)
    h = hashlib.sha256()
    for key in sorted(state.keys()):
        h.update(key.encode())
        val = state[key]
        h.update(np.ascontiguousarray(val.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# Fields that legitimately differ between two runs of the same computation, or that only
# describe *where* the run happened to be written.  Everything else must match bit-for-bit.
# ``output_dir``/``cache_dir``/``data_root`` belong here: without them the "metrics content"
# digest changes merely because two runs live in different directories, which made the
# published digest non-comparable across directories (an auditor caught this).
VOLATILE_KEYS = {
    "seconds",
    "pid",
    "run_name",
    "output_dir",
    "cache_dir",
    "data_root",
}


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def _report_metrics_differences(pa: Path, pb: Path) -> None:
    a = _strip_volatile(json.loads(pa.read_text(encoding="utf-8")))
    b = _strip_volatile(json.loads(pb.read_text(encoding="utf-8")))

    def walk(x, y, path=""):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                walk(x.get(key), y.get(key), f"{path}.{key}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        elif x != y:
            print(f"    DIFF {path}: {x!r} != {y!r}")

    print("    fields that differ (this is a reproducibility BUG if any appear):")
    walk(a, b)


def _metrics_digest(path: Path) -> str:
    payload = _strip_volatile(json.loads(path.read_text(encoding="utf-8")))
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _run_once(outdir: Path, argv: List[str], env_extra: Dict[str, str], run_name: str) -> Path:
    """Run one single-city job in its own process; returns the directory with the artifacts."""
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [
        sys.executable, "-m", "stable_gcn_mlp.run_single", *argv,
        "--run-name", run_name,
        "--output-dir", str(outdir),
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit(f"rerun failed with exit code {proc.returncode}")
    # run_single writes to <output-dir>/<run-name>/
    return outdir / run_name


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", type=str, default="LOA")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-hours", type=int, default=60)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "cache")
    p.add_argument("--work-dir", type=Path, default=None, help="scratch dir (default: tempdir)")
    p.add_argument("--keep", action="store_true", help="keep scratch outputs")
    p.add_argument("--gnn-type", type=str, default="lightgcn")
    args = p.parse_args(argv)

    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="repro_"))
    work.mkdir(parents=True, exist_ok=True)
    base = [
        "--city", args.city.upper(),
        "--epochs", str(args.epochs),
        "--max-hours", str(args.max_hours),
        "--cache-dir", str(args.cache_dir),
        "--gnn-type", args.gnn_type,
        "--log-every", "0",
    ]

    print("=" * 78)
    print("1) BIT-EXACT RERUN (two separate processes, same seed)")
    print("=" * 78)
    # Force a fixed thread count inside the child so the comparison is meaningful.
    child_env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    dirs = []
    for i in (1, 2):
        name = f"same_seed_{i}"
        d = _run_once(work, base + ["--seed", "42"], child_env, name)
        dirs.append(d)
        print(f"  run {i}: {d}")

    a, b = dirs
    report: Dict[str, object] = {"bit_exact": {}}
    for name, fa, fb in [
        ("model_parameters", a / "model.pt", b / "model.pt"),
        ("predictions_raw", a / "predictions.npz", b / "predictions.npz"),
    ]:
        ha, hb = _sha256(fa), _sha256(fb)
        same = ha == hb
        report["bit_exact"][name] = {"a": ha, "b": hb, "identical": same}
        print(f"  {name:24s} {'IDENTICAL' if same else 'DIFFERENT'}  {ha[:16]} {hb[:16]}")

    # Compare the JSON for *every* run, ignoring only fields that cannot be equal by
    # construction: wall-clock time, process id, and the run label / output path.
    ma, mb = _metrics_digest(a / "metrics.json"), _metrics_digest(b / "metrics.json")
    same = ma == mb
    report["bit_exact"]["metrics_content_excluding_wallclock"] = {"a": ma, "b": mb, "identical": same}
    print(f"  {'metrics (no wall-clock)':24s} {'IDENTICAL' if same else 'DIFFERENT'}  {ma[:16]} {mb[:16]}")
    if not same:
        _report_metrics_differences(a / "metrics.json", b / "metrics.json")

    # Compare parameter tensors numerically as a second, independent check.
    import torch

    sa = torch.load(a / "model.pt", map_location="cpu", weights_only=False)["model"]
    sb = torch.load(b / "model.pt", map_location="cpu", weights_only=False)["model"]
    max_diff = max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)
    report["max_parameter_difference"] = max_diff
    print(f"  max |Δparameter| = {max_diff:.3e}")

    print()
    print("=" * 78)
    print("2) CROSS-SEED NOISE (irreducible variability)")
    print("=" * 78)
    rows = []
    for seed in args.seeds:
        d = _run_once(work, base + ["--seed", str(seed)], child_env, f"seed_{seed}")
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        best = m["history"]["best_epoch"]
        row = {
            "seed": seed,
            "r2_all": m["metrics"]["r2_all"],
            "mae_all": m["metrics"]["mae_all"],
            "rmse_all": m["metrics"]["rmse_all"],
            "wmape_all": m["metrics"]["mape_all"],
            "r2_active": m["metrics"].get("r2_active"),
            "best_epoch": best,
            "data_digest": m["data_digest"],
        }
        rows.append(row)
        print(f"  seed {seed}: R2_all={row['r2_all']:.6f} MAE={row['mae_all']:.4f} best_epoch={best}")

    digests = {r["data_digest"] for r in rows}
    print(f"  data digest identical across seeds: {len(digests) == 1}")

    summary = {}
    for key in ("r2_all", "mae_all", "rmse_all", "wmape_all"):
        vals = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        summary[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "range": float(vals.max() - vals.min()),
        }
        print(f"  {key:10s} mean={summary[key]['mean']:.6f} std={summary[key]['std']:.6f} "
              f"range={summary[key]['range']:.6f}")
    report["cross_seed"] = {"rows": rows, "summary": summary}

    out = work / "reproducibility_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")

    ok = all(v["identical"] for v in report["bit_exact"].values()) and len(digests) == 1
    print("\nRESULT:", "DETERMINISTIC (bit-exact rerun verified)" if ok else "NOT DETERMINISTIC")
    if not args.keep and not args.work_dir:
        print(f"(scratch kept at {work}; pass --keep to silence this note)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
