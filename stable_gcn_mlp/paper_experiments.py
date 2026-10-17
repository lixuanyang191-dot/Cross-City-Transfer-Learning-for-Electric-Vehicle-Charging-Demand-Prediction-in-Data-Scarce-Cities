"""The paper's remaining experiments, on the same pipeline and the same splits.

Three capabilities the earlier modules did not have:

* ``run_formula``     -- the traditional formula-based baseline (eq. 8-9 of the paper).
* ``sweep_finetune``  -- the fine-tuning-proportion curve (one run per proportion).
* ``run_ablation``    -- leave-one-source-city-out, plus the pooled ``baseline``.

They deliberately share :func:`experiment.split_city` and :func:`experiment._fit_scalers`
with the neural runs, so every method in a table is scored on an *identical* test window
with an identical inverse transform.  That is what made the original tables impossible to
reconcile: the formula baseline was produced on a different split from the model results.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .data import FEATURE_NAMES, CityData, load_city
from .evaluate import evaluate
from .experiment import (
    Window,
    _fit_scalers,
    _load_pretrain_set,
    _load_state,
    _prepare,
    _clone_with,
    make_model,
    prepare_run,
    split_city,
)
from .repro import array_digest
from .train import predict_standardized, train

# Column positions inside ``CityData.static_features``: [poi, road, pop, charger].
_STATIC_POI, _STATIC_ROAD, _STATIC_CHARGER = 0, 1, 3


def validation_window(city: CityData, cfg: Config, val_hours: Optional[int] = None) -> Window:
    """Hold-out window placed immediately BEFORE the test window.

    Why this exists: the default ``split_city`` validation block sits right after the
    fine-tuning window, i.e. far from the temporally-distant test period.  With a tiny
    fine-tuning set the model then overfits the fine-tuning hours while the validation
    loss keeps falling (measured: ratio=0.002 gave rho2=0.14, scale=3.67, R2=-12.8 on
    test -- a reproducible collapse across three seeds).  Model selection needs a
    validation block that looks like the test block, so it is anchored to the test
    boundary.  No test data is used: the block lies strictly before ``test_start``.
    """
    _, val_w, test_w = split_city(city, cfg)
    n = int(val_hours) if val_hours else len(val_w)
    n = max(1, min(n, test_w.start - 1))
    features = val_w.features
    return Window(city, test_w.start - n, test_w.start, features)


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


# ======================================================================================
# 1) Traditional formula-based baseline (the paper's eq. 8-9)
# ======================================================================================
def formula_prediction(city: CityData, w_poi: float = 1.0, w_road: float = 50.0) -> np.ndarray:
    """Attractiveness / Huff-style competition formula, per hour, on the grid.

    Reconstructed faithfully from the original script:

        attract   = w_poi * poi_density + w_road * road_density
        service   = charger_num
        Utility   = ((service * attract)[:, None]) / (distance + eps)
        request   = 1
        market_ij = Utility_ij / (sum_k Utility_jk + 1)
        demand_j  = sum_i market_ij

    Two details of the original are preserved because they matter:

    * the weight dictionary was zipped against feature indices ``[0,1,2,3,4,5,7]``, which
      pairs the second weight with index 1 (road density).  Since ``prev_volume`` is the
      *last* channel and dynamic, the original ``attract`` summed only the *static*
      channels, i.e. ``poi + 50 * road``.  Only those two get non-zero weight.
    * ``request = 1`` -- in the original, ``df[1]*10 + df[2]/5`` evaluated the *static*
      road/pop columns (constants in time), not demand, so dividing by it would have
      produced a constant scaling.  It is set to 1 here and this is stated explicitly.

    The output is therefore **constant over hours**: this baseline predicts a climatology.
    """
    static = city.static_features
    n = city.n_cells
    attract = w_poi * static[:, _STATIC_POI] + w_road * static[:, _STATIC_ROAD]
    service = static[:, _STATIC_CHARGER]
    utility = (service * attract)[:, None] / (city.distance_km + 1e-3)   # (N_i, N_j)
    market = utility / (utility.sum(axis=1, keepdims=True) + 1.0)
    demand = market.sum(axis=0)                                          # (N_j,)
    return np.broadcast_to(demand.astype(np.float64), (city.n_hours, n)).copy()


def run_formula(target: str, cfg: Config, run_name: Optional[str] = None) -> Dict:
    """Score the formula baseline on exactly the split the neural models use."""
    run_name = run_name or f"formula_{target.lower()}"
    ctx = prepare_run(cfg, run_name)
    out_dir = Path(cfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    city = load_city(target, cfg.data)
    _, _, test_w = split_city(city, cfg)
    pred_all = formula_prediction(city)
    y = city.volume_grid[test_w.start : test_w.end]
    p = pred_all[test_w.start : test_w.end]
    metrics = evaluate(y, p, active_mask=city.active_cells())

    result = {
        "context": ctx.to_dict(),
        "config": cfg.to_dict(),
        "method": "formula",
        "test_hours": [int(test_w.start), int(test_w.end)],
        "data_digest": array_digest(y, p),
        "metrics": metrics,
        "note": "formula predictions are constant over hours (climatology); "
                "request term set to 1 (see formula_prediction docstring)",
    }
    _write_json(out_dir / "metrics.json", result)
    np.savez_compressed(out_dir / "predictions.npz", y_true_raw=y, y_pred_raw=p,
                        hours=np.arange(test_w.start, test_w.end))
    print(f"[{run_name}] FORMULA R2_all={metrics.get('r2_all'):.4f} "
          f"MAE_all={metrics.get('mae_all'):.2f}", flush=True)
    return result


# ======================================================================================
# 2) Fine-tuning proportion sweep + 3) leave-one-source-out ablation
# ======================================================================================
def _score(model, tgt_sc, test_set, y_test_raw, active) -> Dict:
    pred = tgt_sc.inverse(predict_standardized(model, test_set.x))
    return evaluate(y_test_raw, pred, active_mask=active)


def run_ablation(
    cities: Sequence[str],
    target: str,
    cfg: Config,
    finetune_ratio: float = 0.02,
    finetune_epochs: Optional[int] = None,
    finetune_learning_rate: Optional[float] = None,
    val_hours: Optional[int] = None,
    run_name: str = "ablation",
) -> Dict:
    """Leave-one-source-city-out, with the pooled ``baseline`` as the reference.

    ``baseline`` uses all source cities; each ``leave_out_X`` drops one.  Every setting is
    evaluated on the identical target test window, so the deltas are comparable within the
    table.  (The published Table II mixed splits, which is why its numbers could not be
    reconciled with Table I.)
    """
    ctx = prepare_run(cfg, run_name)
    out_dir = Path(cfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_epochs = finetune_epochs if finetune_epochs is not None else max(cfg.train.epochs // 5, 1)
    ft_lr = finetune_learning_rate if finetune_learning_rate is not None else cfg.train.learning_rate * 0.3

    settings: List[Tuple[str, Sequence[str]]] = [("baseline", list(cities))]
    settings += [(f"leave_out_{c}", [x for x in cities if x != c]) for c in cities]

    dst = load_city(target, cfg.data)
    dst_tr_w, _, dst_test_w = split_city(dst, cfg)
    n_ft = max(1, int(round(len(dst_tr_w) * finetune_ratio)))
    ft_window = Window(dst, dst_tr_w.start, dst_tr_w.start + n_ft, dst_tr_w.features)
    val_w = validation_window(dst, cfg, val_hours)
    f_sc, t_sc = _fit_scalers(ft_window, cfg)
    ft_set = _prepare(ft_window, cfg, f_sc, t_sc)
    val_set = _prepare(val_w, cfg, f_sc, t_sc)
    test_set = _prepare(dst_test_w, cfg, f_sc, t_sc)
    y_test_raw = t_sc.inverse(test_set.y)
    active = dst.active_cells()

    results: Dict[str, Dict] = {}
    for tag, subset in settings:
        t0 = time.time()
        src_tr, src_va, _, digest, _ = _load_pretrain_set(subset, cfg)
        model = make_model(cfg)
        model, hist = train(model, src_tr, cfg, src_va)
        ft_model = _load_state(model, cfg)
        ft_cfg = _clone_with(cfg, epochs=ft_epochs, learning_rate=ft_lr)
        ft_model, ft_hist = train(ft_model, ft_set, ft_cfg, val_set)
        m_ft = _score(ft_model, t_sc, test_set, y_test_raw, active)

        setting_name = tag if tag == "baseline" else tag
        results[setting_name] = {
            "sources": list(subset),
            "finetuned": m_ft,
            "pretrain_epochs": cfg.train.epochs,
            "finetune_epochs": ft_epochs,
            "finetune_hours": n_ft,
            "val_hours": len(val_w),
            "best_epoch": ft_hist.best_epoch,
            "data_digest": digest,
            "seconds": time.time() - t0,
        }
        print(f"  [{run_name}] {setting_name:18s} R2={m_ft['r2_all']:.4f} "
              f"MAE={m_ft['mae_all']:.2f} RMSE={m_ft['rmse_all']:.2f}", flush=True)

    base = results["baseline"]["finetuned"]
    for tag, rec in results.items():
        if tag == "baseline":
            continue
        rec["relative_to_baseline"] = {
            k: float(rec["finetuned"][k] - base[k])
            for k in ("r2_all", "mae_all", "rmse_all")
        }
    payload = {
        "context": ctx.to_dict(),
        "config": cfg.to_dict(),
        "target": target,
        "finetune_ratio": finetune_ratio,
        "results": results,
    }
    _write_json(out_dir / "ablation_results.json", payload)
    print(f"[{run_name}] ablation done -> {out_dir/'ablation_results.json'}", flush=True)
    return payload


def sweep_finetune(
    cities: Sequence[str],
    target: str,
    cfg: Config,
    ratios: Sequence[float],
    finetune_epochs: Optional[int] = None,
    finetune_learning_rate: Optional[float] = None,
    val_hours: Optional[int] = None,
    run_name: str = "ratio_sweep",
) -> Dict:
    """One fine-tuned run per target-data proportion, on a shared pretrained model."""
    ctx = prepare_run(cfg, run_name)
    out_dir = Path(cfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_epochs = finetune_epochs if finetune_epochs is not None else max(cfg.train.epochs // 5, 1)
    ft_lr = finetune_learning_rate if finetune_learning_rate is not None else cfg.train.learning_rate * 0.3

    src_tr, src_va, _, src_digest, _ = _load_pretrain_set(cities, cfg)
    model = make_model(cfg)
    model, _ = train(model, src_tr, cfg, src_va)
    print(f"[{run_name}] pretrain done (digest {src_digest[:12]})", flush=True)

    dst = load_city(target, cfg.data)
    dst_tr_w, _, dst_test_w = split_city(dst, cfg)
    val_w = validation_window(dst, cfg, val_hours)
    active = dst.active_cells()
    rows: List[Dict] = []
    for r in ratios:
        n_ft = max(1, int(round(len(dst_tr_w) * r)))
        w = Window(dst, dst_tr_w.start, dst_tr_w.start + n_ft, dst_tr_w.features)
        f_sc, t_sc = _fit_scalers(w, cfg)
        ft_set = _prepare(w, cfg, f_sc, t_sc)
        val_set = _prepare(val_w, cfg, f_sc, t_sc)
        test_set = _prepare(dst_test_w, cfg, f_sc, t_sc)
        y_raw = t_sc.inverse(test_set.y)
        m = _load_state(model, cfg)
        m, hist = train(m, ft_set, _clone_with(cfg, epochs=ft_epochs, learning_rate=ft_lr), val_set)
        met = _score(m, t_sc, test_set, y_raw, active)
        rows.append({"ratio": float(r), "hours": n_ft, "val_hours": len(val_w),
                     "best_epoch": hist.best_epoch, **met})
        print(f"  [{run_name}] ratio={r:<6g} hours={n_ft:<4d} R2={met['r2_all']:.4f} "
              f"MAE={met['mae_all']:.2f}", flush=True)

    payload = {"context": ctx.to_dict(), "config": cfg.to_dict(), "target": target,
               "source_digest": src_digest, "rows": rows}
    _write_json(out_dir / "ratio_sweep.json", payload)
    print(f"[{run_name}] sweep done -> {out_dir/'ratio_sweep.json'}", flush=True)
    return payload
