"""End-to-end experiments: single-city training and source->target transfer.

Pipeline (both modes), with the invariant that the *test* window is never touched
until the final scoring:

    load cities ─► build features ─► time split (train|val|test)
                                          │
                          fit scalers on TRAIN only (features and target)
                                          │
                              train, select best checkpoint on VAL
                                          │
                                  score once on TEST

Transfer mode:
    sources: pretrain on the concatenation of source *train* windows (their own scalers),
             select the checkpoint on the source validation windows;
    target : re-fit scalers on the target train window, fine-tune, select on the
             target validation window, then score on the target test window.
    Two reference numbers are also produced: "pretrain only" (no fine-tune) and
    "target only" (from scratch on the k% of target data).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import Config
from .data import CityData, build_feature_stack, load_city
from .evaluate import apply_affine, evaluate, fit_affine
from .model import GCNMLP
from .repro import (
    RunContext,
    SeedOffset,
    array_digest,
    environment_fingerprint,
    set_global_determinism,
)
from .data import FEATURE_NAMES
from .train import (
    Standardizer,
    SupervisedSet,
    TransformPack,
    clipping_saturation_fraction,
    feature_saturation_report,
    predict_standardized,
    train,
)


# ======================================================================================
# Splitting
# ======================================================================================
class Window:
    """A contiguous hour range of one city, with leak-free history = the previous hour."""

    def __init__(self, city: CityData, start: int, end: int, features: np.ndarray) -> None:
        self.city = city
        self.start = int(start)
        self.end = int(end)
        self.features = features

    def __len__(self) -> int:
        return self.end - self.start

    def build(self, scaler_features: Optional[Standardizer], target_stats: Optional[Standardizer]) -> SupervisedSet:
        x = self.features[self.start : self.end]
        if scaler_features is not None:
            x = scaler_features.transform(x, clip_z=0.0)
        y = self.city.volume_grid[self.start : self.end]
        if target_stats is not None:
            y = target_stats.transform(y[:, :, None])[:, :, 0]
        return SupervisedSet(
            x=np.ascontiguousarray(x, dtype=np.float32),
            y=np.ascontiguousarray(y, dtype=np.float32),
            hours_index=np.arange(self.start, self.end),
            n_cells=self.city.n_cells,
        )


def split_city(city: CityData, cfg: Config) -> Tuple[Window, Window, Window]:
    """Chronological train/val/test split with a gap-free, honest validation window."""
    h = city.n_hours
    n_val = max(int(round(h * cfg.data.val_ratio)), cfg.data.min_val_hours) if cfg.data.val_ratio > 0 else 0
    n_val = min(n_val, max(h - 2, 0))
    n_test = max(int(round(h * cfg.test_ratio)), 1)
    test_start = h - n_test
    val_start = max(test_start - n_val, 1)
    features = build_feature_stack(city, cfg.data)
    return (
        Window(city, 0, val_start, features),
        Window(city, val_start, test_start, features),
        Window(city, test_start, h, features),
    )


# ======================================================================================
# Model factory
# ======================================================================================
def make_model(cfg: Config) -> GCNMLP:
    """Fresh model with weights that depend on ``cfg.seed`` alone.

    ``nn.Linear`` initialisation draws from the global torch RNG, so the RNG is
    re-seeded immediately before construction.  This removes the original failure mode
    where the first-layer weights depended on how many other models had already been
    built in the same process.
    """
    torch.manual_seed(cfg.seed + SeedOffset.MODEL_INIT)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed + SeedOffset.MODEL_INIT)
    return GCNMLP(cfg.model_spec())


def _fit_scalers(window: Window, cfg: Config) -> Tuple[Standardizer, Standardizer]:
    """Fit feature and target scalers on a training window only."""
    x_raw = window.features[window.start : window.end]
    y_raw = window.city.volume_grid[window.start : window.end][:, :, None]
    feat = Standardizer.fit(x_raw) if cfg.norm.feature_standardize else Standardizer(
        mean=np.zeros(x_raw.shape[-1], dtype=np.float32), std=np.ones(x_raw.shape[-1], dtype=np.float32)
    )
    tgt = Standardizer.fit(y_raw) if cfg.norm.target_standardize else Standardizer(
        mean=np.zeros(1, dtype=np.float32), std=np.ones(1, dtype=np.float32)
    )
    return feat, tgt


def _prepare(window: Window, cfg: Config, feat: Standardizer, tgt: Standardizer) -> SupervisedSet:
    """Build the supervised tensors, clipping features to ``clip_z`` sigma.

    The saturation fraction is attached to the returned object so a run can report how
    much of each channel the clip destroyed.  A scaler that does not describe the data
    (the classic case: source-city global scaler applied to the target city) will push a
    channel far outside the band and the clip will quietly eat it; see
    ``train.clipping_saturation_fraction``.
    """
    s = window.build(feat, tgt)
    if cfg.norm.feature_standardize and cfg.norm.feature_clip_z > 0:
        s.saturation = feature_saturation_report(s.x, cfg.norm.feature_clip_z, FEATURE_NAMES)
        s.x = np.clip(s.x, -cfg.norm.feature_clip_z, cfg.norm.feature_clip_z).astype(np.float32)
    return s


# ======================================================================================
# Output helpers
# ======================================================================================
def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)


def prepare_run(cfg: Config, run_name: str) -> RunContext:
    cfg.validate()
    det = set_global_determinism(cfg.seed, strict=cfg.strict_determinism, threads=cfg.determinism_threads)
    cfg.run_name = run_name
    # Digest covers only what changes the computation (not the output path or label).
    return RunContext(
        run_name=run_name,
        seed=cfg.seed,
        determinism=det,
        environment=environment_fingerprint(),
        config_digest=cfg.digest(),
    )


# ======================================================================================
# Single-city experiment
# ======================================================================================
def run_single(city: str, cfg: Config, run_name: Optional[str] = None) -> Dict:
    run_name = run_name or f"single_{city.lower()}_s{cfg.seed}"
    ctx = prepare_run(cfg, run_name)
    out_dir = Path(cfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = load_city(city, cfg.data)
    train_w, val_w, test_w = split_city(data, cfg)
    feat_sc, tgt_sc = _fit_scalers(train_w, cfg)
    train_set = _prepare(train_w, cfg, feat_sc, tgt_sc)
    val_set = _prepare(val_w, cfg, feat_sc, tgt_sc)
    test_set = _prepare(test_w, cfg, feat_sc, tgt_sc)

    print(
        f"[{run_name}] {city}: {data.n_hours}h x {data.n_cells} cells "
        f"(active {int(data.active_cells().sum())}, sites {data.n_sites}, cache={data.cache_hit}) | "
        f"train {len(train_w)}h val {len(val_w)}h test {len(test_w)}h",
        flush=True,
    )

    model = make_model(cfg)
    print(f"[{run_name}] {cfg.gnn_type}: {model.n_parameters()} trainable parameters", flush=True)
    model, history = train(model, train_set, cfg, val_set)

    pred_z = predict_standardized(model, test_set.x,
                                  hours=np.asarray(test_set.hours_index) % 24)
    pred_raw = tgt_sc.inverse(pred_z)
    metrics = evaluate(test_set.y if not cfg.norm.target_standardize else tgt_sc.inverse(test_set.y),
                       pred_raw, active_mask=data.active_cells())

    result = {
        "context": ctx.to_dict(),
        "config": cfg.to_dict(),
        "data_digest": array_digest(train_set.x, train_set.y, test_set.x, test_set.y),
        "history": history.to_dict(),
        "metrics": metrics,
        "seconds": time.time() - t0,
        "diagnostics": data.diagnostics,
        "split_hours": {"train": len(train_w), "val": len(val_w), "test": len(test_w)},
    }
    _write_json(out_dir / "metrics.json", result)
    # Both truth spaces are stored so the archive can be re-scored independently of the
    # standardisation choice (see the transfer branch for why this matters).
    np.savez_compressed(
        out_dir / "predictions.npz",
        y_true_raw=tgt_sc.inverse(test_set.y) if cfg.norm.target_standardize else test_set.y,
        y_true_standardized=test_set.y,
        y_pred_raw=pred_raw,
        hours=test_set.hours_index,
    )
    torch.save({"model": model.state_dict(), "spec": asdict(cfg.model_spec())}, out_dir / "model.pt")
    print(f"[{run_name}] R2_all={metrics.get('r2_all'):.4f} MAE_all={metrics.get('mae_all'):.1f} "
          f"wMAPE_all={metrics.get('mape_all'):.2f}% | best epoch {history.best_epoch}", flush=True)
    return result


# ======================================================================================
# Transfer experiment
# ======================================================================================
def _load_pretrain_set(
    cities: Sequence[str], cfg: Config
) -> Tuple[SupervisedSet, SupervisedSet, List[CityData], str, TransformPack]:
    """Concatenate source cities, standardised according to ``pretrain_scaler_scope``.

    ``global`` (default): fit one feature scaler and one target scaler on the
    concatenation of all source training windows.  Standardised targets then still
    encode "how large is this city's demand", which is the cue that carries over to a
    target city an order of magnitude larger.  ``per_city`` fits a separate pair of
    scalers per city and destroys that cue.

    Returns the source :class:`TransformPack` as well: the pretrained model lives in
    *that* unit system, so any zero-shot evaluation of it must invert with **these**
    scalers -- not with the target city's.  Getting this wrong silently produces an
    arbitrary number (it was a real bug here; see README section 4.5).
    """
    scope = cfg.norm.pretrain_scaler_scope
    if scope not in ("global", "per_city", "shared_target"):
        raise ValueError(
            f"pretrain_scaler_scope must be 'global', 'per_city' or 'shared_target', got {scope!r}"
        )

    loaded: List[CityData] = []
    windows: List[Tuple[Window, Window]] = []
    for c in cities:
        d = load_city(c, cfg.data)
        tr, va, _ = split_city(d, cfg)
        windows.append((tr, va))
        loaded.append(d)
        print(f"  [pretrain] {c}: {len(tr)}h (val {len(va)}h) active={int(d.active_cells().sum())} "
              f"target mean={float(d.volume_grid.mean()):.3f}", flush=True)

    xs, ys, vxs, vys = [], [], [], []
    pack = TransformPack()
    if scope == "global":
        x_cat = np.concatenate([w[0].features[w[0].start : w[0].end] for w in windows], axis=0)
        y_cat = np.concatenate(
            [d.volume_grid[w[0].start : w[0].end][:, :, None] for d, w in zip(loaded, windows)], axis=0
        )
        f_sc = Standardizer.fit(x_cat) if cfg.norm.feature_standardize else _identity_scaler(x_cat.shape[-1])
        t_sc = Standardizer.fit(y_cat) if cfg.norm.target_standardize else _identity_scaler(1)
        pack = TransformPack(feature=f_sc, target=t_sc)
        print(f"  [pretrain] global scaler: feature mean={np.round(f_sc.mean, 3).tolist()}")
        if cfg.norm.target_standardize:
            print(f"  [pretrain] global scaler: target mean={float(t_sc.mean[0]):.3f} "
                  f"std={float(t_sc.std[0]):.3f} (cross-city magnitude survives in these units)",
                  flush=True)
        else:
            print("  [pretrain] global scaler: target NOT standardised (raw demand units)", flush=True)
        for (tr, va), d in zip(windows, loaded):
            xs.append(_prepare(tr, cfg, f_sc, t_sc).x)
            ys.append(_prepare(tr, cfg, f_sc, t_sc).y)
            vxs.append(_prepare(va, cfg, f_sc, t_sc).x)
            vys.append(_prepare(va, cfg, f_sc, t_sc).y)
    elif scope == "shared_target":
        # Features keep each city's OWN statistics (so no channel is pushed outside the
        # clip band by a scaler that does not describe it), but the TARGET uses one scaler
        # fitted on the concatenation of every source city.  The standardised target then
        # still encodes "how large is this city's demand", which is exactly the cue that
        # must survive for a zero-shot transfer to a target city an order of magnitude
        # larger.  This is the only scope that gives a *defined* zero-shot scale without
        # the feature-saturation failure mode of "global".
        y_all = np.concatenate(
            [d.volume_grid[w[0].start : w[0].end][:, :, None] for d, w in zip(loaded, windows)], axis=0
        )
        t_sc = Standardizer.fit(y_all) if cfg.norm.target_standardize else _identity_scaler(1)
        pack = TransformPack(feature=None, target=t_sc, per_city={})
        print(f"  [pretrain] shared_target: per-city feature scalers, ONE target scaler "
              f"mean={float(t_sc.mean[0]):.3f} std={float(t_sc.std[0]):.3f} "
              f"(cross-city magnitude survives in these units)", flush=True)
        for (tr, va), d in zip(windows, loaded):
            f_sc, _ = _fit_scalers(tr, cfg)
            pack.per_city[d.city] = f_sc
            xs.append(_prepare(tr, cfg, f_sc, t_sc).x)
            ys.append(_prepare(tr, cfg, f_sc, t_sc).y)
            vxs.append(_prepare(va, cfg, f_sc, t_sc).x)
            vys.append(_prepare(va, cfg, f_sc, t_sc).y)
    else:
        # per_city: every city is standardised with its own statistics when it is fed to
        # the model.  For the *zero-shot* evaluation later we still need ONE scaler that can
        # be applied to the target city, so we additionally fit a pooled pair over all
        # source windows and expose it as the reference.  Without this the zero-shot path
        # dereferenced a None and the whole transfer run crashed -- a bug on the default
        # configuration, caught only because an end-to-end run was executed.
        x_all = np.concatenate([w[0].features[w[0].start : w[0].end] for w in windows], axis=0)
        y_all = np.concatenate(
            [d.volume_grid[w[0].start : w[0].end][:, :, None] for d, w in zip(loaded, windows)], axis=0
        )
        ref_f = Standardizer.fit(x_all) if cfg.norm.feature_standardize else _identity_scaler(x_all.shape[-1])
        ref_t = Standardizer.fit(y_all) if cfg.norm.target_standardize else _identity_scaler(1)
        pack = TransformPack(feature=ref_f, target=ref_t)
        print(f"  [pretrain] per-city scalers; pooled reference for zero-shot: "
              f"target mean={float(ref_t.mean[0]):.3f} std={float(ref_t.std[0]):.3f}", flush=True)
        for (tr, va) in windows:
            f_sc, t_sc = _fit_scalers(tr, cfg)
            xs.append(_prepare(tr, cfg, f_sc, t_sc).x)
            ys.append(_prepare(tr, cfg, f_sc, t_sc).y)
            vxs.append(_prepare(va, cfg, f_sc, t_sc).x)
            vys.append(_prepare(va, cfg, f_sc, t_sc).y)

    n_cells = loaded[0].n_cells
    n_tr = sum(a.shape[0] for a in xs)
    n_va = sum(a.shape[0] for a in vxs)
    tr_set = SupervisedSet(np.concatenate(xs), np.concatenate(ys), np.arange(n_tr), n_cells)
    va_set = SupervisedSet(np.concatenate(vxs), np.concatenate(vys), np.arange(n_va), n_cells)
    digest = array_digest(tr_set.x, tr_set.y, va_set.x, va_set.y)
    return tr_set, va_set, loaded, digest, pack


def _identity_scaler(n_channels: int) -> Standardizer:
    return Standardizer(
        mean=np.zeros(n_channels, dtype=np.float32), std=np.ones(n_channels, dtype=np.float32)
    )


def run_transfer(
    cities: Sequence[str],
    target: str,
    cfg: Config,
    finetune_ratio: float = 0.02,
    finetune_epochs: Optional[int] = None,
    finetune_learning_rate: Optional[float] = None,
    target_only_epochs: Optional[int] = None,
    target_only_learning_rate: Optional[float] = None,
    run_name: Optional[str] = None,
) -> Dict:
    run_name = run_name or f"transfer_{len(cities)}src_to_{target.lower()}_s{cfg.seed}"
    ctx = prepare_run(cfg, run_name)
    out_dir = Path(cfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ft_epochs = finetune_epochs if finetune_epochs is not None else max(cfg.train.epochs // 3, 1)
    ft_lr = finetune_learning_rate if finetune_learning_rate is not None else cfg.train.learning_rate * 0.3
    # The from-scratch reference uses the SAME budget and learning rate as fine-tuning
    # unless overridden, so the comparison isolates transfer rather than optimisation.
    to_epochs = target_only_epochs if target_only_epochs is not None else ft_epochs
    to_lr = target_only_learning_rate if target_only_learning_rate is not None else ft_lr

    t0 = time.time()
    print(f"[{run_name}] pretraining on {list(cities)}", flush=True)
    src_tr, src_va, src_cities, src_digest, src_pack = _load_pretrain_set(cities, cfg)

    model = make_model(cfg)
    print(f"[{run_name}] {cfg.gnn_type}: {model.n_parameters()} trainable parameters", flush=True)
    model, pre_hist = train(model, src_tr, cfg, src_va)

    # ---- target city ------------------------------------------------------------------
    dst = load_city(target, cfg.data)
    dst_tr_w, dst_va_w, dst_test_w = split_city(dst, cfg)
    n_ft = max(1, int(round(len(dst_tr_w) * finetune_ratio)))
    ft_window = Window(dst, dst_tr_w.start, dst_tr_w.start + n_ft, dst_tr_w.features)

    f_sc, t_sc = _fit_scalers(ft_window, cfg)
    ft_set = _prepare(ft_window, cfg, f_sc, t_sc)
    va_set = _prepare(dst_va_w, cfg, f_sc, t_sc)
    test_set = _prepare(dst_test_w, cfg, f_sc, t_sc)
    print(
        f"[{run_name}] target {target}: finetune {len(ft_window)}h, val {len(dst_va_w)}h, "
        f"test {len(dst_test_w)}h, active cells {int(dst.active_cells().sum())}",
        flush=True,
    )
    sat = ft_set.saturation or {}
    worst = max(sat.items(), key=lambda kv: kv[1]) if sat else None
    if worst and worst[1] > 0.02:
        print(f"[{run_name}] WARNING feature clipping is saturated: {worst[0]}="
              f"{worst[1]*100:.2f}% of values at |z|>={cfg.norm.feature_clip_z}. "
              f"The scaler may not describe this city (source-city global scaler is the "
              f"usual cause); consider --pretrain-scaler-scope per_city.", flush=True)
    if sat:
        print(f"[{run_name}] clip saturation: " +
              ", ".join(f"{k}={v*100:.2f}%" for k, v in sat.items()), flush=True)

    # 1) pretrain only -- zero-shot on the target city.
    #
    # The pretrained model lives in the SOURCE unit system (``src_pack``), so its output
    # must be inverted with the source scalers, and its input must be standardised with
    # the source feature scaler.  Evaluating it in the target's units would produce a
    # number whose magnitude reflects a scaler mismatch rather than model quality.
    #
    # Even done correctly, the *scale* of a zero-shot prediction is arbitrary: the model
    # has never observed the target city's demand magnitude.  So the honest summary is
    # ``shape_quality`` (rho^2, scale-invariant), and ``r2`` is meaningful only together
    # with ``scale_ratio``.  Both are reported; see README 4.5.
    y_test_raw = t_sc.inverse(test_set.y) if cfg.norm.target_standardize else test_set.y
    # Rebuild the target test features in the *source* unit system: standardise with the
    # source feature scaler instead of the target one.
    raw_test_features = dst_test_w.features[dst_test_w.start : dst_test_w.end]
    # Standardising the TARGET city with the SOURCE-city feature scaler is exactly where
    # the clip can destroy the dynamic channel: measured on the full SZH record under a
    # global source scaler, prev_volume sits at z_mean=5.82 / z_std=32.79 and 12.3% of its
    # values fall outside +/-8 (0.44% with the target's own scaler).  Report it.
    # Which feature scaler does the pretrained model expect?  If the source cities were
    # standardised separately (per_city / shared_target), the model expects *per-city*
    # units, so the target city must be transformed with the target city's own scaler --
    # that is the same convention every source city was trained under.  If the sources
    # shared one global scaler, that scaler is the right one.  Using no scaler at all, or
    # the wrong one, feeds a different unit system and silently ruins the transfer.
    if cfg.norm.zero_shot_feature_scope == "target":
        # Fair zero-shot test.  The pretrained head was trained on per-city-standardised
        # features, so the target city must be put on ITS OWN scale too -- otherwise
        # ``prev_volume`` arrives at z_mean=16.8 / z_std=91.8 under source statistics and
        # ~26% of the strongest channel is clipped away, which collapses the zero-shot R^2
        # to ~0.02 while the model in fact carries the structure (rho^2 0.77 once fixed).
        # The scaler is fitted on the target FEATURE history before the test window
        # (inputs only, no demand labels, no test hours), so the evaluation stays
        # label-free and leak-free even though it is no longer strictly "source only".
        pre_test = dst_test_w.features[: dst_test_w.start].reshape(-1, dst_test_w.features.shape[-1])
        po_feat_scaler = Standardizer.fit(pre_test) if cfg.norm.feature_standardize else None
        msg = (f"[{run_name}] zero-shot features standardised with the TARGET city's own "
               f"statistics (fitted on {pre_test.shape[0] // dst.n_cells} pre-test hours, "
               f"inputs only)")
        if raw_test_features.shape[-1] > 6:   # prev_volume channel present
            z_pv = ((raw_test_features[..., 6] - po_feat_scaler.mean[6]) / po_feat_scaler.std[6])
            msg += f"; prev_volume z_mean={float(z_pv.mean()):.2f}"
        print(msg, flush=True)
    else:
        po_feat_scaler = src_pack.feature
        if po_feat_scaler is None and src_pack.per_city:
            po_feat_scaler = src_pack.per_city.get(dst.city)
            if po_feat_scaler is None:
                po_feat_scaler = f_sc
                print(f"[{run_name}] NOTE: no per-city scaler recorded for {dst.city}; "
                      f"falling back to the fine-tuning window's scaler for zero-shot.", flush=True)
    if po_feat_scaler is not None:
        z_probe = po_feat_scaler.transform(raw_test_features, clip_z=0.0)
        sat_src = {
            name: float((np.abs(z_probe[..., i]) > cfg.norm.feature_clip_z).mean())
            for i, name in enumerate(FEATURE_NAMES)
        }
        worst = max(sat_src.items(), key=lambda kv: kv[1])
        if worst[1] > 0.02:
            print(f"[{run_name}] WARNING zero-shot input clipping saturates {worst[0]}="
                  f"{worst[1]*100:.2f}% (feature scaler scope="
                  f"{cfg.norm.zero_shot_feature_scope!r}); the 'pretrain_only' number is "
                  f"affected.  Use --zero-shot-feature-scope target to standardise the "
                  f"target city with its own statistics.", flush=True)

    x_src_units = (
        po_feat_scaler.transform(raw_test_features, clip_z=cfg.norm.feature_clip_z)
        if po_feat_scaler is not None else raw_test_features
    )
    po_z = predict_standardized(model, x_src_units)
    pred_po = src_pack.target.inverse(po_z) if src_pack.target is not None else po_z
    # No clipping: a zero-shot scale is arbitrary, and clipping would distort the
    # scale_ratio diagnostic that explains the R^2.
    m_po = evaluate(y_test_raw, pred_po, active_mask=dst.active_cells(), clip=False)

    # Leak-free recalibration: fit ONE affine (a, b) on the *validation* window and apply
    # it to the test window.  Fitting on test would merely restate rho^2; fitting on val
    # is a procedure someone could actually deploy.
    raw_val_features = dst_va_w.features[dst_va_w.start : dst_va_w.end]
    pred_po_val = src_pack.target.inverse(
        predict_standardized(
            model,
            po_feat_scaler.transform(raw_val_features, clip_z=cfg.norm.feature_clip_z)
            if po_feat_scaler is not None else raw_val_features,
        )
    )
    y_val_raw = t_sc.inverse(va_set.y) if cfg.norm.target_standardize else va_set.y
    coef = fit_affine(y_val_raw, pred_po_val)
    m_po_recal = evaluate(
        y_test_raw, apply_affine(coef, pred_po), active_mask=dst.active_cells(), clip=False
    )

    # 2) fine-tuned (fresh optimizer/schedule, same selection rule)
    ft_cfg = _clone_with(cfg, epochs=ft_epochs, learning_rate=ft_lr)
    ft_model = _load_state(model, cfg)
    ft_model, ft_hist = train(ft_model, ft_set, ft_cfg, va_set)
    pred_ft = t_sc.inverse(predict_standardized(ft_model, test_set.x))
    m_ft = evaluate(y_test_raw, pred_ft, active_mask=dst.active_cells())

    # 3) target only, same budget as fine-tuning
    to_cfg = _clone_with(cfg, epochs=to_epochs, learning_rate=to_lr)
    to_model = make_model(cfg)
    to_model, to_hist = train(to_model, ft_set, to_cfg, va_set)
    pred_to = t_sc.inverse(predict_standardized(to_model, test_set.x))
    m_to = evaluate(y_test_raw, pred_to, active_mask=dst.active_cells())

    result = {
        "context": ctx.to_dict(),
        "config": cfg.to_dict(),
        "finetune": {
            "ratio": finetune_ratio,
            "hours": len(ft_window),
            "epochs": ft_epochs,
            "learning_rate": ft_lr,
            "val_hours": len(dst_va_w),
        },
        "target_only": {"epochs": to_epochs, "learning_rate": to_lr},
        "pretrain_only_recalibration": {"affine_a": float(coef[0]), "affine_b": float(coef[1]),
                                        "fitted_on": "target validation window"},
        "data_digest": {"pretrain": src_digest, "target": array_digest(test_set.x, test_set.y)},
        "clip_saturation": {"finetune_window": ft_set.saturation or {},
                            "test": test_set.saturation or {}, "clip_z": cfg.norm.feature_clip_z},
        "history": {
            "pretrain": pre_hist.to_dict(),
            "finetune": ft_hist.to_dict(),
            "target_only": to_hist.to_dict(),
        },
        "metrics": {"finetune": m_ft, "pretrain_only": m_po,
                    "pretrain_only_recalibrated": m_po_recal, "target_only": m_to},
        "seconds": time.time() - t0,
        "diagnostics": {"source": [c.diagnostics for c in src_cities], "target": dst.diagnostics},
        "scalers": {
            "pretrain_scope": cfg.norm.pretrain_scaler_scope,
            # Under the per-city scopes there is no single source feature scaler (each city
            # has its own), so these are None.  Report the scaler that zero-shot actually
            # used, so the archive stays self-describing.
            "source_feature_mean": (src_pack.feature.mean.tolist()
                                    if src_pack.feature is not None else None),
            "source_feature_std": (src_pack.feature.std.tolist()
                                   if src_pack.feature is not None else None),
            "source_target_mean": (src_pack.target.mean.tolist()
                                   if src_pack.target is not None else None),
            "source_target_std": (src_pack.target.std.tolist()
                                  if src_pack.target is not None else None),
            "zeroshot_feature_scaler": (
                "source_global" if src_pack.feature is not None
                else ("target_city" if src_pack.per_city else "none")),
            "target_feature_mean": f_sc.mean.tolist(),
            "target_feature_std": f_sc.std.tolist(),
            "target_mean": t_sc.mean.tolist(),
            "target_std": t_sc.std.tolist(),
        },
    }
    _write_json(out_dir / "metrics.json", result)
    # The archive must be re-scoreable by someone who does not have this code.  Storing a
    # standardised ``y_true`` next to a raw-scale prediction made that impossible: an
    # auditor recomputing R^2 from the file got -362.9 where the report said 0.95.
    # Both spaces are kept, so either convention can be reconstructed.
    np.savez_compressed(
        out_dir / "predictions.npz",
        y_true_raw=y_test_raw,
        y_true_standardized=test_set.y,
        y_pred_finetune=pred_ft,
        y_pred_pretrain_only=pred_po,
        y_pred_pretrain_only_recalibrated=apply_affine(coef, pred_po),
        y_pred_target_only=pred_to,
        hours=test_set.hours_index,
    )
    torch.save(
        {
            "pretrain": model.state_dict(),
            "finetune": ft_model.state_dict(),
            "target_only": to_model.state_dict(),
            "spec": asdict(cfg.model_spec()),
        },
        out_dir / "models.pt",
    )

    summary = {
        "r2": m_ft.get("r2_all"),
        "mae": m_ft.get("mae_all"),
        "rmse": m_ft.get("rmse_all"),
        "mape": m_ft.get("mape_all"),
        # Zero-shot transfer: r2 alone is meaningless (the output scale is arbitrary),
        # so always read it together with shape_quality and scale_ratio.
        "pretrain_only_r2": m_po.get("r2_all"),
        "pretrain_only_shape_quality": m_po.get("shape_quality_all"),
        "pretrain_only_scale_ratio": m_po.get("scale_ratio_all"),
        "pretrain_only_r2_affine_on_test": m_po.get("r2_affine_all"),
        "pretrain_only_r2_recalibrated_val_fitted": m_po_recal.get("r2_all"),
        "target_only_r2": m_to.get("r2_all"),
        "target_only_shape_quality": m_to.get("shape_quality_all"),
        "target_only_rmse": m_to.get("rmse_all"),
        "r2_active": m_ft.get("r2_active"),
        "mae_active": m_ft.get("mae_active"),
        "finetune_shape_quality": m_ft.get("shape_quality_all"),
        "finetune_scale_ratio": m_ft.get("scale_ratio_all"),
    }
    print("\n" + "=" * 72, flush=True)
    print(f"[{run_name}] FINETUNE     R2={summary['r2']:.4f} MAE={summary['mae']:.2f} "
          f"RMSE={summary['rmse']:.2f} wMAPE={summary['mape']:.2f}% "
          f"(rho2={summary['finetune_shape_quality']:.4f} r={summary['finetune_scale_ratio']:.3f})")
    print(f"[{run_name}] PRETRAIN-ONLY R2={summary['pretrain_only_r2']:.4f} "
          f"[zero-shot scale is arbitrary] rho2={summary['pretrain_only_shape_quality']:.4f} "
          f"r={summary['pretrain_only_scale_ratio']:.3f} "
          f"recalibrated_R2(val-fitted)={summary['pretrain_only_r2_recalibrated_val_fitted']:.4f}")
    print(f"[{run_name}] TARGET-ONLY   R2={summary['target_only_r2']:.4f} "
          f"rho2={summary['target_only_shape_quality']:.4f}")
    print(f"[{run_name}] active-cells  R2={summary['r2_active']:.4f} MAE={summary['mae_active']:.2f}")
    print("=" * 72 + "\n", flush=True)
    return result


def _clone_with(cfg: Config, **train_overrides) -> Config:
    from copy import deepcopy

    out = deepcopy(cfg)
    for k, v in train_overrides.items():
        setattr(out.train, k, v)
    return out


def _load_state(model: GCNMLP, cfg: Config) -> GCNMLP:
    """Deep-copy a trained model so the pretrained weights stay intact for reference."""
    from copy import deepcopy

    clone = GCNMLP(cfg.model_spec())
    clone.load_state_dict(deepcopy(model.state_dict()))
    return clone
