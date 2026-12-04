"""Shared command-line plumbing for the experiment scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

from .config import (
    DEFAULT_FINETUNE_CITY,
    DEFAULT_PRETRAIN_CITIES,
    PROJECT_DIR,
    Config,
    DataConfig,
    NormalizationConfig,
    TrainConfig,
)
from .model import GNN_TYPES


def add_common_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("run")
    g.add_argument("--seed", type=int, default=42, help="master seed; drives every RNG stream")
    g.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs")
    g.add_argument("--run-name", type=str, default=None)
    g.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    g.add_argument(
        "--threads", type=int, default=1,
        help="torch/OMP thread count. Must stay fixed for bit-identical reruns (default 1).",
    )
    g.add_argument("--no-strict-determinism", action="store_true",
                   help="do not force deterministic kernels (faster, NOT bit-reproducible)")

    g = p.add_argument_group("data")
    g.add_argument("--data-root", type=Path, default=DataConfig().data_root)
    g.add_argument("--cache-dir", type=Path, default=DataConfig().cache_dir)
    g.add_argument("--grid-size", type=int, default=15)
    g.add_argument("--raw", dest="use_remove_zero", action="store_false", default=True,
                   help="use <CITY> instead of <CITY>_remove_zero")
    g.add_argument("--no-static-cache", dest="use_static_cache", action="store_false", default=True)
    g.add_argument("--delta-channel", dest="include_delta_channel", action="store_true", default=False,
                   help="append the demand-change channel (needed by "
                        "--gnn-type sp_lightgcn_temporal; changes the input to 8 channels)")
    g.add_argument("--duplicate-channel", dest="include_duplicate_channel", action="store_true",
                   default=False,
                   help="control for --delta-channel: append a COPY of prev_volume. Same input "
                        "width, zero new information -- separates 'extra slot' from 'extra signal'")
    g.add_argument("--skip-road-density", action="store_true", default=False)
    g.add_argument("--skip-pop-density", action="store_true", default=False)
    g.add_argument("--max-hours", type=int, default=400, help="cap hours used per city (0 = all)")
    g.add_argument("--drop-prev-volume", action="store_true", default=False,
                   help="drop the dynamic prev_volume channel. It is the only time-varying "
                        "input and the strongest predictor; removing it is what makes a "
                        "spatial operator potentially useful")
    g.add_argument("--calendar-features", action="store_true", default=False,
                   help="append hour_of_day/24 as a channel. Pair with --drop-prev-volume "
                        "so the task stays learnable: demand(cell, hour) = f(static, hour)")
    g.add_argument("--road-path", type=Path, default=None)
    g.add_argument("--poi-path", type=Path, default=None)
    g.add_argument("--population-path", type=Path, default=None)
    g.add_argument("--val-ratio", type=float, default=0.1,
                   help="fraction of each city's hours used for validation (chronological, before test)")
    g.add_argument("--min-val-hours", type=int, default=24)
    g.add_argument("--test-ratio", type=float, default=0.2,
                   help="fraction of the *end* of each record held out as the test window")

    g = p.add_argument_group("model")
    g.add_argument("--gnn-type", type=str, default="lightgcn", choices=list(GNN_TYPES))
    g.add_argument("--gcn-hidden-dim", type=int, default=32)
    g.add_argument("--mlp-hidden-dims", type=int, nargs="+", default=[128, 64])
    g.add_argument("--lightgcn-layers", type=int, default=3)
    g.add_argument("--learn-layer-weights", action="store_true", default=False,
                   help="make the LightGCN per-layer mixing weights trainable (softmax, "
                        "initialised at uniform 1/K so it can reproduce the fixed recipe)")
    g.add_argument("--n-static-channels", type=int, default=6,
                   help="how many leading channels go through the graph; the rest bypass it. "
                        "6 keeps prev_volume (the only dynamic channel) direct, which the "
                        "8-seed ablation showed is what makes propagation help instead of hurt")
    g.add_argument("--adjacency-bank-npz", type=str, default="",
                   help="path to a (T,N,N) adjacency bank (.npz, key 'adj'); the neighbour "
                        "mean then uses the matrix indexed by each sample's hour of day")
    g.add_argument("--adjacency-npz", type=str, default="",
                   help="path to an (N,N) weighted adjacency (.npz, key 'adj'). "
                        "Empty = default uniform 4-neighbour grid")
    g.add_argument("--phys-t", type=float, default=0.1,
                   help="phys_lightgcn: t = w1/(w1+w2), controls the radial decay shape. "
                        "Uniform 1/3 mixing is t=0.5; the 1/d best fit is ~0.1")
    g.add_argument("--phys-keep", type=float, default=1.0 / 3.0,
                   help="phys_lightgcn: w0 share for the smoothed channels (raw term)")
    g.add_argument("--cnn-channels", type=int, default=8,
                   help="channel width of the learnable conv stack (--gnn-type cnn). "
                        "8 keeps the total parameter count within ~15%% of the graph models")

    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=150)
    g.add_argument("--batch-size", type=int, default=16, help="number of hours per optimisation step")
    g.add_argument("--learning-rate", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--dropout", type=float, default=0.2)
    g.add_argument("--grad-clip-norm", type=float, default=1.0)
    g.add_argument("--lr-schedule", type=str, default="cosine", choices=["constant", "cosine", "step"])
    g.add_argument("--warmup-epochs", type=int, default=0)
    g.add_argument("--min-lr-factor", type=float, default=0.01)
    g.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam"],
                   help="adamw (default) or adam (the original script used adam)")
    g.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"])
    g.add_argument("--huber-delta", type=float, default=1.0)
    g.add_argument("--early-stop-patience", type=int, default=0,
                   help="0 disables; otherwise stop after N epochs without val improvement")
    g.add_argument("--eval-every", type=int, default=1,
                   help="evaluate validation loss every N epochs; <=0 evaluates only at the end")
    g.add_argument("--log-every", type=int, default=10,
                   help="print train/val loss every N epochs; <=0 disables")
    g.add_argument("--no-feature-standardize", dest="feature_standardize", action="store_false", default=True)
    g.add_argument("--no-target-standardize", dest="target_standardize", action="store_false", default=True)
    g.add_argument("--feature-clip-z", type=float, default=8.0)
    g.add_argument("--zero-shot-feature-scope", type=str, default="source",
                   choices=["source", "target"],
                   help="feature statistics available to the pretrain-only (zero-shot) "
                        "evaluation. 'source' (legacy) uses the pretrained model's own scaler "
                        "and saturates the target city's prev_volume channel (~26%% clipped); "
                        "'target' standardises target features with the target city's own "
                        "statistics (inputs only) and is the fair test of transfer")
    g.add_argument("--pretrain-scaler-scope", type=str, default="per_city",
                   choices=["global", "per_city", "shared_target"],
                   help="how source cities are scaled before concatenation in transfer mode. "
                        "'per_city' (default, safe): each source city uses its own statistics. "
                        "'global': one scaler for all sources -- keeps cross-city magnitude but "
                        "measurably saturates the target city's clipped channels (up to 12-100 "
                        "percent) and lets one large source city dominate; not recommended")


def config_from_args(args: argparse.Namespace) -> Config:
    max_hours = None if not args.max_hours or args.max_hours <= 0 else int(args.max_hours)
    cfg = Config(
        data=DataConfig(
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            grid_size=args.grid_size,
            use_remove_zero=args.use_remove_zero,
            use_static_cache=args.use_static_cache,
            skip_road_density=args.skip_road_density,
            skip_pop_density=args.skip_pop_density,
            max_hours=max_hours,
        drop_prev_volume=args.drop_prev_volume,
        calendar_features=args.calendar_features,
            include_delta_channel=args.include_delta_channel,
            include_duplicate_channel=args.include_duplicate_channel,
            poi_path=args.poi_path,
            road_path=args.road_path,
            population_path=args.population_path,
            val_ratio=args.val_ratio,
            min_val_hours=args.min_val_hours,
        ),
        norm=NormalizationConfig(
            feature_standardize=args.feature_standardize,
            feature_clip_z=args.feature_clip_z,
            target_standardize=args.target_standardize,
            pretrain_scaler_scope=args.pretrain_scaler_scope,
            zero_shot_feature_scope=args.zero_shot_feature_scope,
        ),
        train=TrainConfig(
            epochs=args.epochs,
            batch_size_hours=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            grad_clip_norm=args.grad_clip_norm,
            lr_schedule=args.lr_schedule,
            warmup_epochs=args.warmup_epochs,
            min_lr_factor=args.min_lr_factor,
            early_stop_patience=args.early_stop_patience,
            eval_every=args.eval_every,
            log_every=args.log_every,
            device=args.device,
            optimizer=args.optimizer,
            loss=args.loss,
            huber_delta=args.huber_delta,
        ),
        gnn_type=args.gnn_type,
        gcn_hidden_dim=args.gcn_hidden_dim,
        mlp_hidden_dims=tuple(args.mlp_hidden_dims),
        lightgcn_layers=args.lightgcn_layers,
        n_static_channels=args.n_static_channels,
            learn_layer_weights=args.learn_layer_weights,
        cnn_channels=args.cnn_channels,
        phys_t=args.phys_t,
        phys_keep=args.phys_keep,
        adj_npz=args.adjacency_npz,
        adj_bank_npz=args.adjacency_bank_npz,
        seed=args.seed,
        determinism_threads=args.threads,
        strict_determinism=not args.no_strict_determinism,
        test_ratio=args.test_ratio,
        output_dir=args.output_dir,
    )
    cfg.validate()
    return cfg


def parse_cities(value: str) -> List[str]:
    return [c.strip().upper() for c in str(value).split(",") if c.strip()]
