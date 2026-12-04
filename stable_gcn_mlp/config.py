"""Configuration objects.

Every knob that can change a number is declared here, so a run is fully described by
its config.  The config is hashed and stored next to the results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .model import GNN_TYPES, ModelSpec

# Repository root = two levels above this file (stable_gcn_mlp/stable_gcn_mlp/config.py)
PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent
REPO_ROOT = PROJECT_DIR.parent

DEFAULT_PRETRAIN_CITIES: Tuple[str, ...] = ("LOA", "AMS", "JHB", "MEL", "SPO")
DEFAULT_FINETUNE_CITY = "SZH"


@dataclass
class DataConfig:
    data_root: Path = REPO_ROOT / "用户模型神经网络"
    cache_dir: Path = PROJECT_DIR / "cache"
    grid_size: int = 15
    use_remove_zero: bool = True
    use_static_cache: bool = True
    skip_road_density: bool = False
    skip_pop_density: bool = False
    # ``None`` = use the full record.  This default matters: it used to be 400, so any
    # programmatic ``DataConfig()`` would silently train on a truncated record while the
    # CLI (which maps "no flag" to None) used everything -- two different datasets under
    # one name.  Callers now opt in explicitly.
    max_hours: Optional[int] = None
    # append the demand-change channel; required by --gnn-type sp_lightgcn_temporal
    include_delta_channel: bool = False
    # control: append a duplicate of prev_volume (same width, no new information)
    include_duplicate_channel: bool = False
    # drop the dynamic channel (prev_volume).  It is the only time-varying input and the
    # strongest predictor, so keeping it makes the task persistence-dominated and leaves
    # nothing for a spatial operator to do.  Dropping it alone makes the model output a
    # per-cell constant, hence the calendar flag below.
    drop_prev_volume: bool = False
    # append hour_of_day/24 as a channel.  Records are contiguous hourly and index 0 is
    # 00:00, so ``h % 24`` is the hour of day.  Turns the task into
    # demand(cell, hour) = f(static(cell), hour) -- learnable AND genuinely spatial.
    calendar_features: bool = False
    # per-city path overrides (None -> resolve from data_root / city dir)
    poi_path: Optional[Path] = None
    road_path: Optional[Path] = None
    population_path: Optional[Path] = None
    # the population raster lives once at the data root
    default_population_raster: Optional[Path] = None
    drive_speed_kmh: float = 30.0
    waiting_time_mode: str = "chargers"  # chargers | none
    waiting_time_const: float = 5.0
    waiting_time_eps: float = 0.1
    # fraction of hours at the end of each city used for validation (0 = no val)
    val_ratio: float = 0.1
    min_val_hours: int = 24

    def resolved_population(self) -> Optional[Path]:
        if self.population_path is not None:
            return Path(self.population_path)
        if self.default_population_raster is not None:
            return Path(self.default_population_raster)
        return Path(self.data_root) / "landscan-global-2023-assets" / "landscan-global-2023.tif"

    def road_for(self, city: str) -> Optional[Path]:
        if self.road_path is not None and Path(self.road_path).exists():
            return Path(self.road_path)
        city = city.upper()
        candidates = [
            Path(self.data_root) / "获取路网数据" / "路网数据" / f"{city}_Roads.geojson",
            # target-city fallback used by the original scripts for Shenzhen
            Path(self.data_root) / "data" / "road_sz.geojson" if city == "SZH" else None,
        ]
        for cand in candidates:
            if cand is not None and cand.exists():
                return cand
        return None

    def poi_for(self, city: str) -> Optional[Path]:
        if self.poi_path is not None and Path(self.poi_path).exists():
            return Path(self.poi_path)
        suffix = "_remove_zero" if self.use_remove_zero else ""
        cand = Path(self.data_root) / "CHARGED-main" / "data" / f"{city.upper()}{suffix}" / "poi.csv"
        return cand if cand.exists() else None


@dataclass
class NormalizationConfig:
    """How features and targets are put on a common scale.

    This is the single most important stability lever: raw ``charger_num`` and
    ``poi_density`` differ by orders of magnitude between cities, and the target
    differs by ~100x between LOA and SZH.  Sending those raw values into a network
    makes the loss surface depend on the city mix and on the exact batch draw.

    ``pretrain_scaler_scope`` decides how the *source* cities of a transfer run are
    scaled before being concatenated:

    ``"per_city"`` (default -- the safe choice)
        Each source city is standardised with its own statistics.  Every city looks like
        mean 0 / std 1, which means magnitude cues do not transfer; but it also means no
        city is scaled by statistics that do not describe it.
    ``"global"``
        One ``Standardizer`` fitted on the concatenation of every source city's training
        window.  Cross-city magnitude then survives in standardised units, which sounds
        attractive -- but it is measurably unsafe in two ways, both verified:
        (a) the source global *feature* scaler does not describe the target city, so the
            +/-``feature_clip_z`` band saturates its most informative channel:
            ``prev_volume`` reached z_mean=5.82 / z_std=32.79 with **12.3%** of values
            clipped (0.44% with the target's own scaler), and with a 2-city source
            ``waiting_time`` saturated **100%**;
        (b) the global *target* scaler makes small source cities nearly constant
            (JHB/SPO z_std 0.03/0.02) while one large city dominates (AMS z_std 2.02),
            so the pretrained head is driven by a single city and its quality drifts with
            the seed.
        Kept for analysis, not recommended as a default.
    """

    feature_standardize: bool = True
    feature_clip_z: float = 8.0
    target_standardize: bool = True
    target_stats_scope: str = "train"
    pretrain_scaler_scope: str = "per_city"  # per_city (default, safe) | shared_target | global
    # Which feature statistics the *zero-shot* (pretrain-only) evaluation may use.
    #
    # ``source`` -- the pretrained model's own feature scaler.  This is the literal
    #     "no target information" reading, but it is measurably harmful: the target city's
    #     ``prev_volume`` reaches z_mean=16.8 / z_std=91.8 under source statistics, so ~26%
    #     of the strongest channel is destroyed by the +/-8 sigma clip and the zero-shot
    #     R^2 collapses to ~0.02 (shape quality rho^2 ~0.08).  The model is being fed
    #     out-of-distribution inputs, not proving that pretraining carries no information.
    # ``target`` -- standardise the target city's features with its OWN statistics, fitted
    #     on the target feature history (inputs only, no demand labels, no test look-ahead
    #     beyond the same split the fine-tuned protocol uses).  This keeps each channel
    #     in the band the network was trained on, and is the fair test of whether the
    #     pretrained weights carry transferable structure.
    zero_shot_feature_scope: str = "source"  # source (legacy) | target


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size_hours: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    grad_clip_norm: float = 1.0
    # deterministic, documented schedule (no adaptive/stateful surprises)
    lr_schedule: str = "cosine"  # constant | cosine | step
    warmup_epochs: int = 0
    min_lr_factor: float = 0.01
    # model selection
    select_by: str = "val_loss"  # val_loss | train_loss
    early_stop_patience: int = 0  # 0 = disabled
    eval_every: int = 1
    device: str = "cpu"
    log_every: int = 10
    optimizer: str = "adamw"  # adamw | adam  (original code used adam)
    loss: str = "mse"  # mse | huber
    huber_delta: float = 1.0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    norm: NormalizationConfig = field(default_factory=NormalizationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # model
    gnn_type: str = "lightgcn"
    gcn_hidden_dim: int = 32
    mlp_hidden_dims: Sequence[int] = (128, 64)
    lightgcn_layers: int = 3
    # channels [0, n_static_channels) are propagated; the rest bypass the graph.
    # 6 = propagate the six static channels and keep prev_volume direct (recommended).
    n_static_channels: int = 6
    # make the LightGCN per-layer mixing trainable (softmax, init at uniform 1/K)
    learn_layer_weights: bool = False
    # channel width of the learnable 3x3 conv stack (used by gnn_type == "cnn")
    cnn_channels: int = 8
    # phys_lightgcn: radial decay shape (t = w1/(w1+w2)) and raw-term share
    phys_t: float = 0.1
    phys_keep: float = 1.0 / 3.0
    # external weighted adjacency (.npz with key 'adj'); empty = uniform 4-neighbour
    adj_npz: str = ""
    # time-varying adjacency bank (.npz key 'adj', shape (T,N,N)); empty = fixed graph
    adj_bank_npz: str = ""
    # run
    seed: int = 42
    determinism_threads: int = 1
    strict_determinism: bool = True
    test_ratio: float = 0.2
    output_dir: Path = PROJECT_DIR / "outputs"
    run_name: str = "run"

    def model_spec(self) -> ModelSpec:
        return ModelSpec(
            grid_size=self.data.grid_size,
            in_features=(6 if self.data.drop_prev_volume else 7)
            + (1 if self.data.include_delta_channel else 0)
            + (1 if self.data.include_duplicate_channel else 0)
            + (1 if self.data.calendar_features else 0),
            gnn_type=self.gnn_type,
            gcn_hidden_dim=self.gcn_hidden_dim,
            mlp_hidden_dims=tuple(self.mlp_hidden_dims),
            dropout=self.train.dropout,
            lightgcn_layers=self.lightgcn_layers,
            n_static_channels=self.n_static_channels,
            learn_layer_weights=self.learn_layer_weights,
            cnn_channels=self.cnn_channels,
            phys_t=self.phys_t,
            phys_keep=self.phys_keep,
            adj_npz=self.adj_npz,
            adj_bank_npz=self.adj_bank_npz,
        )

    # Fields that only decide *where/under what label* a run is stored, not what it
    # computes.  Excluded from the digest so that two identical runs with different
    # labels still hash identically (which is the whole point of the digest).
    NON_SEMANTIC_FIELDS = ("output_dir", "run_name")

    def semantic_dict(self) -> Dict[str, Any]:
        payload = self.to_dict()
        for key in self.NON_SEMANTIC_FIELDS:
            payload.pop(key, None)
        return payload

    def digest(self) -> str:
        from .repro import config_hash

        return config_hash(self.semantic_dict())

    def validate(self) -> None:
        if self.gnn_type not in GNN_TYPES:
            raise ValueError(f"--gnn-type must be one of {GNN_TYPES}, got {self.gnn_type!r}")
        if self.train.batch_size_hours < 1:
            raise ValueError("batch_size_hours must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        def conv(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, (list, tuple)):
                return [conv(o) for o in obj]
            if isinstance(obj, dict):
                return {k: conv(v) for k, v in obj.items()}
            if hasattr(obj, "__dataclass_fields__"):
                return {f.name: conv(getattr(obj, f.name)) for f in fields(obj)}
            return obj

        return {f.name: conv(getattr(self, f.name)) for f in fields(self)}
