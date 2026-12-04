"""Training: deterministic batches, fixed schedule, validation-checkpoint selection.

Why this file exists
--------------------
The original loop resampled, re-initialised and re-scheduled things in ways that made
"the number" depend on unrelated choices:

* ``ReduceLROnPlateau`` fired at *different epochs* for different seeds/data, so the
  final epoch was trained with an unpredictable learning rate;
* the reported model was the **last** epoch, not the best one, so any change that
  shifted the loss curve by one epoch changed the headline metric;
* dropout/sampling consumed the process-global RNG after other libraries had already
  advanced it.

Here: one explicit generator per epoch, a stateless LR schedule, and an explicit
"best checkpoint" selection.  Given the same seed and data, two runs produce
bit-identical weights.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import Config
from .model import GCNMLP
from .repro import SeedOffset, make_generator


# ======================================================================================
# Normalisation / data containers
# ======================================================================================
@dataclass
class Standardizer:
    """Mean/std computed on training data only, then frozen for eval and inference."""

    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def fit(x: np.ndarray) -> "Standardizer":
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        return Standardizer(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray, clip_z: float = 0.0) -> np.ndarray:
        out = (x.astype(np.float32) - self.mean) / self.std
        if clip_z and clip_z > 0:
            out = np.clip(out, -clip_z, clip_z)
        return out.astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean

    def to_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


@dataclass
class SupervisedSet:
    """Feature/target tensors ready for the network, plus the bookkeeping to un-scale."""

    x: np.ndarray  # (H, N, 7) float32
    y: np.ndarray  # (H, N) float32 (possibly standardised)
    hours_index: np.ndarray  # (H,) index of each row inside the original city record
    n_cells: int
    # per-channel fraction of values that hit the clip boundary (diagnostic, optional)
    saturation: Optional[Dict[str, float]] = None

    def __len__(self) -> int:
        return int(self.x.shape[0])


def clipping_saturation_fraction(z: np.ndarray, clip_z: float) -> float:
    """Fraction of standardised feature values sitting on the clip boundary.

    A large value means the scaler does not describe this data and ``clip_z`` is
    destroying information.  This happened for real: scaling SZH with a *source-city
    global* feature scaler put ``prev_volume`` at z_mean=5.82 / z_std=32.79 and saturated
    ~12% of that channel (0.44% with the target city's own scaler).  The single most
    informative dynamic channel was being clipped away, silently.
    """
    if not clip_z or clip_z <= 0:
        return 0.0
    flat = np.asarray(z).reshape(-1)
    if flat.size == 0:
        return 0.0
    return float(np.count_nonzero(np.abs(flat) >= clip_z) / flat.size)


def feature_saturation_report(
    x: np.ndarray, clip_z: float, names: Optional[Sequence[str]] = None
) -> Dict[str, float]:
    """Per-channel saturation fractions, for the run log and the metrics file."""
    if not clip_z or clip_z <= 0:
        return {}
    arr = np.asarray(x)
    n = int(arr.shape[-1])
    labels = list(names) if names else []
    if len(labels) < n:                      # e.g. an extra calendar channel
        labels = labels + [f"ch{i}" for i in range(len(labels), n)]
    labels = labels[:n]                      # e.g. prev_volume dropped
    return {labels[i]: clipping_saturation_fraction(arr[..., i], clip_z) for i in range(n)}


@dataclass
class TransformPack:
    """All the scalers used, kept together so evaluation can invert exactly.

    ``per_city`` maps a source city name to *that city's own* feature scaler.  It is
    populated when the pretrain scope scales each city separately (``per_city`` and
    ``shared_target``).  A zero-shot evaluation must transform the target city with the
    target city's own scaler in that case -- using no scaler at all, or the pooled one,
    feeds the network values from a different unit system and destroys the transfer.
    """

    feature: Optional[Standardizer] = None
    target: Optional[Standardizer] = None
    per_city: Optional[Dict[str, Standardizer]] = None


# ======================================================================================
# Schedules
# ======================================================================================
def lr_at(epoch: int, cfg: Config) -> float:
    """Stateless learning-rate schedule: identical for every seed and every dataset size."""
    t = cfg.train
    base = t.learning_rate
    if t.warmup_epochs > 0 and epoch < t.warmup_epochs:
        return base * float(epoch + 1) / float(t.warmup_epochs)
    if t.lr_schedule == "constant":
        return base
    progress = (epoch - t.warmup_epochs) / max(1, t.epochs - t.warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    if t.lr_schedule == "cosine":
        factor = t.min_lr_factor + (1.0 - t.min_lr_factor) * 0.5 * (1.0 + np.cos(np.pi * progress))
        return base * float(factor)
    if t.lr_schedule == "step":
        return base * (0.5 ** int(progress * 3))
    raise ValueError(f"unknown lr_schedule={t.lr_schedule!r}")


# ======================================================================================
# Training
# ======================================================================================
@dataclass
class TrainHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    stopped_early: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "lr": self.lr,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "stopped_early": self.stopped_early,
        }


def train(
    model: GCNMLP,
    train_set: SupervisedSet,
    cfg: Config,
    val_set: Optional[SupervisedSet] = None,
) -> Tuple[GCNMLP, TrainHistory]:
    """Deterministic training with best-checkpoint selection.

    The returned model is always the *selected* checkpoint (best validation loss, or
    best train loss when no validation set is given), never "whatever epoch we stopped at".
    """
    device = torch.device(cfg.train.device)
    model = model.to(device)
    model.train()

    n_hours = len(train_set)
    x_all = torch.from_numpy(np.ascontiguousarray(train_set.x)).to(device)
    y_all = torch.from_numpy(np.ascontiguousarray(train_set.y)).to(device)
    # Hour of day for each training sample; only consulted when the model carries an
    # adjacency bank, so this is inert for every other configuration.
    hours_all = torch.as_tensor(np.asarray(train_set.hours_index) % 24,
                                dtype=torch.long, device=device)
    if val_set is not None and len(val_set) > 0:
        x_val = torch.from_numpy(np.ascontiguousarray(val_set.x)).to(device)
        y_val = torch.from_numpy(np.ascontiguousarray(val_set.y)).to(device)
        hours_val = torch.as_tensor(np.asarray(val_set.hours_index) % 24,
                                    dtype=torch.long, device=device)
    else:
        x_val = y_val = None

    if cfg.train.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay
        )
    elif cfg.train.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay
        )
    else:
        raise ValueError(f"unknown optimizer={cfg.train.optimizer!r}; expected adam or adamw")
    criterion: nn.Module = (
        nn.MSELoss() if cfg.train.loss == "mse" else nn.HuberLoss(delta=cfg.train.huber_delta)
    )

    bs = min(cfg.train.batch_size_hours, n_hours)
    gen = make_generator(cfg.seed, SeedOffset.TRAIN_ORDER)
    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_score = float("inf")

    for epoch in range(cfg.train.epochs):
        lr = lr_at(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        history.lr.append(float(lr))

        # ---- one epoch, deterministic order -------------------------------------------
        perm = torch.randperm(n_hours, generator=gen).to(device)
        model.train()
        total = 0.0
        n_batches = 0
        for start in range(0, n_hours, bs):
            idx = perm[start : start + bs]
            xb = x_all[idx]
            yb = y_all[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, hours=hours_all[idx])
            loss = criterion(pred, yb)
            loss.backward()
            if cfg.train.grad_clip_norm and cfg.train.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            optimizer.step()
            total += float(loss.detach())
            n_batches += 1
        history.train_loss.append(total / max(n_batches, 1))

        # ---- evaluation + selection ---------------------------------------------------
        if (cfg.train.eval_every > 0 and (epoch + 1) % cfg.train.eval_every == 0) or epoch == cfg.train.epochs - 1:
            if x_val is not None:
                model.eval()
                with torch.no_grad():
                    val_loss = float(criterion(model(x_val, hours=hours_val), y_val))
                history.val_loss.append(val_loss)
                score = val_loss
            else:
                score = history.train_loss[-1]
            if score < best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                history.best_epoch = epoch
                history.best_val_loss = score
            if cfg.train.early_stop_patience > 0 and (epoch - history.best_epoch) >= cfg.train.early_stop_patience:
                history.stopped_early = True
                break
        if cfg.train.log_every > 0 and (epoch + 1) % cfg.train.log_every == 0:
            msg = f"  epoch {epoch + 1:4d}/{cfg.train.epochs} lr={lr:.2e} train={history.train_loss[-1]:.6f}"
            if history.val_loss:
                msg += f" val={history.val_loss[-1]:.6f}"
            print(msg, flush=True)

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_standardized(model: GCNMLP, x: np.ndarray, hours=None,
                         batch_hours: int = 64) -> np.ndarray:
    out = model.predict(x, hours=hours, batch_hours=batch_hours)
    return out.detach().cpu().numpy().astype(np.float32)
