"""Reproducibility utilities: deterministic seeding, RNG streams, environment fingerprints.

Design rule of this package
---------------------------
Every source of randomness is driven by an *explicit* ``numpy``/``torch``
generator created from a documented seed offset, never by the process-global
RNG.  That way the order in which components are constructed, the number of
workers, or a stray library call cannot silently change the numbers.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

try:  # torch is a hard dependency of the package, but keep import robust for tooling
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


# --------------------------------------------------------------------------------------
# Documented seed offsets.  Keeping them in one place makes "which RNG feeds what"
# auditable, and guarantees that changing one stream never perturbs another.
# --------------------------------------------------------------------------------------
class SeedOffset:
    MODEL_INIT = 0
    TRAIN_ORDER = 1_000
    EVAL_ORDER = 2_000
    DATA_SPLIT = 3_000
    BOOTSTRAP = 4_000


def make_generator(seed: int, offset: int = 0) -> "torch.Generator":
    """CPU generator; seeded so that a given (seed, offset) always replays identically."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + int(offset))
    return gen


def make_numpy_rng(seed: int, offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(offset)]))


def set_global_determinism(seed: int, *, strict: bool = True, threads: int = 1) -> Dict[str, Any]:
    """Pin every global knob that can perturb arithmetic or sampling.

    Returns a dict describing what was pinned, so it can be written next to results.

    ``strict=True`` additionally asks cuBLAS / cuDNN for deterministic kernels.  On
    CPU-only machines this is a no-op but harmless.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Thread count changes floating-point reduction order => changes results.
    # The repository's results were produced on CPU, so we pin to 1 thread by default.
    info: Dict[str, Any] = {"seed": seed, "strict": strict}
    if threads and threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))
        if torch is not None:
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(threads)
            except RuntimeError:
                # Already initialised (e.g. by a previous run in the same process).
                pass
        info["torch_num_threads"] = threads

    if torch is not None:
        torch.use_deterministic_algorithms(bool(strict), warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = bool(strict)
            torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
            except Exception:
                pass

    info["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
    info["mkl_num_threads"] = os.environ.get("MKL_NUM_THREADS")
    return info


def _git_rev(cwd: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_fingerprint(cwd: Optional[Path] = None) -> Dict[str, Any]:
    """Everything a reviewer needs to know whether two runs are comparable."""
    fp: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "pid": os.getpid(),
        "git_rev": _git_rev(cwd),
    }
    if torch is not None:
        fp["torch"] = torch.__version__
        fp["cuda_available"] = bool(torch.cuda.is_available())
        fp["cuda_version"] = torch.version.cuda
        fp["torch_num_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            fp["gpu"] = torch.cuda.get_device_name(0)
    for mod in ("pandas", "geopandas", "sklearn", "rasterio"):
        try:
            m = __import__(mod)
            fp[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            fp[mod] = None
    return fp


def config_hash(payload: Any) -> str:
    """Stable short hash of a JSON-serialisable config (dict order independent)."""
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def array_digest(*arrays: np.ndarray) -> str:
    """Fingerprint of the actual numeric content of the inputs.

    Used to prove that two runs saw *identical* data, so that a metric difference
    can only come from the model side and vice versa.
    """
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(np.asarray(a))
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class RunContext:
    """Metadata attached to every produced artifact."""

    run_name: str
    seed: int
    determinism: Dict[str, Any] = field(default_factory=dict)
    environment: Dict[str, Any] = field(default_factory=dict)
    config_digest: Optional[str] = None
    data_digest: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "seed": self.seed,
            "determinism": self.determinism,
            "environment": self.environment,
            "config_digest": self.config_digest,
            "data_digest": self.data_digest,
        }
