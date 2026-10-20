"""Data pipeline: city -> grid tensors -> (H, N, 7) feature stack.

Channel contract (unchanged from the original design, order preserved):

    0 poi_density   | 1 road_density | 2 pop_density | 3 charger_num
    4 travel_time   | 5 waiting_time | 6 prev_volume

What is different from the original loader
-----------------------------------------
1. ``prev_volume`` never leaks across a *sequence boundary*.  When the hourly
   sequence is windowed or split, the first step's history is taken from the real
   previous hour of that city (or the city's own mean), not from another city and
   not from a zero placeholder that silently changes meaning between splits.
2. Static raster/vector features are cached with an input-content fingerprint, so a
   changed dataset cannot silently reuse a stale cache.
3. Every returned array is float32 and C-contiguous, computed by deterministic
   numpy code with no dependence on dict/set iteration order.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DataConfig

FEATURE_NAMES: Tuple[str, ...] = (
    "poi_density",
    "road_density",
    "pop_density",
    "charger_num",
    "travel_time",
    "waiting_time",
    "prev_volume",
)
# Optional extra dynamic channel (appended last, only when the model asks for it):
# the hour-to-hour change of demand.  ``prev_volume`` is the single strongest predictor
# and it is high-frequency; propagation averages it away, which accounted for 78% of the
# harm of the original 3-layer recipe.  Handing the head the change as well lets it read
# the local dynamics at full resolution instead of only through a smoothed neighbour mean.
DELTA_FEATURE_NAME = "prev_volume_delta"

# ``include_duplicate_channel`` is the *architectural control* for the delta channel: it
# appends one extra channel holding an exact copy of prev_volume.  That keeps the input
# width identical (so an 8-channel MLP is compared against an 8-channel MLP) while adding
# NO new information.  If the delta channel beats this control, the gain comes from the
# information content; if it merely ties, the gain was just the extra input slot.
DUPLICATE_FEATURE_NAME = "prev_volume_copy"
N_FEATURES = len(FEATURE_NAMES)


# ======================================================================================
# Grid geometry
# ======================================================================================
@dataclass
class GridSpec:
    """The exact lon/lat binning of a city grid (enough to reproduce the mapping)."""

    grid_size: int
    lon_edges: np.ndarray
    lat_edges: np.ndarray

    def cell_index(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        cols = np.clip(np.digitize(lon, self.lon_edges) - 1, 0, self.grid_size - 1)
        rows = np.clip(np.digitize(lat, self.lat_edges) - 1, 0, self.grid_size - 1)
        return rows * self.grid_size + cols

    def cell_polygons(self):
        from shapely.geometry import box

        polys = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                polys.append(
                    box(self.lon_edges[c], self.lat_edges[r], self.lon_edges[c + 1], self.lat_edges[r + 1])
                )
        return polys

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.grid_size).encode())
        h.update(np.asarray(self.lon_edges, dtype=np.float64).tobytes())
        h.update(np.asarray(self.lat_edges, dtype=np.float64).tobytes())
        return h.hexdigest()[:12]


def build_grid_spec(lon: np.ndarray, lat: np.ndarray, grid_size: int, margin_frac: float = 0.01) -> GridSpec:
    """Deterministic grid: min/max of site coordinates + 1% margin, linearly binned."""
    lon_min, lon_max = float(np.min(lon)), float(np.max(lon))
    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))
    lon_margin = max((lon_max - lon_min) * margin_frac, 1e-4)
    lat_margin = max((lat_max - lat_min) * margin_frac, 1e-4)
    return GridSpec(
        grid_size=grid_size,
        lon_edges=np.linspace(lon_min - lon_margin, lon_max + lon_margin, grid_size + 1),
        lat_edges=np.linspace(lat_min - lat_margin, lat_max + lat_margin, grid_size + 1),
    )


# ======================================================================================
# Static features
# ======================================================================================
def _poi_density(poi: pd.DataFrame, grid: GridSpec, grid_utm, area_km2: np.ndarray) -> np.ndarray:
    lon = pd.to_numeric(poi["longitude"], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(poi["latitude"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(lon) & np.isfinite(lat)
    counts = np.bincount(grid.cell_index(lon[ok], lat[ok]), minlength=grid.grid_size**2).astype(float)
    return counts / np.maximum(area_km2, 1e-9)


def _road_density(roads_path: Path, grid: GridSpec, grid_utm, area_km2: np.ndarray) -> np.ndarray:
    """Road length per km^2 per cell.

    Uses an STRtree over the *segments*, so each cell only intersects its own
    neighbourhood; this is the same quantity as the original clip-loop but pays the
    spatial-index cost once (and the result is cached anyway).
    """
    import geopandas as gpd

    roads = gpd.read_file(roads_path)
    roads = roads[roads.geometry.notna()].copy()
    if roads.empty:
        return np.zeros(grid.grid_size**2, dtype=float)
    utm_crs = roads.estimate_utm_crs()
    roads_utm = roads.to_crs(utm_crs)
    cells_utm = gpd.GeoSeries(grid.cell_polygons(), crs="EPSG:4326").to_crs(utm_crs)

    tree = roads_utm.geometry.values  # shapely array
    try:
        from shapely import STRtree  # shapely >= 2.0

        index = STRtree(tree)
        use_strtree = True
    except Exception:  # pragma: no cover - older shapely
        index = None
        use_strtree = False

    densities = np.zeros(grid.grid_size**2, dtype=float)
    for i, cell in enumerate(cells_utm):
        if use_strtree:
            hits = index.query(cell, predicate="intersects")
            candidates = tree[hits] if len(hits) else []
        else:  # pragma: no cover
            candidates = [g for g in tree if g.intersects(cell)]
        length_m = 0.0
        for seg in candidates:
            inter = seg.intersection(cell)
            if not inter.is_empty:
                length_m += inter.length
        densities[i] = (length_m / 1000.0) / max(area_km2[i], 1e-9)
    return densities


def _population_density(pop_path: Path, grid: GridSpec, area_km2: np.ndarray) -> np.ndarray:
    import rasterio
    from rasterio.windows import from_bounds

    out = np.zeros(grid.grid_size**2, dtype=float)
    with rasterio.open(pop_path) as src:
        for r in range(grid.grid_size):
            for c in range(grid.grid_size):
                lon0, lon1 = grid.lon_edges[c], grid.lon_edges[c + 1]
                lat0, lat1 = grid.lat_edges[r], grid.lat_edges[r + 1]
                window = from_bounds(lon0, lat0, lon1, lat1, src.transform)
                data = src.read(1, window=window, boundless=True, fill_value=0).astype(float)
                data[data < 0] = 0.0
                out[r * grid.grid_size + c] = float(data.sum())
    return out / np.maximum(area_km2, 1e-9)


def _distance_matrix_km(grid: GridSpec, grid_utm) -> np.ndarray:
    cent = grid_utm.geometry.centroid
    xy = np.column_stack([cent.x.to_numpy(dtype=float), cent.y.to_numpy(dtype=float)])
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((diff**2).sum(-1)) / 1000.0


# ======================================================================================
# City bundle
# ======================================================================================
@dataclass
class CityData:
    """Everything needed to build samples for one city, in reproducible array form."""

    city: str
    grid: GridSpec
    volume_grid: np.ndarray  # (H, N) float32, raw units
    static_features: np.ndarray  # (N, 4) float32: poi, road, pop, charger
    distance_km: np.ndarray  # (N, N) float32
    times: np.ndarray  # (H,) datetime64
    n_sites: int
    cache_hit: bool = False
    diagnostics: Dict[str, float] = field(default_factory=dict)

    @property
    def n_hours(self) -> int:
        return int(self.volume_grid.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.volume_grid.shape[1])

    def active_cells(self, min_total_volume: float = 0.0) -> np.ndarray:
        """Cells with any demand in the whole record (diagnostic / optional masking)."""
        totals = self.volume_grid.sum(axis=0)
        return totals > min_total_volume


# ======================================================================================
# Loading
# ======================================================================================
def normalize_site_table(sites: pd.DataFrame) -> pd.DataFrame:
    if "site_id" in sites.columns:
        out = sites.copy()
        out["site_id"] = pd.to_numeric(out["site_id"], errors="coerce").astype(int)
        return out
    if "site" in sites.columns:
        out = sites.copy()
        out["site_id"] = pd.to_numeric(out["site"], errors="coerce").astype(int)
        return out
    raise ValueError("sites.csv must contain 'site_id' or 'site'")


def load_hourly_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"empty hourly matrix: {path}")
    df = df.rename(columns={df.columns[0]: "time"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    cols: List[object] = ["time"]
    for col in df.columns[1:]:
        try:
            cols.append(int(col))
        except ValueError:
            cols.append(col)
    df.columns = cols
    return df


def _cache_dir(cfg: DataConfig) -> Path:
    root = Path(cfg.cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write the cache via a unique temp file + ``os.replace``.

    ``np.savez_compressed(path, ...)`` truncates the destination first, so two
    processes building the same cache concurrently -- or one process killed mid-write --
    can leave a corrupt ``.npz`` that every later run would happily load.  Write to a
    unique temp file and rename atomically instead.

    ``np.savez_compressed`` **appends ``.npz`` to any path that does not already end in
    it**; passing an open file handle bypasses that rule.  Without the handle, a temp name
    like ``foo.npz.<rand>.tmp.npz`` would silently be written to ``...tmp.npz.npz`` and the
    atomic rename would install an empty file -- a cache that is corrupt-but-present, i.e.
    worse than no cache.  ``tests/test_invariants.py`` guards this.
    """
    import os
    import tempfile

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:  # takes ownership of fd; closes it on exit
            np.savez_compressed(fh, **arrays)
        if tmp.stat().st_size == 0:
            raise IOError(f"refusing to install an empty cache file: {tmp}")
        os.replace(tmp, path)  # atomic on POSIX and Windows
    finally:
        if tmp.exists():
            tmp.unlink()


def load_city(city: str, cfg: DataConfig) -> CityData:
    """Load one city and build its grid tensors.

    ``use_remove_zero`` selects the ``<CITY>_remove_zero`` variant exactly as before.
    """
    import geopandas as gpd

    city = city.upper()
    suffix = "_remove_zero" if cfg.use_remove_zero else ""
    city_dir = Path(cfg.data_root) / "CHARGED-main" / "data" / f"{city}{suffix}"
    if not city_dir.exists():
        raise FileNotFoundError(f"missing city directory: {city_dir}")

    sites = normalize_site_table(pd.read_csv(city_dir / "sites.csv")).sort_values("site_id").reset_index(drop=True)
    volume_df = load_hourly_matrix(city_dir / "volume.csv")
    common = [sid for sid in sites["site_id"].tolist() if sid in volume_df.columns]
    if not common:
        raise ValueError(f"no overlapping site ids for {city}")
    sites = sites.set_index("site_id").loc[common].reset_index()
    volume_df = volume_df[["time"] + common]

    grid = build_grid_spec(
        sites["longitude"].to_numpy(dtype=float), sites["latitude"].to_numpy(dtype=float), cfg.grid_size
    )
    grid_gdf = gpd.GeoDataFrame(
        {"grid_id": np.arange(cfg.grid_size**2)}, geometry=grid.cell_polygons(), crs="EPSG:4326"
    )
    grid_utm = grid_gdf.to_crs(grid_gdf.estimate_utm_crs())
    area_km2 = grid_utm.geometry.area.to_numpy(dtype=float) / 1_000_000.0

    # ---- volume + chargers aggregated onto the grid -----------------------------------
    cell_idx = grid.cell_index(
        sites["longitude"].to_numpy(dtype=float), sites["latitude"].to_numpy(dtype=float)
    )
    volume_mat = volume_df[common].to_numpy(dtype=float)

    # ``max_hours`` truncates the record.  It used to be declared in DataConfig but never
    # read, so ``--max-hours 40`` silently trained on the full 4392h record -- a no-op
    # flag is exactly the kind of thing that makes two "different" experiments
    # impossible to tell apart, so it is now actually implemented and validated.
    if cfg.max_hours is not None:
        if cfg.max_hours < 2:
            raise ValueError(
                f"max_hours={cfg.max_hours} leaves too few hours to form a train/val/test "
                f"split (need >= 2, and realistically >= 10)"
            )
        if cfg.max_hours < len(volume_df):
            volume_df = volume_df.iloc[: cfg.max_hours].reset_index(drop=True)
            volume_mat = volume_mat[: cfg.max_hours]

    volume_grid = np.zeros((len(volume_df), cfg.grid_size**2), dtype=np.float64)
    np.add.at(volume_grid, (slice(None), cell_idx), volume_mat)
    charger = np.zeros(cfg.grid_size**2, dtype=float)
    np.add.at(charger, cell_idx, sites["charger_num"].to_numpy(dtype=float))

    # ---- static features (cached) -----------------------------------------------------
    poi_path = cfg.poi_for(city) or (city_dir / "poi.csv")
    road_path = cfg.road_for(city)
    pop_path = cfg.resolved_population()

    fingerprint = "|".join(
        [
            "v2",
            city,
            "rz" if cfg.use_remove_zero else "raw",
            str(cfg.grid_size),
            grid.digest(),
            f"poi={poi_path if poi_path and poi_path.exists() else 'none'}",
            f"road={road_path if road_path and road_path.exists() else 'none'}",
            f"pop={pop_path if pop_path and pop_path.exists() else 'none'}",
            f"skiproad={int(cfg.skip_road_density)}",
            f"skippop={int(cfg.skip_pop_density)}",
        ]
    )
    digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:12]
    cache_file = _cache_dir(cfg) / f"static_{city.lower()}_{digest}.npz"

    cache_hit = False
    if cfg.use_static_cache and cache_file.exists():
        cached = np.load(cache_file)
        poi_density = cached["poi_density"]
        road_density = cached["road_density"]
        pop_density = cached["pop_density"]
        distance_km = cached["distance_km"]
        cache_hit = True
    else:
        poi_density = (
            _poi_density(pd.read_csv(poi_path), grid, grid_utm, area_km2)
            if poi_path is not None and poi_path.exists()
            else np.zeros(cfg.grid_size**2, dtype=float)
        )
        if cfg.skip_road_density or road_path is None or not road_path.exists():
            road_density = np.zeros(cfg.grid_size**2, dtype=float)
        else:
            road_density = _road_density(road_path, grid, grid_utm, area_km2)
        if cfg.skip_pop_density or pop_path is None or not pop_path.exists():
            pop_density = np.zeros(cfg.grid_size**2, dtype=float)
        else:
            pop_density = _population_density(pop_path, grid, area_km2)
        distance_km = _distance_matrix_km(grid, grid_utm)
        if cfg.use_static_cache:
            _atomic_savez(cache_file, poi_density=poi_density, road_density=road_density,
                          pop_density=pop_density, distance_km=distance_km)

    static = np.column_stack([poi_density, road_density, pop_density, charger]).astype(np.float32)
    volume_grid = volume_grid.astype(np.float32)

    active = (volume_grid.sum(axis=0) > 0)
    diagnostics = {
        "n_sites": float(len(sites)),
        "n_cells": float(cfg.grid_size**2),
        "n_active_cells": float(active.sum()),
        "volume_mean": float(volume_grid.mean()),
        "volume_std": float(volume_grid.std()),
        "volume_max": float(volume_grid.max()),
        "volume_zero_frac": float((volume_grid == 0).mean()),
    }

    return CityData(
        city=city,
        grid=grid,
        volume_grid=volume_grid,
        static_features=static,
        distance_km=distance_km.astype(np.float32),
        times=volume_df["time"].to_numpy(),
        n_sites=len(sites),
        cache_hit=cache_hit,
        diagnostics=diagnostics,
    )


# ======================================================================================
# Feature construction
# ======================================================================================
def build_feature_stack(city: CityData, cfg: DataConfig, history: Optional[np.ndarray] = None) -> np.ndarray:
    """(H, N, 7) feature stack for one city.

    ``history`` supplies the value of ``prev_volume`` for hour 0 (the real previous
    hour when this city is loaded inside a longer record).  If omitted, hour 0 uses the
    city's own mean demand, which is a neutral, documented placeholder -- never a silent
    zero, and never another city's value.
    """
    n = city.n_cells
    poi = city.static_features[:, 0:1]
    road = city.static_features[:, 1:2]
    pop = city.static_features[:, 2:3]
    charger = city.static_features[:, 3:4]

    avg_distance = city.distance_km.mean(axis=1, keepdims=True)
    travel_time = (avg_distance / float(cfg.drive_speed_kmh)).astype(np.float32)

    if cfg.waiting_time_mode == "chargers":
        # Original heuristic: t = c / (charger_density + eps)
        charger_density = charger / float(cfg.grid_size**2)
        waiting_time = (cfg.waiting_time_const / (charger_density + cfg.waiting_time_eps)).astype(np.float32)
    elif cfg.waiting_time_mode == "none":
        waiting_time = np.zeros((n, 1), dtype=np.float32)
    else:
        raise ValueError(f"unknown waiting_time_mode={cfg.waiting_time_mode!r}")

    static = np.concatenate([poi, road, pop, charger, travel_time, waiting_time], axis=1).astype(np.float32)
    static_b = np.broadcast_to(static[None, :, :], (city.n_hours, n, static.shape[1])).copy()

    if history is None:
        history = np.full((n,), float(city.volume_grid.mean()), dtype=np.float32)
    prev = np.empty((city.n_hours, n), dtype=np.float32)
    prev[0] = np.asarray(history, dtype=np.float32)
    if city.n_hours > 1:
        prev[1:] = city.volume_grid[:-1]

    if cfg.drop_prev_volume:
        out = static_b.copy()
    else:
        out = np.concatenate([static_b, prev[:, :, None]], axis=2)
    if cfg.calendar_features:
        # 记录是按小时连续的，索引 0 为当日 00:00，故 h % 24 即小时
        hod = ((np.arange(city.n_hours) % 24).astype(np.float32) / 24.0)
        out = np.concatenate([out, np.broadcast_to(hod[:, None, None], (city.n_hours, n, 1))], axis=2)
    if cfg.include_delta_channel:
        delta = np.zeros((city.n_hours, n), dtype=np.float32)
        if city.n_hours > 1:
            delta[1:] = city.volume_grid[1:] - city.volume_grid[:-1]
        out = np.concatenate([out, delta[:, :, None]], axis=2)
    if cfg.include_duplicate_channel:
        out = np.concatenate([out, prev[:, :, None]], axis=2)
    return out.astype(np.float32)


def feature_mean_std(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over (H, N, F); channels with ~0 variance get scale 1."""
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float = 0.0) -> np.ndarray:
    out = (x - mean) / std
    if clip and clip > 0:
        out = np.clip(out, -clip, clip)
    return out.astype(np.float32)
