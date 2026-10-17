# Cross-City Transfer Learning for Grid-Cell EV Charging Demand Prediction in Data-Scarce Cities

A reproducible reference implementation of a **LightGCN + MLP** framework that predicts
hourly electric-vehicle (EV) charging demand on a regular grid, transferring knowledge
from five data-rich source cities to a target city that provides only a small labelled
subset of its own history.

This repository accompanies the conference paper *"Cross-City Transfer Learning for
Electric Vehicle Charging Demand Prediction in Data-Scarce Cities"*.

---

## Method at a glance

```
grid-cell features                spatial aggregation            regression
──────────────────                ───────────────────            ──────────
[poi_density,                      4-neighbour grid graph        MLP head
 road_density,                     A_norm = D^-1/2 (A+I) D^-1/2  (128, 64)
 pop_density,            ───►      LightGCN propagation  ───►   → demand y_t
 charger_num,                     (frozen, uniform 1/K
 travel_time,                      layer mixing, zero
 waiting_time,                     learnable weights)
 prev_volume]
```

* **Input** — 7 channels per cell (`F = 7`): static regional attributes plus dynamic state.
* **Graph** — a fixed 15x15 four-neighbour lattice: 225 nodes, 420 undirected edges,
  node degrees 2 / 3 / 4 at corner / edge / interior cells. A regular grid is used
  deliberately, so that every city shares the same node count, feature schema and
  adjacency structure and parameters transfer directly.
* **Propagation** — symmetric-normalised neighbourhood averaging with **no** layer-wise
  feature transformation and **no** nonlinearity. The per-layer mixing weights are a
  frozen `1/K` buffer, not trainable parameters, so all 9 345 trainable weights live in
  the MLP head.
* **Transfer protocols** — `Target Only` (TO, random init), `Pretrain Only` (PO, source
  weights applied directly) and `Fine-tune` (FT, source weights adapted with target data).

## Results

Target city SZH; 400-hour window per city; 150 pretraining + 50 fine-tuning epochs;
2% of the target-city window (8 h) labelled; mean over **5 seeds**.

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| Formula baseline | 984.68 | 5463.72 | -0.0335 |
| Target Only (TO) | 1019.44 | 4874.91 | 0.1763 |
| Pretrain Only (PO) | 893.49 | 1936.76 | 0.8692 |
| **Fine-tune (FT)** | **523.40** | **1408.72** | **0.9304** |

The shape quality of the zero-shot prediction (scale-invariant rho^2) is **0.8694**:
source pretraining already transfers the spatial demand structure, and the remaining gap
to FT is a magnitude calibration that the fine-tuning stage performs.

## Data availability

**This repository does not redistribute any dataset.** The input data come from
third-party sources with their own terms of use, and none of them may be mirrored
here. Everything below must be obtained from the original provider.

| Data | Used for | Source | Terms |
|---|---|---|---|
| CHARGED — hourly charging volume, sites, chargers, POI | target variable and 6 of the 7 input channels | IntelligentSystemsLab, Sun Yat-sen University: <https://github.com/IntelligentSystemsLab/CHARGED> | distributed by the authors; contact them for reuse. No open-source licence is bundled, so it must not be redistributed |
| OpenStreetMap road network (per city, GeoJSON) | `road_density` channel | © OpenStreetMap contributors, <https://www.openstreetmap.org> | ODbL 1.0 — attribution required, derivative databases must stay ODbL |
| LandScan Global 2023 population raster | `pop_density` channel | Oak Ridge National Laboratory, <https://landscan.ornl.gov> | requires registration and acceptance of the ORNL terms; redistribution is restricted |

Expected layout under `--data-root` (default: the directory that contains all three):

```
<data-root>/
├── CHARGED-main/data/
│   ├── LOA_remove_zero/{volume,sites,chargers,poi,distance,...}.csv
│   ├── AMS_remove_zero/ ...
│   ├── JHB_remove_zero/ ...
│   ├── MEL_remove_zero/ ...
│   ├── SPO_remove_zero/ ...
│   └── SZH_remove_zero/ ...
├── 获取路网数据/路网数据/{LOA,AMS,JHB,MEL,SPO}_Roads.geojson
├── data/road_sz.geojson                      # SZH road network
└── landscan-global-2023-assets/
    └── landscan-global-2023.tif
```

Every path can be overridden individually:

```bash
python -m stable_gcn_mlp.run_transfer \
    --data-root      /path/to/data \
    --road-path      /path/to/roads.geojson \
    --poi-path       /path/to/poi.csv \
    --population-path /path/to/landscan.tif \
    ...
```

The grid-aggregated static features are cached under `cache/` on the first run, so the
raster and GeoJSON files are only read once. **The cache is derived from the restricted
sources and is therefore not published either** — it is regenerated locally.

### Minimal synthetic check

Because the real data cannot be shipped, `tests/test_invariants.py` runs without it:
the 25 tests cover graph construction, normalisation, the R² decomposition, atomic cache
writes and the transfer-protocol invariants, and use small synthetic arrays.

## Installation

Requires Python >= 3.10 and PyTorch.

```bash
pip install numpy pandas torch geopandas rasterio shapely
```

`data.py` reads, under `--data-root`:

* `CHARGED-main/data/{CITY}_remove_zero/*.csv` — demand, sites, chargers, POI
* `获取路网数据/路网数据/{CITY}_Roads.geojson` — road network (`data/road_sz.geojson` for SZH)
* `landscan-global-2023-assets/landscan-global-2023.tif` — population raster

Override any of these with `--data-root`, `--road-path`, `--poi-path`,
`--population-path`. Static features are cached under `cache/` after the first run.

## Usage

```bash
# Single-city training
python -m stable_gcn_mlp.run_single --city LOA --gnn-type lightgcn --epochs 25

# Cross-city transfer: one run reports TO, PO and FT
python -m stable_gcn_mlp.run_transfer \
    --pretrain-cities LOA,AMS,JHB,MEL,SPO --finetune-city SZH \
    --gnn-type lightgcn --epochs 150 --finetune-epochs 50 \
    --finetune-learning-rate 3e-4 --finetune-ratio 0.02 \
    --max-hours 400 --seed 42 --threads 1

# Paper experiments: formula baseline, leave-one-source-out, ratio sweep
python -m stable_gcn_mlp.run_paper formula  --finetune-city SZH --max-hours 400
python -m stable_gcn_mlp.run_paper ablation --finetune-city SZH --finetune-ratio 0.02
python -m stable_gcn_mlp.run_paper sweep    --finetune-city SZH \
    --ratios 0.20 0.10 0.05 0.04 0.03 0.02 0.01

# Aggregate run outputs into the paper's tables
python stable_gcn_mlp/make_tables.py <output_dir>
```

## Reproducibility

Bit-exact reproducibility is a design goal, not an accident:

* **one thread** — `torch.set_num_threads(1)`; this, not the `OMP_NUM_THREADS`
  environment variable, is what fixes the floating-point reduction order;
* **deterministic kernels** — `torch.use_deterministic_algorithms(True)`, TF32 and cuDNN
  benchmarking disabled;
* **named seed offsets** — every random stream (initialisation, batch order, dropout) has
  its own documented offset, so the initial weights depend only on `--seed`;
* **stateless LR schedule** — the learning rate is a pure function of the epoch index;
* **best-checkpoint selection** — the reported weights are those with the lowest
  validation loss, not the last epoch;
* **provenance** — every result carries a `config_digest` and a `data_digest` (SHA-256 of
  the input tensors); two runs with identical digests can differ only on the model side.

Verify with:

```bash
python -m stable_gcn_mlp.check_reproducibility --city LOA --gnn-type lightgcn
python tests/test_invariants.py     # 25 invariant tests
```

## Repository layout

```
stable_gcn_mlp/
|-- config.py              typed configuration, config digest
|-- data.py                CSV / GeoJSON / raster loading, grid aggregation, static cache
|-- model.py               LightGCN / GCN / GCN-Res / GAT / MLP variants, MLP head
|-- train.py               deterministic training loop, checkpoint selection
|-- evaluate.py            MAE / RMSE / R2, rho^2 decomposition, affine recalibration
|-- experiment.py          splits, scalers, transfer protocols
|-- paper_experiments.py   formula baseline, ablation, ratio sweep
|-- repro.py               determinism and seed offsets
|-- cli.py, run_*.py       command-line entry points
`-- make_tables.py         table aggregation
tests/test_invariants.py   invariants encoding the bugs found during development
docs/                      detailed experiment logs and diagnostics (Chinese)
figures/                   result figures
```

## Data splits

Chronological, never shuffled. For a 400-hour window per city
(`--val-ratio 0.15`, `--test-ratio 0.2`):

```
[0 ......... 260)  train   260 h   parameters
[260 ....... 320)  val      60 h   checkpoint / LR selection only
[320 ....... 400)  test     80 h   every reported number
```

Fine-tuning uses the **first** `n = round(400 * ratio)` hours of the training segment, so
changing the ratio changes only the amount of data, never which period it comes from.

## Citation

```bibtex
@inproceedings{crosscity_ev_charging,
  title     = {Cross-City Transfer Learning for Electric Vehicle Charging Demand
               Prediction in Data-Scarce Cities},
  booktitle = {IEEE International Conference on Smart Grid and Smart Cities (ICSGSC)},
  year      = {2026}
}
```

## License

Released under the **Apache License 2.0** - see [LICENSE](LICENSE).
