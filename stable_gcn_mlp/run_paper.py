#!/usr/bin/env python3
"""Run the paper's remaining experiments on the shared pipeline/splits.

    python -m stable_gcn_mlp.run_paper formula   --finetune-city SZH
    python -m stable_gcn_mlp.run_paper ablation  --finetune-city SZH --finetune-ratio 0.02
    python -m stable_gcn_mlp.run_paper sweep     --finetune-city SZH
"""
from __future__ import annotations
import argparse, sys
from .cli import add_common_args, config_from_args, parse_cities
from .config import DEFAULT_FINETUNE_CITY, DEFAULT_PRETRAIN_CITIES
from .paper_experiments import run_ablation, run_formula, sweep_finetune

RATIOS = [0.20, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01, 0.002]

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["formula", "ablation", "sweep"])
    p.add_argument("--pretrain-cities", type=str, default=",".join(DEFAULT_PRETRAIN_CITIES))
    p.add_argument("--finetune-city", type=str, default=DEFAULT_FINETUNE_CITY)
    p.add_argument("--finetune-ratio", type=float, default=0.02)
    p.add_argument("--finetune-epochs", type=int, default=None)
    p.add_argument("--finetune-learning-rate", type=float, default=None)
    p.add_argument("--ratios", type=float, nargs="+", default=RATIOS)
    p.add_argument("--val-hours", type=int, default=None,
                   help="hold-out window placed immediately before the test window; "
                        "default = the full default validation block")
    add_common_args(p)
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    name = a.run_name or f"{a.experiment}_s{cfg.seed}"
    if a.experiment == "formula":
        run_formula(a.finetune_city.upper(), cfg, run_name=name)
    elif a.experiment == "ablation":
        run_ablation(parse_cities(a.pretrain_cities), a.finetune_city.upper(), cfg,
                     finetune_ratio=a.finetune_ratio, finetune_epochs=a.finetune_epochs,
                     finetune_learning_rate=a.finetune_learning_rate,
                     val_hours=a.val_hours, run_name=name)
    else:
        sweep_finetune(parse_cities(a.pretrain_cities), a.finetune_city.upper(), cfg,
                       ratios=a.ratios, finetune_epochs=a.finetune_epochs,
                       finetune_learning_rate=a.finetune_learning_rate,
                       val_hours=a.val_hours, run_name=name)
    return 0

if __name__ == "__main__":
    sys.exit(main())
