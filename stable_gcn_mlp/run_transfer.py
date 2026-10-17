#!/usr/bin/env python3
"""Transfer: pretrain on several source cities, fine-tune on a small slice of the target.

Example
-------
    python -m stable_gcn_mlp.run_transfer \
        --pretrain-cities LOA,AMS,JHB,MEL,SPO --finetune-city SZH \
        --epochs 150 --finetune-epochs 50 --finetune-learning-rate 3e-4 \
        --finetune-ratio 0.02 --seed 42
"""

from __future__ import annotations

import argparse
import sys

from .cli import add_common_args, config_from_args, parse_cities
from .config import DEFAULT_FINETUNE_CITY, DEFAULT_PRETRAIN_CITIES
from .experiment import run_transfer


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pretrain-cities", type=str, default=",".join(DEFAULT_PRETRAIN_CITIES))
    p.add_argument("--finetune-city", type=str, default=DEFAULT_FINETUNE_CITY)
    p.add_argument("--finetune-ratio", type=float, default=0.02,
                   help="fraction of the target's training hours used for fine-tuning")
    p.add_argument("--finetune-epochs", type=int, default=None,
                   help="default: epochs/3")
    p.add_argument("--finetune-learning-rate", type=float, default=None,
                   help="default: learning_rate*0.3")
    p.add_argument("--target-only-epochs", type=int, default=None,
                   help="default: same as --finetune-epochs (fair comparison)")
    p.add_argument("--target-only-learning-rate", type=float, default=None,
                   help="default: same as --finetune-learning-rate (fair comparison)")
    add_common_args(p)
    args = p.parse_args(argv)

    cfg = config_from_args(args)
    cities = parse_cities(args.pretrain_cities)
    run_transfer(
        cities=cities,
        target=args.finetune_city.upper(),
        cfg=cfg,
        finetune_ratio=args.finetune_ratio,
        finetune_epochs=args.finetune_epochs,
        finetune_learning_rate=args.finetune_learning_rate,
        target_only_epochs=args.target_only_epochs,
        target_only_learning_rate=args.target_only_learning_rate,
        run_name=args.run_name,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
