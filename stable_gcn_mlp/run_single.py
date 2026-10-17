#!/usr/bin/env python3
"""Train and evaluate on a single city.

Example
-------
    python -m stable_gcn_mlp.run_single --city SZH --epochs 150 --seed 42
"""

from __future__ import annotations

import argparse
import sys

from .cli import add_common_args, config_from_args
from .config import DEFAULT_FINETUNE_CITY, DEFAULT_PRETRAIN_CITIES
from .data import load_city
from .experiment import run_single
from .repro import environment_fingerprint


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", type=str, required=True, help="e.g. SZH, LOA")
    p.add_argument("--build-cache", action="store_true",
                   help="only build the static-feature cache for --city (and --also), then exit. "
                        "Do this once before a long run: the road/population work is the real bottleneck.")
    p.add_argument("--also", type=str, default=None,
                   help="comma-separated extra cities to cache alongside --city")
    add_common_args(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args)

    if args.build_cache:
        cities = [args.city.upper()] + (
            [c.strip().upper() for c in args.also.split(",") if c.strip()] if args.also else []
        )
        print(f"environment: {environment_fingerprint()}", flush=True)
        for c in cities:
            data = load_city(c, cfg.data)
            print(
                f"  cached {c}: {data.n_hours}h x {data.n_cells} cells, "
                f"active={int(data.active_cells().sum())}, sites={data.n_sites}, "
                f"cache_hit={data.cache_hit}",
                flush=True,
            )
        return 0

    run_single(args.city.upper(), cfg, run_name=args.run_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
