#!/usr/bin/env python3
"""CLI for MAGI2EntroPackBuilder — preview or assemble a Mixed-BPP EntroPack model.

Examples:
    # Preview best recipe for a 160 GB budget (0 bytes downloaded)
    python build_entropack_mix.py --budget-gb 160 --dry-run

    # Auto-detect free RAM and build directly into your MAGI-2 models folder
    python build_entropack_mix.py --strategy "Auto (Fit My RAM)" --output-dir /path/to/entropack_mix

    # Custom layer recipe reusing local shards
    python build_entropack_mix.py --strategy "Custom Layer Recipe" \
        --recipe "2-6:3.4, 7-32:2.3, 33-37:3.4" \
        --local-source-root /mnt/magi2 --output-dir /mnt/magi2/entropack_edge_mix
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.entropack_builder import (
    DEFAULT_HF_REPO,
    DEFAULT_REVISION,
    STRATEGIES,
    build_entropack_mix,
    plan_entropack_mix,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble a Mixed-BPP MAGI-2 EntroPack checkpoint.")
    parser.add_argument("--strategy", choices=STRATEGIES, default=STRATEGIES[0])
    parser.add_argument("--budget-gb", type=float, default=160.0, help="Target size budget in decimal GB.")
    parser.add_argument("--recipe", default="2-6:3.4, 7-32:2.3, 33-37:3.4", help="Custom layer recipe.")
    parser.add_argument("--ram-reserve-gb", type=float, default=12.0, help="RAM headroom in Auto mode (GiB).")
    parser.add_argument("--output-dir", default="", help="Destination folder (default: ./<suggested_name>).")
    parser.add_argument("--local-source-root", default="", help="Reuse local entropack_*_sharded folders via hardlink.")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--dry-run", action="store_true", help="Print plan without downloading or writing files.")
    args = parser.parse_args()

    plan = plan_entropack_mix(
        strategy=args.strategy,
        budget_gb=args.budget_gb,
        custom_recipe=args.recipe,
        ram_reserve_gb=args.ram_reserve_gb,
    )
    out = Path(args.output_dir) if args.output_dir else Path(plan.suggested_folder_name())
    if args.dry_run:
        print(plan.format_summary(out, built=False))
        return

    built = build_entropack_mix(
        plan,
        out,
        repo_id=args.repo_id,
        revision=args.revision,
        local_source_root=args.local_source_root or None,
    )
    print(plan.format_summary(built, built=True))


if __name__ == "__main__":
    main()
