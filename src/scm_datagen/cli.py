"""Command line: ``python -m scm_datagen --split dev`` (or ``heldout`` / ``all``).

Agent-visible files go to ``<data-root>/<split>/``; the answer key goes to
``<keys-root>/<split>/``, a directory no agent tool is ever pointed at.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scm_datagen import config as cfg
from scm_datagen.build import generate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="scm_datagen", description="Generate the synthetic supplier-disruption datasets.")
    parser.add_argument("--split", choices=[*cfg.SPLIT_SEEDS, "all"], default="all",
                        help="dev (prompt iteration), heldout (final scoring) or all")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the split's seed (single split only)")
    parser.add_argument("--data-root", type=Path, default=Path("data"),
                        help="parent of the agent-visible <split>/ directories")
    parser.add_argument("--keys-root", type=Path, default=Path("eval/keys"),
                        help="parent of the scorer-only <split>/ answer-key directories")
    args = parser.parse_args(argv)
    splits = list(cfg.SPLIT_SEEDS) if args.split == "all" else [args.split]
    if args.seed is not None and len(splits) != 1:
        parser.error("--seed needs a single --split")
    for split in splits:
        seed = cfg.SPLIT_SEEDS[split] if args.seed is None else args.seed
        summary = generate(seed, args.data_root / split, args.keys_root / split, split)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
