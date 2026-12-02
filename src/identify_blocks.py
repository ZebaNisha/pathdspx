"""CLI to identify modality feature blocks and write data/processed/blocks.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.io_blocks import (
    PATHWAY_BLOCKS,
    identify_blocks,
    load_config,
    load_table,
    summarize_pathway_consistency,
)


def main() -> None:
    """Run block identification on an input table and save blocks.json."""
    parser = argparse.ArgumentParser(description="Identify PathDSP feature blocks.")
    parser.add_argument("--path", required=True, help="Path to raw input table.")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output JSON path (defaults to <processed>/blocks.json).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tol = float(cfg["block_tol"])
    processed_dir = Path(cfg["paths"]["processed"])
    out_path = Path(args.out) if args.out is not None else processed_dir / "blocks.json"

    df = load_table(args.path)
    cols = list(df.columns)
    blocks = identify_blocks(
        df,
        drug_col=cols[0],
        cell_col=cols[1],
        y_col=cols[-1],
        tol=tol,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(blocks, indent=2), encoding="utf-8")

    missing = summarize_pathway_consistency(blocks)
    print(f"Saved blocks to {out_path} (order_assumed={blocks['order_assumed']})")
    print("\nBlock counts:")
    for name, count in blocks["counts"].items():
        print(f"  {name:>8s}: {count}")

    print("\nPathway consistency (missing relative to union):")
    for block in PATHWAY_BLOCKS:
        miss = missing[block]
        print(f"  {block:>4s} (count={blocks['counts'][block]}, missing={len(miss)}): {miss}")


if __name__ == "__main__":
    main()

