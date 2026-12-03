"""CLI wrapper for S8 report generation (tables, statistics, figures, verdict)."""

from __future__ import annotations

import argparse

from src.stats import make_report


def main() -> None:
    """Parse CLI arguments and run make_report."""
    parser = argparse.ArgumentParser(description="Generate PathDSP-X statistical report (S8).")
    parser.add_argument("--tag", default="matched", help="Tag of runs CSV/preds (e.g. matched).")
    parser.add_argument(
        "--authors-tag",
        default=None,
        help="Optional tag for authors-settings C0 baseline (e.g. authors).",
    )
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()
    make_report(tag=args.tag, authors_tag=args.authors_tag, config_path=args.config)


if __name__ == "__main__":
    main()

