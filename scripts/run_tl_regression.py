#!/usr/bin/env python3
"""Stricter local regression (fixtures/tl_*.json): supersession, multi-hop, correction, noise."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.service_evaluation import report_json, report_lines, run_tl_regression


def main() -> None:
    parser = argparse.ArgumentParser(description="TL-style regression suite (challenge §9-inspired)")
    parser.add_argument("--base-url", default=os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--strict", type=float, metavar="PCT", default=None)
    args = parser.parse_args()

    ev = run_tl_regression(args.base_url, cleanup=not args.no_cleanup)
    print("=== TL regression (stricter probes; local only) ===\n")
    if args.json:
        print(json.dumps(report_json(ev), indent=2))
    else:
        print("\n".join(report_lines(ev)))

    if args.strict is not None and ev.combined_relevance_pct < args.strict:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
