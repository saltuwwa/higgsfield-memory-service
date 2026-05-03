#!/usr/bin/env python3
"""Seed fixture conversations, run recall + search probes, print relevance scores.

Requires a running API and OPENAI_API_KEY on the server.

Usage::

    set RUN_INTEGRATION=1
    set OPENAI_API_KEY=...
    docker compose up -d
    python scripts/eval_memory_service.py --base-url http://127.0.0.1:8080

Or with JSON::

    python scripts/eval_memory_service.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.service_evaluation import report_json, report_lines, run_full_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate memory service recall/search quality")
    parser.add_argument(
        "--base-url",
        default=os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080"),
        help="Service root URL",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Do not DELETE fixture users after evaluation (debug)",
    )
    parser.add_argument(
        "--strict",
        type=float,
        metavar="PCT",
        default=None,
        help="Exit with code 1 if combined_relevance_pct < PCT (e.g. 60)",
    )
    args = parser.parse_args()

    ev = run_full_evaluation(args.base_url, cleanup=not args.no_cleanup)
    if args.json:
        print(json.dumps(report_json(ev), indent=2))
    else:
        print("\n".join(report_lines(ev)))

    if args.strict is not None and ev.combined_relevance_pct < args.strict:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
