#!/usr/bin/env python3
"""Run the exact challenge §7 smoke test against a live service (requires OpenAI on server).

Usage::

    docker compose up -d
    python scripts/run_official_smoke.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx

from src.official_smoke import report_lines, run_official_smoke


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080"))
    p.add_argument("--no-cleanup", action="store_true", help="Leave user-1 in the DB")
    args = p.parse_args()

    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=120.0) as client:
        res = run_official_smoke(client, cleanup_user=not args.no_cleanup)
    print("\n".join(report_lines(res)))
    sys.exit(0 if res.ok else 1)


if __name__ == "__main__":
    main()
