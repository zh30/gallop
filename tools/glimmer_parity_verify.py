#!/usr/bin/env python3
"""Smoke-check local Muse Glimmer 1.5 INT4 installation and gallopd health."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Glimmer model dir + gallopd health")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path.home() / ".gallop/models/Muse-Glimmer-1.5-30B-INT4",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11435)
    args = p.parse_args()

    required = [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "packed_quant_config.json",
        "qat_quantization_spec.json",
    ]
    missing = [name for name in required if not (args.model_dir / name).exists()]
    if missing:
        print(f"MISSING in {args.model_dir}: {missing}", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}/health"
    with urllib.request.urlopen(url, timeout=3) as resp:
        health = json.loads(resp.read().decode())
    print(json.dumps({"model_dir": str(args.model_dir), "health": health}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())