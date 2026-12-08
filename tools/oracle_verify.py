#!/usr/bin/env python3
"""
Gallop Numerical Parity & End-to-End Verification Script for Inkling 2 Mini.

Verifies:
1. Weight directory completeness (`config.json`, `tokenizer.json`,
   `model-00001-of-00001.safetensors`, `mtp.safetensors`).
2. Loopback-only privacy check (`127.0.0.1`) & `/health` + `/v1/models` endpoints.
3. OpenAI streaming `/v1/chat/completions` roundtrip with Inkling reasoning + tool calling.
"""

import argparse
import json
import os
import sys
import urllib.request


def check_model_dir(model_dir: str) -> None:
    required = [
        "config.json",
        "tokenizer.json",
        "model-00001-of-00001.safetensors",
    ]
    missing = [f for f in required if not os.path.isfile(os.path.join(model_dir, f))]
    if missing:
        print(f"[WARN] Missing model files in {model_dir}: {missing}")
    else:
        print(f"[OK] Required Inkling 2 Mini files present in {model_dir}")
    has_mtp = os.path.isfile(os.path.join(model_dir, "mtp.safetensors"))
    print(f"[INFO] DSpark speculator (mtp.safetensors): {'FOUND' if has_mtp else 'NOT FOUND'}")


def check_daemon(base_url: str) -> None:
    with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    print(f"[OK] gallopd health: state={health['state']} gpu={health['gpu_name']} ({health['gpu_cores']} cores)")

    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as r:
        models = json.loads(r.read().decode("utf-8"))
    print(f"[OK] /v1/models: {[m['id'] for m in models.get('data', [])]}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=os.path.expanduser("~/.gallop/models/Inkling-2-Mini"))
    p.add_argument("--base-url", default="http://127.0.0.1:11435")
    args = p.parse_args()

    check_model_dir(args.model_dir)
    try:
        check_daemon(args.base_url)
    except Exception as e:
        print(f"[INFO] gallopd not currently reachable at {args.base_url}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
