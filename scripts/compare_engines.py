#!/usr/bin/env python3
"""
Reproducible same-machine benchmark harness comparing Gallop (local HTTP/SSE or CLI bench)
against external Apple Silicon engines (`mlx_lm`, `llama-cli`) on identical prompts & token budgets.

Usage:
  python3 scripts/compare_engines.py --model-dir ~/.gallop/models/Qwen4-35B-A3B-Uncensored-4bit
  python3 scripts/compare_engines.py --gallop-url http://127.0.0.1:11435 --prompt "Explain TCP congestion control concisely."
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path


def bench_gallop_http(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    usage = data.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    return {
        "engine": "gallop-http",
        "available": True,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_s": round(elapsed, 3),
        "e2e_tok_s": round(comp_toks / elapsed, 2) if elapsed > 0 and comp_toks > 0 else None,
    }


def bench_mlx_lm(model_dir: str, prompt: str, max_tokens: int) -> dict:
    exe = shutil.which("mlx_lm.generate")
    if not exe:
        return {"engine": "mlx_lm", "available": False, "reason": "mlx_lm.generate not installed"}
    cmd = [
        exe,
        "--model", model_dir,
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temp", "0.0",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"engine": "mlx_lm", "available": True, "error": proc.stderr[-500:]}
    gen_tps = None
    prompt_tps = None
    for line in proc.stdout.splitlines():
        if line.startswith("Prompt:") and "tokens-per-sec" in line:
            parts = line.split(",")
            if len(parts) >= 2:
                prompt_tps = float(parts[1].strip().split()[0])
        if line.startswith("Generation:") and "tokens-per-sec" in line:
            parts = line.split(",")
            if len(parts) >= 2:
                gen_tps = float(parts[1].strip().split()[0])
    return {
        "engine": "mlx_lm",
        "available": True,
        "wall_s": round(elapsed, 3),
        "prefill_tok_s": prompt_tps,
        "decode_tok_s": gen_tps,
    }


def bench_llama_cli(gguf_path: str | None, prompt: str, max_tokens: int) -> dict:
    exe = shutil.which("llama-cli")
    if not exe or not gguf_path or not Path(gguf_path).is_file():
        return {
            "engine": "llama.cpp",
            "available": False,
            "reason": "llama-cli or --gguf file not available",
        }
    cmd = [
        exe, "-m", gguf_path, "-p", prompt, "-n", str(max_tokens), "--temp", "0", "-ngl", "999",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = time.perf_counter() - t0
    return {
        "engine": "llama.cpp",
        "available": True,
        "returncode": proc.returncode,
        "wall_s": round(elapsed, 3),
        "stderr_tail": proc.stderr[-600:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallop-url", default="http://127.0.0.1:11435")
    parser.add_argument("--model", default="qwen4-35b-a3b-uncensored")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--gguf", default=None)
    parser.add_argument("--prompt", default="Explain the difference between mutex and rwlock in Rust concisely.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    results = []
    try:
        results.append(bench_gallop_http(args.gallop_url, args.model, args.prompt, args.max_tokens))
    except Exception as exc:
        results.append({"engine": "gallop-http", "available": False, "reason": str(exc)})

    if args.model_dir:
        results.append(bench_mlx_lm(args.model_dir, args.prompt, args.max_tokens))
    else:
        results.append({"engine": "mlx_lm", "available": False, "reason": "no --model-dir supplied"})

    results.append(bench_llama_cli(args.gguf, args.prompt, args.max_tokens))

    print(json.dumps(results, indent=2))
    print("\n| Engine | Available | Decode tok/s | Prefill tok/s | Wall (s) | Notes |")
    print("|---|---|---:|---:|---:|---|")
    for r in results:
        dec = r.get("decode_tok_s") or r.get("e2e_tok_s") or "-"
        pf = r.get("prefill_tok_s") or "-"
        wall = r.get("wall_s") or "-"
        note = r.get("reason") or r.get("error") or ""
        print(f"| {r['engine']} | {r['available']} | {dec} | {pf} | {wall} | {str(note)[:60]} |")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
