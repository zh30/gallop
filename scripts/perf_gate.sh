#!/usr/bin/env bash
set -euo pipefail

# Gallop Regression Performance Gate
# Usage:
#   ./scripts/perf_gate.sh [--baseline benchmarks/baseline.json] [--model-dir /path/to/qwen4]
#   ./scripts/perf_gate.sh --check-only metrics.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINE="${REPO_ROOT}/benchmarks/baseline.json"
MODEL_DIR="${HOME}/.gallop/models/Qwen4-35B-A3B-Uncensored-4bit"
CHECK_ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline) BASELINE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --check-only) CHECK_ONLY="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

compare_json() {
  local metrics_file="$1"
  python3 - "$BASELINE" "$metrics_file" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    base = json.load(f)
with open(sys.argv[2]) as f:
    cur = json.load(f)

max_reg = float(base.get("max_regression_pct", 5.0))
base_b = base.get("benchmarks", {})
failed = False

for key, val in cur.items():
    if key not in base_b:
        print(f"  [NEW]  {key}: {val:.2f} tok/s (no baseline)")
        continue
    b = float(base_b[key])
    v = float(val)
    delta_pct = (v - b) / b * 100.0
    threshold = b * (1.0 - max_reg / 100.0)
    status = "PASS" if v >= threshold else "FAIL"
    print(f"  [{status}] {key}: {v:.2f} tok/s (baseline {b:.2f}, {delta_pct:+.2f}%, limit -{max_reg:.1f}%)")
    if status == "FAIL":
        failed = True

if failed:
    sys.exit(1)
PY
}

if [[ -n "$CHECK_ONLY" ]]; then
  echo "Checking metrics in $CHECK_ONLY against $BASELINE..."
  compare_json "$CHECK_ONLY"
  exit 0
fi

echo "Building gallop-qwen4-bench (release)..."
cargo build --release --bin gallop-qwen4-bench --manifest-path "${REPO_ROOT}/Cargo.toml"

OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT

echo "Running gallop-qwen4-bench on ${MODEL_DIR}..."
"${REPO_ROOT}/target/release/gallop-qwen4-bench" \
  --model-dir "${MODEL_DIR}" \
  --max-tokens 64 \
  --effort off | tee "$OUT"

METRICS_JSON="$(mktemp)"
trap 'rm -f "$OUT" "$METRICS_JSON"' EXIT

python3 - "$OUT" "$METRICS_JSON" <<'PY'
import json, re, sys
text = open(sys.argv[1]).read()
metrics = {}
m_pf = re.search(r"Prefill \d+ tok in [\d.]+ ms \(([\d.]+) tok/s\)", text)
if m_pf:
    metrics["qwen4_prefill_dense_tok_s"] = float(m_pf.group(1))
m_dec = re.search(r"Decoded \d+ tok in [\d.]+s => ([\d.]+) tok/s", text)
if m_dec:
    metrics["qwen4_b1_decode_tok_s"] = float(m_dec.group(1))
if not metrics:
    print("ERROR: failed to parse benchmark throughput output", file=sys.stderr)
    sys.exit(1)
with open(sys.argv[2], "w") as f:
    json.dump(metrics, f, indent=2)
PY

echo "Comparing against ${BASELINE}..."
compare_json "$METRICS_JSON"
