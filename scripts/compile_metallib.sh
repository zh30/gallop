#!/usr/bin/env bash
set -euo pipefail

# Optional ahead-of-time Metal shader compiler for Gallop.
# Requires full Xcode Command Line Tools (`xcrun metal` & `xcrun metallib`).
# Gallop does NOT require this script: when no `.metallib` is found, shaders
# compile lazily from embedded MSL source and cache via `MTLBinaryArchive`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SHADER_DIR="${REPO_ROOT}/crates/gallop-metal/shaders"
OUT_DIR="${1:-${HOME}/.gallop/cache/metallib}"

if ! xcrun -f metal >/dev/null 2>&1 || ! xcrun -f metallib >/dev/null 2>&1; then
  echo "ERROR: 'xcrun metal' / 'xcrun metallib' not found." >&2
  echo "Install Xcode Metal Toolchain or rely on Gallop's built-in runtime MSL + MTLBinaryArchive cache." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

for family in inkling2 qwen4 glimmer; do
  src="${SHADER_DIR}/${family}_kernels.metal"
  air="${OUT_DIR}/${family}.air"
  lib="${OUT_DIR}/${family}.metallib"
  if [[ ! -f "${src}" ]]; then
    echo "Skipping missing ${src}"
    continue
  fi
  echo "Compiling ${family} -> ${lib}..."
  xcrun metal -std=metal3.2 -O3 -I "${SHADER_DIR}" -c "${src}" -o "${air}"
  xcrun metallib "${air}" -o "${lib}"
  rm -f "${air}"
done

echo "Done. Precompiled libraries saved to ${OUT_DIR}."
echo "Gallop automatically discovers them (or set GALLOP_METALLIB_DIR=${OUT_DIR})."
