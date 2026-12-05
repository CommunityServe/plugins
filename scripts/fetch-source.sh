#!/usr/bin/env bash
# A checkout of mlx-serve at MLX_SERVE_REF in .kit-src/ (no submodules), the one build-kit.sh builds the kit from.
# Usage: scripts/fetch-source.sh [<ref> <folder>]: a plugin that generates a copy of a built-in from its own pinned
# ref (its own MLX_SERVE_REF file) passes that ref and a folder of its own. Idempotent; prints the checkout's path.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF="${1:-$(tr -d '[:space:]' < "$ROOT/MLX_SERVE_REF")}"
SRC="${2:-$ROOT/.kit-src}"
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$REF" ]; then
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote remove origin 2>/dev/null || true
  git -C "$SRC" remote add origin https://github.com/ddalcu/mlx-serve
  git -C "$SRC" fetch -q --depth 1 origin "$REF" >&2
  git -C "$SRC" checkout -q --detach FETCH_HEAD >&2
fi
echo "$SRC"
