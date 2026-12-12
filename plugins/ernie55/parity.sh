#!/usr/bin/env bash
# Opt-in parity harness: builds parity.zig against the host's MLX and compares the toy model
# against the LeanZero reference dumps. Not part of `zig build test` (that stays MLX-free).
#
#   ERNIE_ORACLE_DIR   root holding tiny_out/ tiny_cache_out/ tiny_dspark_out/
#                      (default: ~/Documents/ai/inference/model/amazonErgo/oracle)
#   MLX_FRAMEWORKS     dir with libmlx.dylib/libmlxc.dylib (default: the mlx-serve app bundle
#                      under ~/Documents/ai/inference/mlx-serve, else its zig-out kit lib)
#   ZIG                zig binary (default: the repo's pinned toolchain)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
ZIG="${ZIG:-$ROOT/.zig-toolchain/zig}"
export ERNIE_ORACLE_DIR="${ERNIE_ORACLE_DIR:-$HOME/Documents/ai/inference/model/amazonErgo/oracle}"
KIT="${MLX_SERVE_KIT:-$ROOT/.kit/kit}"

# The plugin build generates the translated mlx-c module in its cache; reuse the newest.
(cd "$HERE" && "$ZIG" build -Doptimize=ReleaseFast >/dev/null)
MLX_ZIG="$(ls -t "$HERE"/.zig-cache/o/*/mlx.zig | head -1)"
if [ -z "$MLX_ZIG" ]; then echo "parity.sh: no mlx.zig in the build cache (run zig build first)" >&2; exit 1; fi

FW="${MLX_FRAMEWORKS:-}"
if [ -z "$FW" ]; then
  for cand in \
    "$HOME/Documents/ai/inference/mlx-serve/app/MLX-Serve.app/Contents/Frameworks" \
    "$HOME/Documents/ai/inference/mlx-serve/zig-out/kit/mlx-serve-plugin-kit-26.11.4/lib" \
    "$HOME/Documents/ai/inference/mlx-serve/lib/mlx/lib"; do
    [ -f "$cand/libmlx.dylib" ] && FW="$cand" && break
  done
fi
[ -n "$FW" ] && [ -f "$FW/libmlx.dylib" ] || { echo "parity.sh: libmlx.dylib not found (set MLX_FRAMEWORKS)" >&2; exit 1; }

"$ZIG" build-exe --dep mlx_serve --dep mlx_c \
  -Mroot="$HERE/parity.zig" \
  -Mmlx_serve="$KIT/src/kit.zig" \
  -Mmlx_c="$MLX_ZIG" \
  -lc -L"$FW" -lmlx -lmlxc -femit-bin="${TMPDIR:-/tmp}/ernie55-parity"
DYLD_LIBRARY_PATH="$FW" "${TMPDIR:-/tmp}/ernie55-parity"
