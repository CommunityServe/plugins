#!/usr/bin/env bash
# Generates src/mlx_serve/ for a build: the slice of mlx-serve at this plugin's own MLX_SERVE_REF, from a checkout in
# .mlx-serve-src/ (scripts/sync-mlx-serve.sh), with overlay/mlx_serve/ over it. That file is the slice's one pin, moved
# only by a re-sync; the repository's MLX_SERVE_REF pins the kit. build.sh runs it (plugin.json's "prepare"). It
# regenerates when the ref, the overlay, the scripts or build.zig (whose test filters the sync reads) changed since the
# last run, and on every run it checks the tree against the hash in scripts/mlx_serve.sha256
# (scripts/check-mlx-serve.sh), so only the reviewed tree builds.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$here/../.." && pwd)"
ref="$(tr -d '[:space:]' < "$here/MLX_SERVE_REF")"
stamp="$ref $(cat "$here/scripts/sync-mlx-serve.sh" "$here/scripts/slice.txt" "$here/scripts/cut.txt" "$here/build.zig" | shasum | cut -c1-16) $(cd "$here/overlay" && find . -type f | LC_ALL=C sort | xargs shasum | shasum | cut -c1-16)"
dst="$here/src/mlx_serve"
if [ ! -f "$dst/.generated" ] || [ "$(cat "$dst/.generated")" != "$stamp" ]; then
  src="$("$root/scripts/fetch-source.sh" "$ref" "$here/.mlx-serve-src")"
  if [ "$(git -C "$src" rev-parse HEAD)" != "$ref" ] || [ -n "$(git -C "$src" status --porcelain -- src)" ]; then
    echo "prepare: $src is not a clean checkout of $ref: delete it and build again" >&2
    exit 1
  fi
  rm -rf "$dst"
  mkdir -p "$dst"
  cp -R "$here/overlay/mlx_serve/." "$dst/"
  MLX_SERVE_KIT="${MLX_SERVE_KIT:-$root/.kit/kit}" OVERLAY="$here/overlay/mlx_serve" bash "$here/scripts/sync-mlx-serve.sh" "$src" >&2
  cp -R "$here/overlay/mlx_serve/." "$dst/"
  echo "$stamp" > "$dst/.generated"
fi
# The copies' mlx-c declarations come from the kit, as the plugin's own do (the repository's lint rule): the slice may sit
# at another mlx-serve than the kit, so none of it may declare mlx-c by hand.
bash "$root/scripts/lint.sh" --decls "$dst"
exec bash "$here/scripts/check-mlx-serve.sh"
