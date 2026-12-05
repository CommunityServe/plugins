#!/usr/bin/env bash
# Stage the mlx-serve plugin kit at .kit/kit/: the kit of mlx-serve at exactly MLX_SERVE_REF, named KIT_VERSION.
# Idempotent: a staged kit is reused only when it was staged for the same KIT_VERSION and MLX_SERVE_REF (its .version
# and .ref). Source, in order: $MLX_SERVE_KIT (a staged kit folder, e.g. mlx-serve's zig-out/kit/...; taken as given),
# the release asset mlx-serve-plugin-kit-<version>.tar.gz of ddalcu/mlx-serve only when the release's tag is at
# MLX_SERVE_REF, then, with MLX_SERVE_KIT_FROM_SOURCE=1, a kit built from mlx-serve at MLX_SERVE_REF
# (scripts/build-kit.sh; CI and release.yml set it). It says which. The kit's MLX pin must equal the server's.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(tr -d '[:space:]' < "$ROOT/KIT_VERSION")"
REF="$(tr -d '[:space:]' < "$ROOT/MLX_SERVE_REF")"
DEST="$ROOT/.kit/kit"

if [ -f "$DEST/.version" ] && [ "$(cat "$DEST/.version")" = "$VERSION" ] \
  && [ "$(cat "$DEST/.ref" 2>/dev/null)" = "$REF" ]; then
  echo "[fetch-kit] kit $VERSION at mlx-serve $REF already staged"; exit 0
fi
rm -rf "$ROOT/.kit"; mkdir -p "$ROOT/.kit"

if [ -n "${MLX_SERVE_KIT:-}" ]; then
  [ -f "$MLX_SERVE_KIT/build.zig" ] || { echo "[fetch-kit] MLX_SERVE_KIT=$MLX_SERVE_KIT is not a kit folder" >&2; exit 1; }
  echo "[fetch-kit] the kit at MLX_SERVE_KIT=$MLX_SERVE_KIT, taken as mlx-serve $REF" >&2
  cp -R "$MLX_SERVE_KIT" "$DEST"
else
  # The release's tag commit (an annotated tag's peeled ^{} line wins): its asset is the kit at MLX_SERVE_REF only then.
  TAG="$(git ls-remote https://github.com/ddalcu/mlx-serve "refs/tags/v$VERSION" "refs/tags/v$VERSION^{}" \
    | sort -k2 | tail -1 | cut -f1)"
  URL="https://github.com/ddalcu/mlx-serve/releases/download/v$VERSION/mlx-serve-plugin-kit-$VERSION.tar.gz"
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  if [ "$TAG" = "$REF" ] && curl -fsSL "$URL" -o "$TMP/kit.tar.gz"; then
    echo "[fetch-kit] release v$VERSION's kit asset: its tag is at MLX_SERVE_REF $REF" >&2
    mkdir "$TMP/x"; tar -xzf "$TMP/kit.tar.gz" -C "$TMP/x"
    mv "$TMP/x"/mlx-serve-plugin-kit-* "$DEST"
  elif [ "${MLX_SERVE_KIT_FROM_SOURCE:-0}" = 1 ]; then
    echo "[fetch-kit] building the kit from mlx-serve $REF (release v$VERSION's tag: ${TAG:-none})" >&2
    cp -R "$("$ROOT/scripts/build-kit.sh")" "$DEST"
  else
    echo "[fetch-kit] no release kit at MLX_SERVE_REF $REF (release v$VERSION's tag: ${TAG:-none})" >&2
    echo "  Set MLX_SERVE_KIT_FROM_SOURCE=1 to build it from mlx-serve at MLX_SERVE_REF (scripts/build-kit.sh)," >&2
    echo "  or point MLX_SERVE_KIT at a kit staged from that commit (mlx-serve: zig build kit)." >&2
    exit 1
  fi
fi
echo "$VERSION" > "$DEST/.version"
echo "$REF" > "$DEST/.ref"
echo "[fetch-kit] staged kit $VERSION (mlx-serve $REF) at $DEST"
