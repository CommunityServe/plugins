#!/usr/bin/env bash
# Copies mlx-serve's Inkling 2 runner into src/ink2/ and rewrites it for the kit (scripts/sync_inkling2.py says how).
# Usage: scripts/sync-inkling2.sh <mlx-serve checkout> <rev>; scripts/sync-inkling2.sh --check <mlx-serve checkout> <rev>.
set -euo pipefail
exec python3 -I "$(cd "$(dirname "$0")" && pwd -P)/sync_inkling2.py" "$@"
