#!/usr/bin/env bash
# Copies mlx-serve's DeepSeek-V4.1 runner into src/ds41/ and rewrites it for the kit (scripts/sync_ds41.py says how).
# Usage: scripts/sync-ds41.sh <mlx-serve checkout> <rev>; scripts/sync-ds41.sh --check <mlx-serve checkout> <rev>.
set -euo pipefail
exec python3 -I "$(cd "$(dirname "$0")" && pwd -P)/sync_ds41.py" "$@"
