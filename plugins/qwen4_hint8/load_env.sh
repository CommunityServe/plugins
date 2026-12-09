#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd -P)"
if [ -n "${MLX_SERVE_QWEN4_ENV_FILE:-}" ]; then
  ENV_FILE="$MLX_SERVE_QWEN4_ENV_FILE"
else
  case "${MLX_SERVE_QWEN4_PROFILE:-hint8}" in
    hint4|hint4l) ENV_FILE="$DIR/qwen4_hint4l.env" ;;
    *) ENV_FILE="$DIR/qwen4_hint8.env" ;;
  esac
fi

if [ -f "$ENV_FILE" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%$'\r'}"
    case "$line" in
      ""|\#*) continue ;;
    esac
    line="${line#export }"
    key="${line%%=*}"
    val="${line#*=}"
    key="${key// /}"
    [ -n "$key" ] || continue
    case "$val" in
      \"*\") val="${val#\"}"; val="${val%\"}" ;;
      \'*\') val="${val#\'}"; val="${val%\'}" ;;
      *) val="${val%%#*}"; val="${val%"${val##*[![:space:]]}"}" ;;
    esac
    eval "if [ -z \"\${$key+x}\" ]; then export $key=\"\$val\"; fi"
  done < "$ENV_FILE"
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi
