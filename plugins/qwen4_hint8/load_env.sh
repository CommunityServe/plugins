#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd -P)"

load_one_file() {
  local f="$1"
  local depth="${2:-0}"
  [ -f "$f" ] || return 0
  local includes=()
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%$'\r'}"
    case "$line" in
      "" ) continue ;;
      \#*)
        local trimmed="${line#\#}"
        trimmed="${trimmed#"${trimmed%%[![:space:]]*}"}"
        case "$trimmed" in
          @include\ *|@include$'\t'*)
            local inc="${trimmed#@include}"
            inc="${inc#"${inc%%[![:space:]]*}"}"
            inc="${inc%"${inc##*[![:space:]]}"}"
            case "$inc" in
              ""|*/*|*..*) ;;
              *) includes+=("$inc") ;;
            esac
            ;;
        esac
        continue
        ;;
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
  done < "$f"

  if [ "$depth" -eq 0 ] && [ "${#includes[@]}" -gt 0 ]; then
    local fdir
    fdir="$(cd "$(dirname "$f")" && pwd -P)"
    local inc
    for inc in "${includes[@]}"; do
      if [ -f "$fdir/$inc" ]; then
        load_one_file "$fdir/$inc" 1
      elif [ -f "$DIR/$inc" ]; then
        load_one_file "$DIR/$inc" 1
      fi
    done
  fi
}

if [ -n "${MLX_SERVE_QWEN4_ENV_FILE:-}" ]; then
  load_one_file "$MLX_SERVE_QWEN4_ENV_FILE" 0
else
  case "${MLX_SERVE_QWEN4_PROFILE:-hint8}" in
    hint4_fast|hint4-fast|hint4l_fast|hint4l-fast|fast)
      load_one_file "$DIR/qwen4_hint4l_fast.env" 0
      ;;
    hint4|hint4l)
      load_one_file "$DIR/qwen4_hint4l.env" 0
      ;;
    *)
      load_one_file "$DIR/qwen4_hint8.env" 0
      ;;
  esac
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi
