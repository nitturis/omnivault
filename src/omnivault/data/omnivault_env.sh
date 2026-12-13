# OmniVault shell environment: centralized ML caches + CLI download provenance capture.
# Source in ~/.bashrc:  source ~/.local/share/omnivault/omnivault_env.sh

export OMNIVAULT_ML_CACHE="${OMNIVAULT_ML_CACHE:-$HOME/DataVault/02_Areas/ml_cache}"
export HF_HOME="${HF_HOME:-$OMNIVAULT_ML_CACHE/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$OMNIVAULT_ML_CACHE/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$OMNIVAULT_ML_CACHE/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$OMNIVAULT_ML_CACHE/uv}"

mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" 2>/dev/null || true

_omnivault_record_fetch() {
  local tool="$1"
  local url="$2"
  local out_file="$3"
  local cmdline="$4"
  if command -v ov >/dev/null 2>&1 && [[ -n "$out_file" && -f "$out_file" && -n "$url" ]]; then
    ov provenance "$out_file" \
      --url "$url" \
      --source-app "$tool" \
      --cmdline "$cmdline" >/dev/null 2>&1 || true
  fi
}

curl() {
  local out_file="" remote_name=0 url="" prev=""
  local arg
  for arg in "$@"; do
    if [[ "$prev" == "-o" || "$prev" == "--output" ]]; then
      out_file="$arg"
      prev=""
      continue
    fi
    case "$arg" in
      -o|--output) prev="$arg" ;;
      -O|--remote-name) remote_name=1 ;;
      http://*|https://*|ftp://*) url="$arg" ;;
    esac
  done

  command curl "$@"
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    if [[ -z "$out_file" && $remote_name -eq 1 && -n "$url" ]]; then
      out_file="${url%%\?*}"
      out_file="${out_file##*/}"
    fi
    if [[ -n "$out_file" ]]; then
      _omnivault_record_fetch "curl" "$url" "$out_file" "curl $*"
    fi
  fi
  return $rc
}

wget() {
  local out_file="" url="" prev=""
  local arg
  for arg in "$@"; do
    if [[ "$prev" == "-O" || "$prev" == "--output-document" ]]; then
      out_file="$arg"
      prev=""
      continue
    fi
    case "$arg" in
      -O|--output-document) prev="$arg" ;;
      http://*|https://*|ftp://*) url="$arg" ;;
    esac
  done

  command wget "$@"
  local rc=$?
  if [[ $rc -eq 0 && "$out_file" != "-" ]]; then
    if [[ -z "$out_file" && -n "$url" ]]; then
      out_file="${url%%\?*}"
      out_file="${out_file##*/}"
    fi
    if [[ -n "$out_file" ]]; then
      _omnivault_record_fetch "wget" "$url" "$out_file" "wget $*"
    fi
  fi
  return $rc
}

