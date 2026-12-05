#!/usr/bin/env bash
set -Eeuo pipefail

# Deploy Hugging Face GGUF models with llama.cpp on a RunPod GPU Pod.
# Run this from a RunPod GPU image with an NVIDIA runtime attached.

WORKSPACE="${WORKSPACE:-/workspace}"
LLAMA_VERSION="${LLAMA_VERSION:-b12973}"
LLAMA_CPP_DIR="$WORKSPACE/llama-$LLAMA_VERSION"
CUDA_RUNTIME_DIR="$WORKSPACE/cudart-llama-$LLAMA_VERSION-bin-ubuntu-cuda-12.8-x64"
PORT="${PORT:-8000}"
PUBLIC_HTTP="${PUBLIC_HTTP:-1}"
if [[ -z "${HOST:-}" ]]; then
  case "$PUBLIC_HTTP" in
    1|true|TRUE|yes|YES) HOST="0.0.0.0" ;;
    *) HOST="127.0.0.1" ;;
  esac
else
  HOST="$HOST"
fi
CTX_SIZE="${CTX_SIZE:-}"
CTX_PER_SLOT="${CTX_PER_SLOT:-400000}"
UBATCH_SIZE="${UBATCH_SIZE:-256}"
PARALLEL="${PARALLEL:-1}"
GPU_LAYERS="${GPU_LAYERS:-99}"
KV_OFFLOAD="${KV_OFFLOAD:-1}"
QUANT="${QUANT:-Q4_K_M}"
READY_TIMEOUT="${READY_TIMEOUT:-600}"
API_KEY_FILE="${API_KEY_FILE:-$WORKSPACE/llama-api-key}"
API_KEY_COUNT="${API_KEY_COUNT:-1}"
LOG_FILE="${LOG_FILE:-$WORKSPACE/llama-server.log}"
PID_FILE="${PID_FILE:-$WORKSPACE/llama-server.pid}"
HF_CLI_BIN_DIR="$WORKSPACE/.hf-cli-bin"
DEFAULT_HF_REPO="ggml-org/Qwen4-35B-A3B-GGUF"
QWEN38_HF_REPO="ggml-org/Qwen3.8-27B-GGUF"
LEGACY_HF_REPO="AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
HF_REPO="${HF_REPO:-$DEFAULT_HF_REPO}"
HF_MODEL_FILE="${HF_MODEL_FILE:-}"
HF_EXTRA_FILES="${HF_EXTRA_FILES:-}"
HF_MMPROJ_FILE="${HF_MMPROJ_FILE:-}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"

HF_REPO_SLUG="${HF_REPO//\//--}"
DEFAULT_MODEL_DIR="$WORKSPACE/models/$HF_REPO_SLUG"
MODEL_DIR="${MODEL_DIR:-$DEFAULT_MODEL_DIR}"
MODEL_FILE=""

SERVER_BIN="$LLAMA_CPP_DIR/llama-server"

usage() {
  cat <<'USAGE'
Pemakaian:
  ./setup_runpod_gguf.sh setup   # install runtime, download model, start API
  ./setup_runpod_gguf.sh start   # start server dari model yang sudah ada
  ./setup_runpod_gguf.sh status  # tampilkan status server
  ./setup_runpod_gguf.sh stop    # hentikan server

Environment yang bisa diubah:
  WORKSPACE=/workspace   lokasi volume RunPod
  HF_REPO=owner/repo      repo model Hugging Face; default Qwen4 GGUF
  HF_MODEL_FILE=file.gguf file GGUF utama dari repo tersebut
  HF_EXTRA_FILES="..."   file GGUF tambahan, mis. shard lain (pisahkan spasi)
  HF_MMPROJ_FILE=file.gguf projector untuk model multimodal; opsional
                         gunakan HF_MMPROJ_FILE=none untuk menonaktifkannya
  HF_REVISION=main        branch, tag, atau commit HF yang dipakai
  MODEL_ALIAS=hf-model    nama API yang harus cocok dengan opencode.example.json
  MODEL_DIR=/workspace/models/... lokasi file model yang diunduh
  QUANT=Q4_K_M            Q4_K_M, Q4_K, atau Q8_0 untuk repo Qwen4 default;
                          quant Qwen3.8 dan Inkling lama juga didukung
  PORT=8000              port API internal; tidak perlu diekspos untuk SSH tunnel
  HOST=127.0.0.1         bind lokal; gunakan 0.0.0.0 untuk URL publik RunPod
  PUBLIC_HTTP=1          default: bind 0.0.0.0; port HTTP harus diekspos
  PUBLIC_HTTP=0          bind ke 127.0.0.1 untuk SSH tunnel saja
  CTX_PER_SLOT=400000    context default untuk setiap slot inference
  CTX_SIZE=...           total pool opsional; jika diisi, mengesampingkan CTX_PER_SLOT
  UBATCH_SIZE=256        micro-batch untuk menahan pemakaian VRAM konteks panjang
  PARALLEL=1             jumlah request inference yang diproses bersamaan
  GPU_LAYERS=99          jumlah layer di VRAM; gunakan 'auto' atau angka lebih kecil
  KV_OFFLOAD=1           1=KV cache di VRAM (default); 0=KV cache di RAM sistem
  API_KEY_COUNT=1        jumlah minimum API key unik di API_KEY_FILE
  LLAMA_VERSION=b12973   rilis llama.cpp dengan dukungan Qwen4

Skrip ini menggunakan llama.cpp dan hanya menerima model dalam format GGUF.
USAGE
}

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "Perintah '$1' tidak ditemukan. Gunakan image RunPod GPU dengan NVIDIA runtime."
}

resolve_model_settings() {
  if [[ -z "$HF_MODEL_FILE" ]]; then
    case "$HF_REPO" in
      "$DEFAULT_HF_REPO")
        case "$QUANT" in
          Q4_K_M)
            HF_MODEL_FILE="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
            HF_EXTRA_FILES="Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
            ;;
          Q4_K)
            HF_MODEL_FILE="Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"
            HF_EXTRA_FILES="Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf"
            ;;
          Q8_0)
            HF_MODEL_FILE="Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
            HF_EXTRA_FILES="Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf"
            ;;
          *) fail "QUANT harus Q4_K_M, Q4_K, atau Q8_0 untuk repo Qwen4 (nilai: $QUANT)." ;;
        esac
        ;;
      "$QWEN38_HF_REPO")
        case "$QUANT" in
          Q4_K_M) HF_MODEL_FILE="Qwen3.8-27B-Q4_K_M.gguf" ;;
          Q8_0) HF_MODEL_FILE="Qwen3.8-27B-Q8_0.gguf" ;;
          BF16) HF_MODEL_FILE="Qwen3.8-27B-BF16.gguf" ;;
          *) fail "QUANT harus Q4_K_M, Q8_0, atau BF16 untuk repo Qwen3.8 (nilai: $QUANT)." ;;
        esac
        ;;
      "$LEGACY_HF_REPO")
        case "$QUANT" in
          Q4_K|Q4_K_M) HF_MODEL_FILE="Inkling-2-Mini-Uncensored-AD-Q4_K.gguf" ;;
          IQ3_S) HF_MODEL_FILE="Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf" ;;
          IQ2_M) HF_MODEL_FILE="Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf" ;;
          *) fail "QUANT harus Q4_K, Q4_K_M, IQ3_S, atau IQ2_M untuk repo Inkling (nilai: $QUANT)." ;;
        esac
        ;;
      *) fail "Set HF_MODEL_FILE ke file .gguf di repo $HF_REPO." ;;
    esac
  fi

  MODEL_FILE="$HF_MODEL_FILE"
  [[ "$MODEL_FILE" == *.gguf ]] || fail "llama.cpp perlu file GGUF. HF_MODEL_FILE harus berakhiran .gguf; format safetensors perlu backend lain."

  if [[ "$HF_MMPROJ_FILE" == "none" ]]; then
    HF_MMPROJ_FILE=""
  elif [[ -z "$HF_MMPROJ_FILE" ]]; then
    case "$HF_REPO" in
      "$DEFAULT_HF_REPO") HF_MMPROJ_FILE="mmproj-Qwen4-35B-A3B-Q8_0.gguf" ;;
      "$QWEN38_HF_REPO") HF_MMPROJ_FILE="mmproj-Qwen3.8-27B-Q8_0.gguf" ;;
      "$LEGACY_HF_REPO") HF_MMPROJ_FILE="mmproj-Inkling-2-Mini-Uncensored-F16.gguf" ;;
    esac
  fi
  [[ -z "$HF_MMPROJ_FILE" || "$HF_MMPROJ_FILE" == *.gguf ]] || fail "HF_MMPROJ_FILE harus file .gguf atau bernilai none."

  local extra_file
  local -a extra_files=()
  read -r -a extra_files <<< "$HF_EXTRA_FILES"
  for extra_file in "${extra_files[@]}"; do
    [[ "$extra_file" == *.gguf ]] || fail "HF_EXTRA_FILES hanya boleh berisi file .gguf (nilai: $extra_file)."
  done
}

install_system_dependencies() {
  local missing=()
  local package
  local status
  for package in ca-certificates curl tar procps util-linux; do
    status="$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)"
    [[ "$status" == "install ok installed" ]] || missing+=("$package")
  done

  if ((${#missing[@]})); then
    command -v apt-get >/dev/null 2>&1 || fail "Paket sistem belum lengkap dan apt-get tidak tersedia."
    [[ "$(id -u)" -eq 0 ]] || fail "Perlu root untuk memasang paket sistem; jalankan di terminal Pod RunPod sebagai root."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends "${missing[@]}"
  fi

  require_command curl
  require_command tar
  require_command ps
  require_command setsid
}

install_hf_cli() {
  if ! command -v hf >/dev/null 2>&1 && [[ ! -x "$HF_CLI_BIN_DIR/hf" ]]; then
    local installer="$WORKSPACE/hf-cli-install.sh"
    require_command curl
    curl -fL --retry 3 https://hf.co/cli/install.sh -o "$installer"
    HF_CLI_BIN_DIR="$HF_CLI_BIN_DIR" bash "$installer" --no-modify-path --exclude-skill
    rm -f "$installer"
  fi
  if [[ -x "$HF_CLI_BIN_DIR/hf" ]]; then
    export PATH="$HF_CLI_BIN_DIR:$PATH"
  fi
  require_command hf
}

check_cuda() {
  require_command nvidia-smi
  nvidia-smi -L >/dev/null || fail "GPU NVIDIA tidak terdeteksi di Pod ini."
}

download_model() {
  mkdir -p "$MODEL_DIR"
  local -a files=("$MODEL_FILE")
  local -a extra_files=()
  local extra_file
  read -r -a extra_files <<< "$HF_EXTRA_FILES"
  for extra_file in "${extra_files[@]}"; do
    files+=("$extra_file")
  done
  if [[ -n "$HF_MMPROJ_FILE" ]]; then
    files+=("$HF_MMPROJ_FILE")
  fi

  echo "Mengunduh file GGUF dari $HF_REPO (revision $HF_REVISION) ke $MODEL_DIR ..."
  hf download "$HF_REPO" "${files[@]}" --revision "$HF_REVISION" --local-dir "$MODEL_DIR"
}

build_llama_cpp() {
  local bin_archive="$WORKSPACE/llama-$LLAMA_VERSION-bin-ubuntu-cuda-12.8-x64.tar.gz"
  local cuda_archive="$WORKSPACE/cudart-llama-$LLAMA_VERSION-bin-ubuntu-cuda-12.8-x64.tar.gz"
  mkdir -p "$WORKSPACE"

  if [[ ! -x "$SERVER_BIN" ]]; then
    [[ -e "$LLAMA_CPP_DIR" ]] && fail "$LLAMA_CPP_DIR sudah ada tetapi tidak berisi llama-server. Hapus folder parsial itu atau ubah WORKSPACE/LLAMA_VERSION."
    if [[ ! -s "$bin_archive" ]]; then
      curl -fL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_VERSION/llama-$LLAMA_VERSION-bin-ubuntu-cuda-12.8-x64.tar.gz" -o "$bin_archive"
    fi
    if [[ ! -s "$cuda_archive" ]]; then
      curl -fL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_VERSION/cudart-llama-$LLAMA_VERSION-bin-ubuntu-cuda-12.8-x64.tar.gz" -o "$cuda_archive"
    fi
    tar -xzf "$bin_archive" -C "$WORKSPACE"
    tar -xzf "$cuda_archive" -C "$WORKSPACE"
    rm -f "$bin_archive" "$cuda_archive"
  fi

  [[ -x "$SERVER_BIN" ]] || fail "Paket llama.cpp $LLAMA_VERSION tidak berisi $SERVER_BIN."
  [[ -d "$CUDA_RUNTIME_DIR" ]] || fail "CUDA runtime tidak ditemukan: $CUDA_RUNTIME_DIR."
  export LD_LIBRARY_PATH="$LLAMA_CPP_DIR:$CUDA_RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$SERVER_BIN" --version
}

ensure_api_key() {
  mkdir -p "$(dirname "$API_KEY_FILE")"
  [[ "$API_KEY_COUNT" =~ ^[1-9][0-9]*$ ]] || fail "API_KEY_COUNT harus berupa bilangan bulat positif (nilai: $API_KEY_COUNT)."
  require_command python3
  umask 077
  python3 - "$API_KEY_FILE" "$API_KEY_COUNT" <<'PY'
import secrets
import sys
from pathlib import Path

key_file = Path(sys.argv[1])
target_count = int(sys.argv[2])
existing_lines = key_file.read_text().splitlines() if key_file.exists() else []
existing_keys = [line.strip() for line in existing_lines if line.strip() and not line.lstrip().startswith("#")]
missing_count = max(0, target_count - len(existing_keys))
if missing_count:
    needs_newline = key_file.exists() and key_file.stat().st_size > 0 and not key_file.read_bytes().endswith(b"\n")
    with key_file.open("a", encoding="utf-8") as output:
        if needs_newline:
            output.write("\n")
        for _ in range(missing_count):
            output.write(secrets.token_hex(32) + "\n")
PY
  chmod 600 "$API_KEY_FILE"
}

server_pid() {
  if [[ -s "$PID_FILE" ]]; then
    cat "$PID_FILE"
  fi
}

server_command() {
  ps -p "$1" -o args= 2>/dev/null || true
}

start_server() {
  resolve_context_settings
  resolve_memory_settings
  [[ -x "$SERVER_BIN" ]] || fail "llama-server belum dibuat. Jalankan setup terlebih dahulu."
  [[ -s "$MODEL_DIR/$MODEL_FILE" ]] || fail "Model tidak ditemukan: $MODEL_DIR/$MODEL_FILE. Jalankan setup terlebih dahulu."
  if [[ -n "$HF_MMPROJ_FILE" ]]; then
    [[ -s "$MODEL_DIR/$HF_MMPROJ_FILE" ]] || fail "Projector tidak ditemukan: $MODEL_DIR/$HF_MMPROJ_FILE. Jalankan setup terlebih dahulu."
  fi
  export LD_LIBRARY_PATH="$LLAMA_CPP_DIR:$CUDA_RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ensure_api_key

  local old_pid
  old_pid="$(server_pid || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    local current_command
    local kv_offload_flag="--kv-offload"
    if [[ "$KV_OFFLOAD" == "0" ]]; then
      kv_offload_flag="--no-kv-offload"
    fi
    current_command="$(server_command "$old_pid")"
    if [[ "$current_command" == *"llama-server"* ]]; then
      if [[ "$current_command" == *"$SERVER_BIN"* && "$current_command" == *"$MODEL_DIR/$MODEL_FILE"* && "$current_command" == *"--alias $MODEL_ALIAS"* && "$current_command" == *"--host $HOST"* && "$current_command" == *"--port $PORT"* && "$current_command" == *"--ctx-size $CTX_SIZE"* && "$current_command" == *"--ubatch-size $UBATCH_SIZE"* && "$current_command" == *"--n-gpu-layers $GPU_LAYERS"* && "$current_command" == *"--parallel $PARALLEL"* && " $current_command " == *" $kv_offload_flag "* && ( -z "$HF_MMPROJ_FILE" || "$current_command" == *"--mmproj $MODEL_DIR/$HF_MMPROJ_FILE"* ) ]]; then
        echo "llama-server sudah berjalan (PID $old_pid). Log: $LOG_FILE"
        return
      fi
      echo "Konfigurasi server berubah; menghentikan proses lama (PID $old_pid)."
      stop_server
    else
      echo "PID lama $old_pid sudah dipakai proses lain; menghapus file PID usang."
      rm -f "$PID_FILE"
    fi
  fi
  rm -f "$PID_FILE"

  local kv_cache_location="VRAM"
  if [[ "$KV_OFFLOAD" == "0" ]]; then
    kv_cache_location="RAM sistem"
  fi
  echo "Menjalankan llama-server pada $HOST:$PORT (context pool $CTX_SIZE; sekitar $((CTX_SIZE / PARALLEL)) token per slot; GPU layers $GPU_LAYERS; KV cache $kv_cache_location) ..."
  local -a server_args=(
    --model "$MODEL_DIR/$MODEL_FILE"
    --jinja
    --alias "$MODEL_ALIAS"
    --host "$HOST"
    --port "$PORT"
    --ctx-size "$CTX_SIZE"
    --ubatch-size "$UBATCH_SIZE"
    --n-gpu-layers "$GPU_LAYERS"
    --parallel "$PARALLEL"
    --flash-attn on
    --no-webui
    --api-key-file "$API_KEY_FILE"
  )
  if [[ "$KV_OFFLOAD" == "0" ]]; then
    server_args+=(--no-kv-offload)
  else
    server_args+=(--kv-offload)
  fi
  if [[ -n "$HF_MMPROJ_FILE" ]]; then
    server_args+=(--mmproj "$MODEL_DIR/$HF_MMPROJ_FILE")
  fi
  setsid "$SERVER_BIN" "${server_args[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
  echo "$!" > "$PID_FILE"

  local pid
  pid="$(server_pid)"
  local elapsed=0
  while (( elapsed < READY_TIMEOUT )); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo "Server siap. URL lokal: http://127.0.0.1:$PORT/v1"
      if [[ "$HOST" == "0.0.0.0" ]]; then
        echo "Mode URL publik aktif; pastikan port $PORT/http diekspos di konfigurasi Pod."
        local pod_id="${RUNPOD_POD_ID:-<POD_ID>}"
        echo "URL API RunPod: https://${pod_id}-${PORT}.proxy.runpod.net/v1"
      fi
      echo "Model alias: $MODEL_ALIAS"
      echo "Log: $LOG_FILE"
      echo "API key tersimpan di $API_KEY_FILE (ambil lewat SSH; nilainya tidak dicetak)."
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      tail -n 80 "$LOG_FILE" >&2 || true
      fail "llama-server berhenti saat startup. Periksa GPU/VRAM dan log di atas."
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done

  tail -n 80 "$LOG_FILE" >&2 || true
  fail "Server belum siap setelah ${READY_TIMEOUT}s. Periksa log atau kurangi CTX_SIZE/QUANT."
}

resolve_context_settings() {
  [[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || fail "PARALLEL harus berupa bilangan bulat positif (nilai: $PARALLEL)."
  [[ "$CTX_PER_SLOT" =~ ^[1-9][0-9]*$ ]] || fail "CTX_PER_SLOT harus berupa bilangan bulat positif (nilai: $CTX_PER_SLOT)."
  if [[ -z "$CTX_SIZE" ]]; then
    CTX_SIZE=$((CTX_PER_SLOT * PARALLEL))
  fi
  [[ "$CTX_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "CTX_SIZE harus berupa bilangan bulat positif (nilai: $CTX_SIZE)."
}

resolve_memory_settings() {
  [[ "$KV_OFFLOAD" == "0" || "$KV_OFFLOAD" == "1" ]] || fail "KV_OFFLOAD harus 0 (RAM sistem) atau 1 (VRAM), nilai: $KV_OFFLOAD."
  [[ "$GPU_LAYERS" =~ ^[0-9]+$ || "$GPU_LAYERS" == "auto" || "$GPU_LAYERS" == "all" ]] || fail "GPU_LAYERS harus berupa angka, auto, atau all (nilai: $GPU_LAYERS)."
}

stop_server() {
  local pid
  pid="$(server_pid || true)"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "llama-server tidak berjalan."
    return
  fi
  if [[ "$(server_command "$pid")" != *"llama-server"* ]]; then
    rm -f "$PID_FILE"
    echo "PID file usang; proses server tidak berjalan."
    return
  fi
  kill "$pid"
  for _ in {1..30}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "llama-server dihentikan."
      return
    fi
    sleep 1
  done
  kill -9 "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "llama-server dihentikan paksa."
}

status_server() {
  local pid
  pid="$(server_pid || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    if [[ "$(server_command "$pid")" != *"llama-server"* ]]; then
      rm -f "$PID_FILE"
      echo "PID file usang; llama-server tidak berjalan."
      return 1
    fi
    echo "Proses berjalan (PID $pid)."
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health"; then
      echo
    else
      echo "Server masih memuat model atau belum sehat. Log: $LOG_FILE"
      return 1
    fi
  else
    echo "llama-server tidak berjalan."
    return 1
  fi
}

setup() {
  resolve_model_settings
  mkdir -p "$WORKSPACE"
  [[ -w "$WORKSPACE" ]] || fail "$WORKSPACE tidak dapat ditulis. Pastikan volume terpasang di path ini."
  check_cuda
  install_system_dependencies
  install_hf_cli
  build_llama_cpp
  download_model
  start_server
}

case "${1:-setup}" in
  setup) setup ;;
  start) resolve_model_settings; start_server ;;
  status) status_server ;;
  stop) stop_server ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac
