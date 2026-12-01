#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <ssh-host> <ssh-port> [ssh-key]" >&2
  echo "Contoh: $0 69.30.85.23 22068 ~/.ssh/id_ed25519" >&2
  exit 2
fi

SSH_HOST="$1"
SSH_PORT="$2"
SSH_KEY="${3:-$HOME/.ssh/id_ed25519}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

[[ -r "$SSH_KEY" ]] || { echo "SSH key tidak bisa dibaca: $SSH_KEY" >&2; exit 1; }

scp -i "$SSH_KEY" \
  -o BatchMode=yes \
  -o StrictHostKeyChecking=accept-new \
  -P "$SSH_PORT" \
  "$SCRIPT_DIR/setup_runpod_gguf.sh" \
  "root@$SSH_HOST:/workspace/setup_runpod_gguf.sh"

echo "Setup script copied ke /workspace/setup_runpod_gguf.sh"
echo "In the Pod terminal, run: chmod +x /workspace/setup_runpod_gguf.sh && /workspace/setup_runpod_gguf.sh setup"
