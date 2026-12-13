#!/usr/bin/env bash
# Run BioMiner commands with temporary files and download caches on its data disk.
set -euo pipefail

data_mount="${BIOMINER_DATA_MOUNT:-/srv/biominer-data}"
if ! mountpoint -q -- "$data_mount"; then
    echo "BioMiner data filesystem is not mounted: $data_mount" >&2
    exit 1
fi
if [[ "$(findmnt -n -o FSTYPE --mountpoint "$data_mount")" != ext4 ]]; then
    echo "BioMiner data filesystem must use ext4: $data_mount" >&2
    exit 1
fi
if [[ "$(findmnt -n -o LABEL --mountpoint "$data_mount")" != biominer-data ]]; then
    echo "Expected the filesystem labeled biominer-data: $data_mount" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo "Usage: scripts/with_data_storage.sh COMMAND [ARGS...]" >&2
    exit 2
fi

export TMPDIR="$data_mount/tmp"
export XDG_CACHE_HOME="$data_mount/cache"
export XDG_STATE_HOME="$data_mount/state"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_STATE_HOME"
exec "$@"
