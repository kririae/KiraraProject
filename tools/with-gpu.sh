#!/usr/bin/env bash
# Runs a command while it holds the lock of one GPU, so that GPU jobs never overlap.
# The GPU is CUDA_VISIBLE_DEVICES, or 0. On Unix, the command waits for the lock, exports
# KRR_GPU_LOCK_HELD=$gpu, and holds the lock until it and its children exit.
# On Windows, the command runs without the lock and leaves KRR_GPU_LOCK_HELD unset.
# Usage: tools/with-gpu.sh <command> [<argument>...]
#        tools/with-gpu.sh --who
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <command> [<argument>...] | --who" >&2
    exit 2
fi
gpu=${CUDA_VISIBLE_DEVICES:-0}
# The lock covers one GPU, so it cannot cover a list of them.
if [[ ! $gpu =~ ^[0-9]+$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must name one GPU, not '$gpu'" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=$gpu

case $(uname -s) in
MINGW* | MSYS* | CYGWIN*)
    if [[ $1 == --who ]]; then
        echo "GPU $gpu has no lock on Windows"
        exit 0
    fi
    exec "$@"
    ;;
esac

# The lock file also records its holder.
lock=${XDG_RUNTIME_DIR:-/tmp}/kirara-gpu-$gpu.lock
exec 9>>"$lock"

if [[ $1 == --who ]]; then
    if flock --nonblock 9; then
        echo "GPU $gpu is free"
    else
        echo "GPU $gpu is held by $(cat "$lock")"
    fi
    exit 0
fi

if ! flock --nonblock 9; then
    echo "waiting for GPU $gpu, held by $(cat "$lock")" >&2
    flock 9
fi
printf 'pid %s in %s since %s: %s\n' "$$" "$PWD" "$(date '+%F %T')" "$*" >"$lock"
export KRR_GPU_LOCK_HELD=$gpu
exec "$@"
