#!/usr/bin/env bash
set -euo pipefail
export WORK_ROOT="${WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export SEARCH_ROOT="${SEARCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export SEARCH_UPSTREAM="$SEARCH_ROOT/vendor/Search-R1-route-a1"
export SEARCH_DATA="$WORK_ROOT/shared/datasets/search_r1"
export XDG_CACHE_HOME="$WORK_ROOT/shared/cache/search_r1"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export WANDB_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_MODE=offline
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$WORK_ROOT/shared/tmp/search_r1"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export RAY_TMPDIR="$TMPDIR/ray"
export PYTHONNOUSERSITE=1
export MKL_THREADING_LAYER=GNU
export PYTHONPATH="$SEARCH_UPSTREAM:$SEARCH_ROOT/scripts:${PYTHONPATH:-}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
mkdir -p "$SEARCH_DATA" "$XDG_CACHE_HOME" "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR" "$RAY_TMPDIR"
