#!/usr/bin/env bash
set -euo pipefail

# Both profiles use the frozen 128-task pool. Each smoke gets a fresh run directory.
smoke=0
for arg in "$@"; do
    case "$arg" in
        --smoke) smoke=1 ;;
        --plan) ;;
        *) echo "Usage: bash ${BASH_SOURCE[0]} [--smoke] [--plan]" >&2; exit 2 ;;
    esac
done
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUA_RL_TOTAL_DESKTOPS=16 CUA_RL_RANK0_DESKTOPS=0 WANDB_MODE=online
if (( smoke )); then
    unset CUA_VERL_RUN_DIR
else
    export CUA_VERL_RUN_DIR="${CUA_VERL_RUN_DIR:-$project/runs/ais/verl-grpo-scalecua-128-main}"
fi

exec bash "$project/AIS_ENTRY.txt" grpo --backend verl \
    --reviewed "$project/configs/dataset-screen/reviewed-128-20261202.jsonl" \
    "$@"
