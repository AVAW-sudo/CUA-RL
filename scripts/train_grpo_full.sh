#!/usr/bin/env bash
set -euo pipefail

# AIS entry for the 128-task main run. Pass --plan to inspect the budget on CPU.
if (( $# > 1 )) || [[ $# == 1 && $1 != --plan ]]; then
    echo "Usage: bash ${BASH_SOURCE[0]} [--plan]" >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUA_RL_TOTAL_DESKTOPS=16 CUA_RL_RANK0_DESKTOPS=0 WANDB_MODE=online

exec bash "$project/AIS_ENTRY.txt" grpo --backend verl \
    --reviewed "$project/configs/dataset-screen/reviewed-128-20261202.jsonl" \
    --run-dir "${CUA_VERL_RUN_DIR:-$project/runs/ais/verl-grpo-128-main}" "$@"
