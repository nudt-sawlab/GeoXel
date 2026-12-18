#!/usr/bin/env bash
# Example: CHECKPOINT=/path/to/checkpoints.pth bash scripts/run_airzoo_real.sh
# SEQUENCES=all processes all site/date recordings, sequentially on one GPU.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${AIRZOO_REAL_ROOT:-$PROJECT_ROOT/datasets/airzoo_real}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/ckpt/checkpoints.pth}"
SEQUENCES="${SEQUENCES:-biandian/06-08}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/airzoo_real_$(date +%Y%m%d_%H%M%S)}"

if [[ "$SEQUENCES" == "all" ]]; then
  SEQUENCES="$({ "$PYTHON_BIN" "$PROJECT_ROOT/scripts/run_airzoo_real.py" --data-root "$DATA_ROOT" --list-sequences; })"
fi
SEQUENCES="${SEQUENCES//,/ }"
readarray -t sequence_list < <(printf '%s\n' "$SEQUENCES" | tr ' ' '\n')
for sequence in "${sequence_list[@]}"; do
  [[ -n "$sequence" ]] || continue
  args=(
    --data-root "$DATA_ROOT" --sequence "$sequence" --checkpoint "$CHECKPOINT"
    --output "$OUTPUT_ROOT/${sequence//\//__}" --device "${DEVICE:-cuda:0}"
    --start-frame "${START_FRAME:-0}" --stride "${STRIDE:-1}" --num-frames "${NUM_FRAMES:-200}"
    --segment-length "${SEGMENT_LENGTH:-32}" --overlap "${OVERLAP:-8}"
    --anchor-stride "${ANCHOR_STRIDE:-1}" --ttt-steps "${TTT_STEPS:-15}"
    --ttt-lr "${TTT_LR:-1e-4}" --ttt-layers "${TTT_LAYERS:-17,23}"
    --roma-variant "${ROMA_VARIANT:-full}" --seed "${SEED:-0}"
  )
  [[ -z "${DOM_TIF:-}" ]] || args+=(--dom "$DOM_TIF")
  [[ -z "${DEM_TIF:-}" ]] || args+=(--dem "$DEM_TIF")
  [[ -z "${ROAD_MASK_TIF:-}" ]] || args+=(--road-mask "$ROAD_MASK_TIF")
  [[ "${SAVE_MATCHES:-0}" != "1" ]] || args+=(--save-matches)
  [[ "${DRY_RUN:-0}" != "1" ]] || args+=(--dry-run)
  "$PYTHON_BIN" -u "$PROJECT_ROOT/scripts/run_airzoo_real.py" "${args[@]}" "$@"
done
