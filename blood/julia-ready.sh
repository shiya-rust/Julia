#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
OP="${1:-help}"
shift || true
case "$OP" in
  prepare)
    python3 -m pip install -r tools/requirements-tokenizer.txt
    exec python3 tools/julia_tokenizer.py "$@"
    ;;
  validate)
    exec ./julia.sh validate
    ;;
  status)
    exec ./julia.sh status
    ;;
  train|resume)
    DATASET="${JULIA_DATASET:-data/julia-tokenizer/train.tokens}"
    STEPS="${JULIA_STEPS:-100}"
    SEQ="${JULIA_SEQUENCE_LENGTH:-64}"
    CHECKPOINT="${JULIA_CHECKPOINT:-checkpoints/julia-training.json}"
    MODEL_SIZE="${JULIA_MODEL_SIZE:-10m}"
    mkdir -p "$(dirname "$CHECKPOINT")"
    exec blood run --release -- "$OP" --dataset "$DATASET" --model-size "$MODEL_SIZE" --steps "$STEPS" --sequence-length "$SEQ" --checkpoint "$CHECKPOINT" "$@"
    ;;
  help|--help|-h)
    echo "Usage:"
    echo "  ./julia-ready.sh prepare CORPUS... [--output DIR] [--vocab-size 32768]"
    echo "  ./julia-ready.sh validate | status"
    echo "  JULIA_MODEL_SIZE=300m JULIA_STEPS=1 JULIA_SEQUENCE_LENGTH=16 ./julia-ready.sh train"
    echo "  JULIA_MODEL_SIZE=300m JULIA_STEPS=100 ./julia-ready.sh resume"
    echo "Training is only started by explicitly invoking train or resume."
    ;;
  *)
    echo "Unknown command: $OP" >&2
    exit 2
    ;;
esac
