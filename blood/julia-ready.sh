#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
case "${1:-help}" in
  prepare)
    shift
    python3 -m pip install -r tools/requirements-tokenizer.txt
    exec python3 tools/julia_tokenizer.py "$@"
    ;;
  validate)
    exec ./julia.sh validate
    ;;
  status)
    exec ./julia.sh status
    ;;
  help|--help|-h)
    echo "Usage: ./julia-ready.sh {prepare CORPUS... [--output DIR] [--vocab-size 32768]|validate|status}"
    echo "Training remains manual and disabled until the Blood runner is verified."
    ;;
  *)
    echo "Unknown command: $1" >&2
    exit 2
    ;;
esac
