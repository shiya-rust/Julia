#!/usr/bin/env bash
# Julia Blood completion planner.
# Safe by design: never overwrites src/*.blood and never claims to implement
# modules. It creates reviewable specifications under scaffold/ only.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/src"
SCAFFOLD="$ROOT/scaffold"
CONTROLLER="$ROOT/julia.sh"

GREEN='\033[32m'; YELLOW='\033[33m'; RED='\033[31m'; RESET='\033[0m'
ok()   { printf "${GREEN}OK${RESET} %s\n" "$*"; }
warn() { printf "${YELLOW}WAIT${RESET} %s\n" "$*"; }
fail() { printf "${RED}FAIL${RESET} %s\n" "$*" >&2; }

# Ordered by implementation dependency, not just file name.
STAGES=(
  "attention|Causal multi-head self-attention|tensor, linear|Q/K/V projections; scaled dot-product; causal mask; output projection; shape and future-token isolation tests"
  "feed_forward|Feed-forward network|tensor, linear|hidden-to-intermediate projection; documented activation; intermediate-to-hidden projection; shape and numerical tests"
  "transformer|Transformer block and model forward path|attention, feed_forward, norm, embedding|residual paths; documented pre/post-norm ordering; positional strategy; final norm and tied LM head; small-config forward tests"
  "autograd|Automatic differentiation|tensor|gradient representation; graph lifetime; backward rules for every trainable operation; finite-difference gradient checks"
  "loss|Language-model loss|tensor, autograd|stable log-sum-exp cross entropy; ignore/padding policy; batch and sequence reduction tests"
  "optimizer|Optimizer and schedule|tensor, autograd|AdamW moments; bias correction; decoupled weight decay; gradient clipping; schedule tests"
  "tokenizer|Tokenizer runtime|none|versioned vocabulary/merges format; encode/decode; unknown token and round-trip tests; compatibility fixtures"
  "dataset|Dataset and batching|tokenizer, tensor|streaming text records; deterministic train/validation split; sequence packing; next-token targets; bounded-memory batch tests"
  "checkpoint|Checkpoint persistence|model, optimizer, tokenizer|versioned metadata; model and optimizer state; tokenizer identity; atomic write; corruption and round-trip tests"
  "training|End-to-end training|transformer, loss, optimizer, dataset, checkpoint|small-model training loop; finite loss/gradients; weights change; loss decreases on tiny fixed corpus; resume equivalence"
)

usage() {
  cat <<'USAGE'
Julia Blood completion planner

Usage:
  ./complete_julia.sh status
  ./complete_julia.sh plan
  ./complete_julia.sh scaffold
  ./complete_julia.sh verify

Commands:
  status    Show source and specification status.
  plan      Print dependency order and acceptance criteria.
  scaffold  Create missing module specifications under scaffold/ only.
  verify    Run julia.sh validate and stop on failure.

This script does NOT generate unverified Blood implementations. It never
overwrites existing source files. Implement each specification, add tests,
then run verify before proceeding to the next stage.
USAGE
}

status() {
  printf 'Julia Blood completion status\n\n'
  for item in "${STAGES[@]}"; do
    IFS='|' read -r name title deps criteria <<< "$item"
    if [[ -f "$SRC/$name.blood" ]]; then
      ok "src/$name.blood exists (implementation still requires tests)"
    else
      warn "src/$name.blood missing"
    fi
    if [[ -f "$SCAFFOLD/$name.md" ]]; then
      ok "scaffold/$name.md exists"
    fi
  done
}

plan() {
  local n=0
  for item in "${STAGES[@]}"; do
    IFS='|' read -r name title deps criteria <<< "$item"
    n=$((n + 1))
    printf '\n%02d. %s (%s)\n' "$n" "$title" "$name"
    printf '    Dependencies: %s\n    Acceptance: %s\n' "$deps" "$criteria"
  done
}

scaffold() {
  mkdir -p "$SCAFFOLD"
  for item in "${STAGES[@]}"; do
    IFS='|' read -r name title deps criteria <<< "$item"
    local target="$SCAFFOLD/$name.md"
    if [[ -e "$target" ]]; then
      warn "Preserving existing $target"
      continue
    fi
    {
      printf '%s\n' "# $title" ""
      printf '%s\n' '**Target source:** `src/'"$name"`.blood`  ' "**Dependencies:** $deps" ""
      printf '%s\n' "## Required behavior" "" "$criteria" ""
      printf '%s\n' "## Implementation rules" ""
      printf '%s\n' '- Read the current public signatures of dependency modules before coding.'
      printf '%s\n' '- Preserve existing source files; do not replace a working module wholesale.'
      printf '%s\n' '- Keep tensor dimensions explicit and reject invalid shapes.'
      printf '%s\n' '- Return `Option` or the module declared error type for invalid inputs; do not silently continue.'
      printf '%s\n' '- Add focused tests in `src/'"${name}"'_tests.blood`.'
      printf '%s\n' '- Test boundary cases, shape errors, numerical stability, and deterministic behavior where applicable.'
      printf '%s\n' '- Do not claim training readiness from signature-map success alone.' ""
      printf '%s\n' "## Completion gate" "" '1. Implement the source module.' '2. Add and run its focused tests.' '3. Run `./julia.sh validate`.' '4. Review numerical correctness and resource use before moving to the next stage.' ""
      printf '%s\n' "## Status" "" "Not implemented by this specification. Update this document only after the code and tests pass."
    } > "$target"
    ok "Created $target"
  done
}

verify() {
  if [[ ! -x "$CONTROLLER" ]]; then
    fail "Missing executable controller: $CONTROLLER"
    exit 2
  fi
  "$CONTROLLER" validate
}

case "${1:-help}" in
  status) status ;;
  plan) plan ;;
  scaffold) scaffold ;;
  verify) verify ;;
  help|-h|--help) usage ;;
  *) fail "Unknown command: $1"; usage; exit 2 ;;
esac
