#!/usr/bin/env bash
# Julia pre-training readiness audit.
# This script NEVER starts model training. It validates the code and reports
# which of the five agreed pre-training milestones still need implementation.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/src"
TESTS="$SRC"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pretrain-readiness-$(date +%Y%m%d-%H%M%S).log"

PASS=0
BLOCKED=0

pass() {
    PASS=$((PASS + 1))
    printf '\033[32mPASS\033[0m  %s\n' "$1" | tee -a "$LOG"
}

blocked() {
    BLOCKED=$((BLOCKED + 1))
    printf '\033[33mTODO\033[0m  %s\n' "$1" | tee -a "$LOG"
}

has_test_pattern() {
    local pattern="$1"
    grep -R -Eiq --include='*_tests.blood' "$pattern" "$TESTS"
}

printf 'Julia pre-training readiness audit: %s\n' "$(date -Is)" | tee "$LOG"
printf 'Project: %s\n\n' "$ROOT" | tee -a "$LOG"

# 1. Learning dynamics: require a real multi-step loss-trend test, then run it.
printf '%s\n' '===== 1/5 Learning dynamics =====' | tee -a "$LOG"
if has_test_pattern '100u64|steps[[:space:]]*=[[:space:]]*100' &&
   has_test_pattern 'initial_loss|first_loss' &&
   has_test_pattern 'final_loss|last_loss' &&
   has_test_pattern 'final_loss[[:space:]]*<[[:space:]]*initial_loss|last_loss[[:space:]]*<[[:space:]]*first_loss'; then
    if (cd "$ROOT" && ./julia.sh validate) 2>&1 | tee -a "$LOG" &&
       ! grep -q '^FAIL:' "$LOG"; then
        pass '100-step learning test is present and validation passes'
    else
        blocked 'learning test exists, but project validation reported a failure'
    fi
else
    blocked 'add and pass a 100-step tiny-model test that proves loss decreases'
    printf '%s\n' 'Running current baseline validation anyway...' | tee -a "$LOG"
    if ! (cd "$ROOT" && ./julia.sh validate) 2>&1 | tee -a "$LOG" ||
       grep -q '^FAIL:' "$LOG"; then
        blocked 'current Blood validation also failed'
    fi
fi

# 2. Checkpoint resume: require an equivalence test, not merely a save/load test.
printf '\n%s\n' '===== 2/5 Deterministic checkpoint resume =====' | tee -a "$LOG"
if has_test_pattern 'uninterrupted.*resume|resume.*uninterrupted|resumed.*match|match.*resumed'; then
    pass 'deterministic resume-equivalence test is present'
else
    blocked 'add a test comparing resumed training with uninterrupted training'
fi

# 3. Tokenizer/model vocabulary agreement.
printf '\n%s\n' '===== 3/5 Tokenizer vocabulary =====' | tee -a "$LOG"
TOKENIZER="$SRC/tokenizer.blood"
CONFIG="$SRC/config.blood"
BYTE_VOCAB=''
MODEL_VOCAB=''
if [[ -f "$TOKENIZER" && -f "$CONFIG" ]]; then
    BYTE_VOCAB="$(awk '/BYTE_VOCABULARY_SIZE:/ { gsub(/[^0-9]/, "", $0); print; exit }' "$TOKENIZER")"
    MODEL_VOCAB="$(awk '/vocab_size:/ { gsub(/[^0-9]/, "", $0); print; exit }' "$CONFIG")"
fi
if [[ -n "$BYTE_VOCAB" && -n "$MODEL_VOCAB" && "$BYTE_VOCAB" == "$MODEL_VOCAB" ]]; then
    pass "tokenizer and default model vocabularies agree ($BYTE_VOCAB)"
else
    blocked "tokenizer/model vocabulary mismatch (tokenizer=${BYTE_VOCAB:-unknown}, model=${MODEL_VOCAB:-unknown}); implement a compatible vocabulary/config"
fi

# 4. Dataset pipeline tests.
printf '\n%s\n' '===== 4/5 Dataset pipeline =====' | tee -a "$LOG"
if has_test_pattern 'dataset\.batch' && has_test_pattern 'load_dataset|dataset\.new'; then
    pass 'dataset construction/loading and batch extraction tests are present'
else
    blocked 'add tests for token validation, next-token batches, boundaries, and corpus loading'
fi

# 5. A deliberate training entry point with safe checkpointing.
printf '\n%s\n' '===== 5/5 Training runner =====' | tee -a "$LOG"
if [[ -f "$ROOT/train.sh" ]] || grep -R -Eq 'training\.fit|save_training' "$SRC/main.blood"; then
    pass 'a training entry point is present'
else
    blocked 'add a training runner with config/data arguments, periodic checkpoints, logging, and restart support'
fi

printf '\n===== SUMMARY =====\n' | tee -a "$LOG"
printf 'Passed: %s\nStill needed: %s\nLog: %s\n' "$PASS" "$BLOCKED" "$LOG" | tee -a "$LOG"

if [[ "$BLOCKED" -eq 0 ]]; then
    printf '\nAll five readiness gates are satisfied. This script did not start training.\n' | tee -a "$LOG"
    exit 0
fi

printf '\nJulia is NOT cleared for full training yet. Resolve the TODO gates above.\n' | tee -a "$LOG"
exit 1
