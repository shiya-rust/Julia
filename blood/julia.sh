#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/julia-$(date +%Y%m%d-%H%M%S).log"

PASS=0
FAIL=0
SKIP=0

green() { printf '\033[32m%s\033[0m\n' "$*"; }
red()   { printf '\033[31m%s\033[0m\n' "$*"; }
yellow(){ printf '\033[33m%s\033[0m\n' "$*"; }

run_check() {
    local label="$1"
    shift

    printf '\n===== %s =====\n' "$label" | tee -a "$LOG"

    if "$@" 2>&1 | tee -a "$LOG"; then
        PASS=$((PASS + 1))
        green "PASS: $label"
    else
        FAIL=$((FAIL + 1))
        red "FAIL: $label"
    fi
}

skip_check() {
    SKIP=$((SKIP + 1))
    yellow "SKIP: $1"
}

show_status() {
    echo
    echo "========== JULIA DEVELOPMENT STATUS =========="
    echo "Project: $ROOT"
    echo

    local files=(
        tensor.blood
        linear.blood
        embedding.blood
        norm.blood
        attention.blood
        feed_forward.blood
        transformer.blood
        autograd.blood
        loss.blood
        optimizer.blood
        tokenizer.blood
        dataset.blood
        checkpoint.blood
        training.blood
    )

    for file in "${files[@]}"; do
        if [[ -f "src/$file" ]]; then
            green "FOUND   src/$file"
        else
            yellow "MISSING src/$file"
        fi
    done

    echo
    echo "Test files:"
    find src -maxdepth 1 -type f -name '*_tests.blood' -printf '  %f\n' | sort

    echo
    echo "=============================================="
}

run_tests() {
    run_check "Complete Blood test suite" blood test --all-errors
}

run_maps() {
    local files=(
        src/tensor.blood
        src/linear.blood
        src/embedding.blood
        src/norm.blood
        src/attention.blood
        src/feed_forward.blood
        src/transformer.blood
        src/autograd.blood
        src/loss.blood
        src/optimizer.blood
        src/tokenizer.blood
        src/dataset.blood
        src/checkpoint.blood
        src/training.blood
    )

    for file in "${files[@]}"; do
        if [[ -f "$file" ]]; then
            run_check "Signature map: $file" blood map --sig --file="$file"
        else
            skip_check "$file not implemented"
        fi
    done
}

run_build() {
    local help
    help="$(blood --help 2>&1 || true)"

    if grep -Eq '(^|[[:space:]])build([[:space:]]|$)' <<< "$help"; then
        run_check "Blood project build" blood build
    else
        skip_check "No confirmed 'blood build' command; inspect blood --help"
    fi
}

run_all() {
    echo "Julia master verification started: $(date -Is)" | tee "$LOG"

    run_build
    run_maps
    run_check "Blood static type check" blood check
    run_tests

    echo
    echo "========== VERIFICATION SUMMARY =========="
    green "Passed: $PASS"
    red "Failed: $FAIL"
    yellow "Skipped: $SKIP"
    echo "Log: $LOG"
    echo "==========================================="

    [[ "$FAIL" -eq 0 ]]
}

case "${1:-help}" in
    test)
        run_tests
        ;;
    build)
        run_build
        ;;
    check)
        show_status
        run_maps
        ;;
    validate)
        run_maps
        run_check "Blood static type check" blood check
        run_tests
        ;;
    status)
        show_status
        ;;
    all)
        run_all
        ;;
    help|--help|-h)
        echo "Julia master controller"
        echo
        echo "Usage: ./julia.sh {status|check|build|test|validate|all}"
        echo
        echo "  status    Show implemented and missing source files"
        echo "  check     Inspect available component signatures"
        echo "  build     Build if supported by the installed Blood CLI"
        echo "  test      Run all Blood tests"
        echo "  validate  Check signatures and run all tests"
        echo "  all       Run the complete available verification sequence"
        ;;
    *)
        red "Unknown command: $1"
        echo "Run ./julia.sh help"
        exit 2
        ;;
esac
