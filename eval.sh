#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

delay=10
install=true
generation=true
bonuses=true
output_dir=${CORRECTION_OUT:-data/output/correction}
semantic_index=${SEMANTIC_INDEX:-data/processed/semantic.sqlite3}
make_args=()

while (( $# )); do
    case "$1" in
        --no-install) install=false ;;
        --no-generation) generation=false ;;
        --no-bonus) bonuses=false ;;
        --delay)
            if [[ ! ${2:-} =~ ^[0-9]+$ ]]; then
                echo 'Pass a nonnegative number of seconds to --delay.' >&2
                exit 2
            fi
            delay=$2
            shift
            ;;
        -h|--help)
            cat <<'HELP'
Usage: ./eval.sh [--no-install] [--no-generation] [--no-bonus] [--delay SECONDS] [NAME=value ...]

Run the Make correction checks and bonus demos one at a time.
The default pause is 10 seconds between steps. The full run includes Qwen.
Make variables such as MODEL, HF_HOME and CORRECTION_OUT can be set on the command line.
HELP
            exit 0
            ;;
        CORRECTION_OUT=*)
            output_dir=${1#*=}
            make_args+=("$1")
            ;;
        SEMANTIC_INDEX=*)
            semantic_index=${1#*=}
            make_args+=("$1")
            ;;
        *=*) make_args+=("$1") ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            exit 2
            ;;
    esac
    shift
done

api_pid=
cleanup() {
    if [[ -n "$api_pid" ]]; then
        kill -TERM -- "-$api_pid" 2>/dev/null || true
        wait "$api_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

step=0
begin_step() {
    if (( step )); then
        sleep "$delay"
    fi
    step=$((step + 1))
    printf '\n[%d] make %s\n' "$step" "$1"
}

run() {
    local target=$1
    shift
    begin_step "$target"
    make --no-print-directory "$target" "${make_args[@]}" "$@"
}

start_api() {
    local log="$output_dir/api.log" line attempt
    command -v setsid >/dev/null || {
        echo 'The API demo requires setsid.' >&2
        return 1
    }
    mkdir -p -- "$output_dir"
    begin_step serve-local
    : >"$log"
    setsid make --no-print-directory serve-local "${make_args[@]}" PORT=0 >"$log" 2>&1 &
    api_pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        line=$(grep -m 1 '^Serving on http://127\.0\.0\.1:' "$log" || true)
        if [[ "$line" =~ :([0-9]+)$ ]]; then
            api_port=${BASH_REMATCH[1]}
            printf '%s\n' "$line"
            return
        fi
        if ! kill -0 "$api_pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    cat -- "$log" >&2
    echo 'The local API did not start.' >&2
    return 1
}

if "$install"; then
    run install
fi

for target in lint lint-strict test-doctest test-index test-search \
    test-search-docs test-evaluate-docs test-moulinette-docs \
    test-search-code test-evaluate-code test-moulinette-code \
    test-performance test-edge-cases; do
    run "$target"
done

if "$generation"; then
    run test-answer
    run test-answer-docs
fi

if "$bonuses"; then
    if [[ ! -f "$semantic_index" ]]; then
        run test-semantic-index
    else
        printf '\nReusing semantic index: %s\n' "$semantic_index"
    fi
    for target in test-semantic test-hybrid test-incremental test-cache; do
        run "$target"
    done
    start_api
    run test-api-search "PORT=$api_port"
    run test-api-invalid "PORT=$api_port"
    if "$generation"; then
        run test-api-answer "PORT=$api_port"
    fi
fi

printf '\nFinished. Results and logs: %s\n' "$output_dir"
