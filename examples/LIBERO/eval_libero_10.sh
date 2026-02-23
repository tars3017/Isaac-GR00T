#!/usr/bin/env bash
# Evaluate both Euclidean and Lie group checkpoints on all 10 LIBERO-10 (long) tasks.
#
# Usage:
#   bash examples/LIBERO/eval_libero_10.sh [--ckpt-base <path>] [--ckpt-lie <path>]
#                                           [--n-episodes <N>] [--n-envs <N>]
#                                           [--n-action-steps <N>] [--max-steps <N>]
#                                           [--port <N>] [--skip-base] [--skip-lie]
#
# Default checkpoint paths match the repo layout:
#   libero_10_ckpt/checkpoint-100000   (Euclidean baseline)
#   libero_10_lie_ckpt/checkpoint-100000  (Lie group SE(3) score matching)
#
# Results are written to:
#   eval_results/libero10_base_<timestamp>.txt
#   eval_results/libero10_lie_<timestamp>.txt

set -euo pipefail

# ── defaults ────────────────────────────────────────────────────────────────
CKPT_BASE="libero_10_ckpt/checkpoint-100000"
CKPT_LIE="libero_10_lie_ckpt/checkpoint-100000"
N_EPISODES=20
N_ENVS=5
N_ACTION_STEPS=8
MAX_EPISODE_STEPS=720
SERVER_PORT=5555
SKIP_BASE=0
SKIP_LIE=0

# ── argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt-base)       CKPT_BASE="$2";        shift 2 ;;
        --ckpt-lie)        CKPT_LIE="$2";         shift 2 ;;
        --n-episodes)      N_EPISODES="$2";        shift 2 ;;
        --n-envs)          N_ENVS="$2";            shift 2 ;;
        --n-action-steps)  N_ACTION_STEPS="$2";    shift 2 ;;
        --max-steps)       MAX_EPISODE_STEPS="$2"; shift 2 ;;
        --port)            SERVER_PORT="$2";        shift 2 ;;
        --skip-base)       SKIP_BASE=1;             shift   ;;
        --skip-lie)        SKIP_LIE=1;              shift   ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── task list (LIBERO-10 long horizon) ───────────────────────────────────────
TASKS=(
    "libero_sim/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"
    "libero_sim/LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket"
    "libero_sim/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
    "libero_sim/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it"
    "libero_sim/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate"
    "libero_sim/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy"
    "libero_sim/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"
    "libero_sim/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket"
    "libero_sim/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove"
    "libero_sim/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it"
)

LIBERO_PYTHON="gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="eval_results"
mkdir -p "$RESULTS_DIR"

# ── helpers ───────────────────────────────────────────────────────────────────
kill_server() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[eval] Stopping server (pid $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        unset SERVER_PID
    fi
}

start_server() {
    local ckpt="$1"
    kill_server
    echo "[eval] Starting server for checkpoint: $ckpt"
    uv run python gr00t/eval/run_gr00t_server.py \
        --model-path "$ckpt" \
        --embodiment-tag LIBERO_PANDA \
        --use-sim-policy-wrapper \
        --port "$SERVER_PORT" &
    SERVER_PID=$!
    # Wait for server to be ready (poll port)
    echo -n "[eval] Waiting for server to come up..."
    for i in $(seq 1 60); do
        sleep 2
        if python3 -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('127.0.0.1', $SERVER_PORT)); s.close()" 2>/dev/null; then
            echo " ready."
            return
        fi
        echo -n "."
    done
    echo ""
    echo "[eval] ERROR: server did not start within 120s" >&2
    kill_server
    exit 1
}

run_task() {
    local task="$1"
    local outfile="$2"
    echo "[eval]   task: $task"
    "$LIBERO_PYTHON" gr00t/eval/rollout_policy.py \
        --n_episodes "$N_EPISODES" \
        --policy_client_host 127.0.0.1 \
        --policy_client_port "$SERVER_PORT" \
        --max_episode_steps "$MAX_EPISODE_STEPS" \
        --env_name "$task" \
        --n_action_steps "$N_ACTION_STEPS" \
        --n_envs "$N_ENVS" \
        2>&1 | tee -a "$outfile"
}

eval_checkpoint() {
    local label="$1"
    local ckpt="$2"
    local outfile="${RESULTS_DIR}/libero10_${label}_${TIMESTAMP}.txt"

    echo "============================================================" | tee "$outfile"
    echo " Checkpoint : $ckpt"                                          | tee -a "$outfile"
    echo " Label      : $label"                                         | tee -a "$outfile"
    echo " Episodes   : $N_EPISODES per task"                           | tee -a "$outfile"
    echo " Started    : $(date)"                                        | tee -a "$outfile"
    echo "============================================================" | tee -a "$outfile"

    start_server "$ckpt"

    local total_success=0
    local total_episodes=0

    for task in "${TASKS[@]}"; do
        echo "" | tee -a "$outfile"
        echo "------------------------------------------------------------" | tee -a "$outfile"
        run_task "$task" "$outfile"

        # Parse "success rate: X.XX" from the last line of rollout output
        local rate
        rate=$(grep -oP "success rate:\s*\K[\d.]+" "$outfile" | tail -1 || echo "0.0")
        local successes
        successes=$(python3 -c "print(round($rate * $N_EPISODES))" 2>/dev/null || echo 0)
        total_success=$(( total_success + successes ))
        total_episodes=$(( total_episodes + N_EPISODES ))

        echo "[eval]   -> success rate: $rate  ($successes / $N_EPISODES)" | tee -a "$outfile"
    done

    kill_server

    local overall
    overall=$(python3 -c "print(f'{$total_success/$total_episodes*100:.1f}%')" 2>/dev/null || echo "N/A")

    echo "" | tee -a "$outfile"
    echo "============================================================" | tee -a "$outfile"
    echo " SUMMARY [$label]" | tee -a "$outfile"
    echo "   Total: $total_success / $total_episodes  ($overall)" | tee -a "$outfile"
    echo " Finished : $(date)" | tee -a "$outfile"
    echo "============================================================" | tee -a "$outfile"
    echo "[eval] Results written to $outfile"
}

# ── cleanup on exit ───────────────────────────────────────────────────────────
trap kill_server EXIT INT TERM

# ── run evaluations ───────────────────────────────────────────────────────────
if [[ $SKIP_BASE -eq 0 ]]; then
    eval_checkpoint "base" "$CKPT_BASE"
fi

if [[ $SKIP_LIE -eq 0 ]]; then
    eval_checkpoint "lie" "$CKPT_LIE"
fi

# ── final comparison ──────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo " FINAL COMPARISON"
echo "============================================================"
BASE_FILE=$(ls -t "${RESULTS_DIR}"/libero10_base_*.txt 2>/dev/null | head -1 || true)
LIE_FILE=$(ls  -t "${RESULTS_DIR}"/libero10_lie_*.txt  2>/dev/null | head -1 || true)
[[ -f "$BASE_FILE" ]] && grep "Total:" "$BASE_FILE" | tail -1 | sed 's/^/  base: /'
[[ -f "$LIE_FILE"  ]] && grep "Total:" "$LIE_FILE"  | tail -1 | sed 's/^/  lie:  /'
echo "============================================================"
