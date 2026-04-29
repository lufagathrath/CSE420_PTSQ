#!/bin/bash
#===============================================================================
# PT-Stream-Q Phase 1 Hyperparameter Tuning
#===============================================================================
#
# Phase 1: Single-parameter sweeps to identify optimal ranges
#   - Phase 1A: Lambda trace sweep (5 runs)
#   - Phase 1B: T-Net learning rate sweep (5 runs)
#   - Phase 1C: T-Net kappa sweep (5 runs)
#   Total: 15 runs
#
# Usage:
#   chmod +x script/phase1_sweep.sh
#   ./script/phase1_sweep.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s phase1
#   - Monitor progress: tail -f experiments/tuning_phase1*/logs/*.log
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Training settings (fixed for all Phase 1)
SEED=44
TOTAL_STEPS=1500000      # 1.5M steps for tuning
SWITCH_INTERVAL=500000   # 500K steps = 2 environments

# Output organization
BASE_DIR="experiments"
PHASE1A_DIR="${BASE_DIR}/tuning_phase1a"
PHASE1B_DIR="${BASE_DIR}/tuning_phase1b"
PHASE1C_DIR="${BASE_DIR}/tuning_phase1c"

#-------------------------------------------------------------------------------
# HYPERPARAMETER SWEEPS
#-------------------------------------------------------------------------------

# Phase 1A: Lambda trace sweep
LAMBDA_TRACES=(0.0 0.1 0.2 0.3 0.4 0.5 0.7 0.8)


# Phase 1B: T-Net learning rate sweep
T_NET_LRS=(0.25 0.5 1.0 1.5 2.0)


# Phase 1C: T-Net kappa sweep
T_NET_KAPPAS=(0.1 0.5 0.75 1.0 1.25 1.5 2.0)

#-------------------------------------------------------------------------------
# HELPER FUNCTIONS
#-------------------------------------------------------------------------------

# Run a single experiment
run_experiment() {
    local phase=$1
    local param_name=$2
    local param_value=$3
    local output_dir=$4

    local exp_name="${param_name}_${param_value}"
    local exp_dir="${output_dir}/${exp_name}"
    local log_dir="${output_dir}/logs"
    local log_file="${log_dir}/${exp_name}.log"

    # Check if experiment already exists (resumability)
    if [ -d "$exp_dir" ]; then
        echo "[SKIP] ${phase} ${exp_name} (already exists)"
        return 0
    fi

    # Create log directory
    mkdir -p "$log_dir"

    echo "----------------------------------------"
    echo "[START] ${phase} ${exp_name}"
    echo "  Parameter: ${param_name}=${param_value}"
    echo "  Output: ${exp_dir}"
    echo "  Log: ${log_file}"
    echo "----------------------------------------"

    # Run training
    python train.py \
        --agent pt_stream_q \
        --seed $SEED \
        --total-steps $TOTAL_STEPS \
        --switch-interval $SWITCH_INTERVAL \
        --override ${param_name}=${param_value} \
        --experiment-dir "$exp_dir" \
        > "$log_file" 2>&1

    local status=$?

    if [ $status -eq 0 ]; then
        echo "[SUCCESS] ${phase} ${exp_name}"
    else
        echo "[FAILED] ${phase} ${exp_name} (exit code: $status)"
        echo "          Check log: $log_file"
    fi

    return $status
}

# Print ranked summary for a phase
print_phase_summary() {
    local phase_name=$1
    local phase_dir=$2
    local param_name=$3

    echo ""
    echo "==============================================================================="
    echo "${phase_name} SUMMARY"
    echo "==============================================================================="
    echo ""

    # Create temporary file for results
    local tmp_file=$(mktemp)

    # Collect metrics for each run
    for exp_dir in "${phase_dir}"/*; do
        if [ -d "$exp_dir" ] && [ "$(basename "$exp_dir")" != "logs" ]; then
            local episodes_csv="${exp_dir}/metrics/episodes.csv"

            if [ -f "$episodes_csv" ]; then
                # Extract parameter value from directory name
                local exp_name=$(basename "$exp_dir")
                local param_value=$(echo "$exp_name" | sed "s/^${param_name}_//")

                # Compute metric
                local metric=$(python plotting/compute_metric.py "$episodes_csv" --metric-only 2>/dev/null)

                if [ $? -eq 0 ]; then
                    echo "${metric} ${param_value}" >> "$tmp_file"
                else
                    echo "  [ERROR] Failed to compute metric for ${exp_name}"
                fi
            else
                echo "  [MISSING] episodes.csv not found for $(basename "$exp_dir")"
            fi
        fi
    done

    # Sort by metric (descending) and print ranked table
    if [ -s "$tmp_file" ]; then
        echo "Ranked Results (by mean avg_return_100):"
        echo ""
        printf "  %-5s %-15s %s\n" "Rank" "${param_name}" "Metric"
        echo "  --------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read metric value; do
            printf "  %-5s %-15s %.4f\n" "#${rank}" "$value" "$metric"
            rank=$((rank + 1))
        done
    else
        echo "  No valid results found."
    fi

    # Clean up
    rm -f "$tmp_file"

    echo ""
}

#-------------------------------------------------------------------------------
# CONFIRMATION
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PT-Stream-Q Phase 1 Hyperparameter Tuning"
echo "==============================================================================="
echo ""
echo "This will run 15 experiments across 3 single-parameter sweeps:"
echo ""
echo "  Phase 1A - Lambda trace:     ${#LAMBDA_TRACES[@]} runs"
echo "  Phase 1B - T-Net LR:          ${#T_NET_LRS[@]} runs"
echo "  Phase 1C - T-Net Kappa:       ${#T_NET_KAPPAS[@]} runs"
echo ""
echo "Configuration:"
echo "  Seed:                         ${SEED}"
echo "  Steps per run:                ${TOTAL_STEPS}"
echo "  Switch interval:              ${SWITCH_INTERVAL}"
echo ""
echo "Output directories:"
echo "  ${PHASE1A_DIR}"
echo "  ${PHASE1B_DIR}"
echo "  ${PHASE1C_DIR}"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting Phase 1 sweep at $(date)"
echo ""

#-------------------------------------------------------------------------------
# PHASE 1A: LAMBDA TRACE SWEEP
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PHASE 1A: Lambda Trace Sweep"
echo "==============================================================================="
echo ""

PHASE1A_COMPLETED=0
PHASE1A_FAILED=0
START_TIME=$(date +%s)

for lambda in "${LAMBDA_TRACES[@]}"; do
    run_experiment "Phase 1A" "lambda_trace" "$lambda" "$PHASE1A_DIR"

    if [ $? -eq 0 ]; then
        PHASE1A_COMPLETED=$((PHASE1A_COMPLETED + 1))
    else
        PHASE1A_FAILED=$((PHASE1A_FAILED + 1))
    fi

    # Progress update
    DONE=$((PHASE1A_COMPLETED + PHASE1A_FAILED))
    echo ""
    echo "Phase 1A Progress: ${DONE}/${#LAMBDA_TRACES[@]}"
    echo ""
done

#-------------------------------------------------------------------------------
# PHASE 1B: T-NET LEARNING RATE SWEEP
#-------------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "PHASE 1B: T-Net Learning Rate Sweep"
echo "==============================================================================="
echo ""

PHASE1B_COMPLETED=0
PHASE1B_FAILED=0

for lr in "${T_NET_LRS[@]}"; do
    run_experiment "Phase 1B" "t_net_lr" "$lr" "$PHASE1B_DIR"

    if [ $? -eq 0 ]; then
        PHASE1B_COMPLETED=$((PHASE1B_COMPLETED + 1))
    else
        PHASE1B_FAILED=$((PHASE1B_FAILED + 1))
    fi

    # Progress update
    DONE=$((PHASE1B_COMPLETED + PHASE1B_FAILED))
    echo ""
    echo "Phase 1B Progress: ${DONE}/${#T_NET_LRS[@]}"
    echo ""
done

#-------------------------------------------------------------------------------
# PHASE 1C: T-NET KAPPA SWEEP
#-------------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "PHASE 1C: T-Net Kappa Sweep"
echo "==============================================================================="
echo ""

PHASE1C_COMPLETED=0
PHASE1C_FAILED=0

for kappa in "${T_NET_KAPPAS[@]}"; do
    run_experiment "Phase 1C" "t_net_kappa" "$kappa" "$PHASE1C_DIR"

    if [ $? -eq 0 ]; then
        PHASE1C_COMPLETED=$((PHASE1C_COMPLETED + 1))
    else
        PHASE1C_FAILED=$((PHASE1C_FAILED + 1))
    fi

    # Progress update
    DONE=$((PHASE1C_COMPLETED + PHASE1C_FAILED))
    echo ""
    echo "Phase 1C Progress: ${DONE}/${#T_NET_KAPPAS[@]}"
    echo ""
done

#-------------------------------------------------------------------------------
# FINAL SUMMARY
#-------------------------------------------------------------------------------

END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))

echo ""
echo "==============================================================================="
echo "PHASE 1 COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Phase 1A: ${PHASE1A_COMPLETED} completed, ${PHASE1A_FAILED} failed"
echo "  Phase 1B: ${PHASE1B_COMPLETED} completed, ${PHASE1B_FAILED} failed"
echo "  Phase 1C: ${PHASE1C_COMPLETED} completed, ${PHASE1C_FAILED} failed"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""


