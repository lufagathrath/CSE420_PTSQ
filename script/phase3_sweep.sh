#!/bin/bash
#===============================================================================
# PT-Stream-Q Phase 3 Hyperparameter Tuning
#===============================================================================
#
# Phase 3: P-Net parameter sweeps based on Phase 1-2 findings
#   - Phase 3A: P-Net learning rate sweep (7 runs)
#   - Phase 3B: T-Net decay sweep (6 runs)
#   - Phase 3C: Distillation interval sweep (5 runs)
#   Total: 18 runs
#
# Based on Phase 1-2 results (fixed for all Phase 3):
#   - lambda_trace=0.3
#   - t_net_lr=1.0
#   - t_net_kappa=0.5
#
# Usage:
#   chmod +x script/phase3_sweep.sh
#   ./script/phase3_sweep.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s phase3
#   - Monitor progress: tail -f experiments/tuning_phase3*/logs/*.log
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Training settings (fixed for all Phase 3)
SEED=44
TOTAL_STEPS=1500000      # 1.5M steps for tuning
SWITCH_INTERVAL=500000   # 500K steps = 2 environments

# Output organization
BASE_DIR="experiments"
PHASE3A_DIR="${BASE_DIR}/tuning_phase3a"
PHASE3B_DIR="${BASE_DIR}/tuning_phase3b"
PHASE3C_DIR="${BASE_DIR}/tuning_phase3c"

# Fixed parameters from Phase 1-2 (apply to ALL runs)
FIXED_LAMBDA_TRACE=0.3
FIXED_T_NET_LR=1.0
FIXED_T_NET_KAPPA=0.5

#-------------------------------------------------------------------------------
# HYPERPARAMETER SWEEPS
#-------------------------------------------------------------------------------

# Phase 3A: P-Net learning rate sweep
# Fixed: t_net_decay=0.75, distillation_interval=50000
# Sweep: p_net_lr
PHASE3A_T_NET_DECAY=0.75
PHASE3A_DISTILLATION_INTERVAL=50000
P_NET_LRS=(5e-5 5e-4 1e-4 1e-3)

# Phase 3B: T-Net decay sweep
# Fixed: p_net_lr=1e-7, distillation_interval=50000
# Sweep: t_net_decay
PHASE3B_P_NET_LR=1e-7
PHASE3B_DISTILLATION_INTERVAL=50000
T_NET_DECAYS=(0.85 1 0.95)

# Phase 3C: Distillation interval sweep
# Fixed: p_net_lr=1e-7, t_net_decay=0.75
# Sweep: distillation_interval
PHASE3C_P_NET_LR=1e-7
PHASE3C_T_NET_DECAY=0.75
DISTILLATION_INTERVALS=(125000 85000 65000)

#-------------------------------------------------------------------------------
# HELPER FUNCTIONS
#-------------------------------------------------------------------------------

# Run a single experiment with multiple overrides
run_experiment() {
    local phase=$1
    local param_name=$2
    local param_value=$3
    local overrides=$4
    local output_dir=$5

    local exp_name="${param_name}_${param_value}_seed${SEED}"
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
    echo "  Swept parameter: ${param_name}=${param_value}"
    echo "  Overrides: ${overrides}"
    echo "  Output: ${exp_dir}"
    echo "  Log: ${log_file}"
    echo "----------------------------------------"

    # Run training
    python train.py \
        --agent pt_stream_q \
        --seed $SEED \
        --total-steps $TOTAL_STEPS \
        --switch-interval $SWITCH_INTERVAL \
        --override ${overrides} \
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
                local param_value=$(echo "$exp_name" | sed "s/^${param_name}_//" | sed 's/_seed[0-9]*$//')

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
        printf "  %-5s %-25s %s\n" "Rank" "${param_name}" "Metric"
        echo "  --------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read metric value; do
            printf "  %-5s %-25s %.4f\n" "#${rank}" "$value" "$metric"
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

TOTAL_RUNS=$((${#P_NET_LRS[@]} + ${#T_NET_DECAYS[@]} + ${#DISTILLATION_INTERVALS[@]}))

echo "==============================================================================="
echo "PT-Stream-Q Phase 3 Hyperparameter Tuning"
echo "==============================================================================="
echo ""
echo "This will run ${TOTAL_RUNS} experiments across 3 sub-phases:"
echo ""
echo "  Phase 3A - P-Net LR:              ${#P_NET_LRS[@]} runs"
echo "  Phase 3B - T-Net Decay:           ${#T_NET_DECAYS[@]} runs"
echo "  Phase 3C - Distillation Interval: ${#DISTILLATION_INTERVALS[@]} runs"
echo ""
echo "Fixed parameters (from Phase 1-2):"
echo "  lambda_trace=${FIXED_LAMBDA_TRACE}"
echo "  t_net_lr=${FIXED_T_NET_LR}"
echo "  t_net_kappa=${FIXED_T_NET_KAPPA}"
echo ""
echo "Phase 3A Configuration:"
echo "  Fixed: t_net_decay=${PHASE3A_T_NET_DECAY}, distillation_interval=${PHASE3A_DISTILLATION_INTERVAL}"
echo "  Sweep: p_net_lr=${P_NET_LRS[@]}"
echo ""
echo "Phase 3B Configuration:"
echo "  Fixed: p_net_lr=${PHASE3B_P_NET_LR}, distillation_interval=${PHASE3B_DISTILLATION_INTERVAL}"
echo "  Sweep: t_net_decay=${T_NET_DECAYS[@]}"
echo ""
echo "Phase 3C Configuration:"
echo "  Fixed: p_net_lr=${PHASE3C_P_NET_LR}, t_net_decay=${PHASE3C_T_NET_DECAY}"
echo "  Sweep: distillation_interval=${DISTILLATION_INTERVALS[@]}"
echo ""
echo "Training settings:"
echo "  Seed:                             ${SEED}"
echo "  Steps per run:                    ${TOTAL_STEPS}"
echo "  Switch interval:                  ${SWITCH_INTERVAL}"
echo ""
echo "Output directories:"
echo "  ${PHASE3A_DIR}"
echo "  ${PHASE3B_DIR}"
echo "  ${PHASE3C_DIR}"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting Phase 3 sweep at $(date)"
echo ""

#-------------------------------------------------------------------------------
# PHASE 3A: P-NET LEARNING RATE SWEEP
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PHASE 3A: P-Net Learning Rate Sweep"
echo "==============================================================================="
echo ""

PHASE3A_COMPLETED=0
PHASE3A_FAILED=0
START_TIME=$(date +%s)

RUN_NUM=1
TOTAL_3A=${#P_NET_LRS[@]}

for p_net_lr in "${P_NET_LRS[@]}"; do
    overrides="lambda_trace=${FIXED_LAMBDA_TRACE} t_net_lr=${FIXED_T_NET_LR} t_net_kappa=${FIXED_T_NET_KAPPA} t_net_decay=${PHASE3A_T_NET_DECAY} distillation_interval=${PHASE3A_DISTILLATION_INTERVAL} p_net_lr=${p_net_lr}"

    run_experiment "Phase 3A" "p_net_lr" "$p_net_lr" "$overrides" "$PHASE3A_DIR"

    if [ $? -eq 0 ]; then
        PHASE3A_COMPLETED=$((PHASE3A_COMPLETED + 1))
    else
        PHASE3A_FAILED=$((PHASE3A_FAILED + 1))
    fi

    # Progress update
    echo ""
    echo "Phase 3A Progress: ${RUN_NUM}/${TOTAL_3A} runs complete"
    echo ""

    RUN_NUM=$((RUN_NUM + 1))
done

#-------------------------------------------------------------------------------
# PHASE 3B: T-NET DECAY SWEEP
#-------------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "PHASE 3B: T-Net Decay Sweep"
echo "==============================================================================="
echo ""

PHASE3B_COMPLETED=0
PHASE3B_FAILED=0

RUN_NUM=1
TOTAL_3B=${#T_NET_DECAYS[@]}

for t_net_decay in "${T_NET_DECAYS[@]}"; do
    overrides="lambda_trace=${FIXED_LAMBDA_TRACE} t_net_lr=${FIXED_T_NET_LR} t_net_kappa=${FIXED_T_NET_KAPPA} p_net_lr=${PHASE3B_P_NET_LR} distillation_interval=${PHASE3B_DISTILLATION_INTERVAL} t_net_decay=${t_net_decay}"

    run_experiment "Phase 3B" "t_net_decay" "$t_net_decay" "$overrides" "$PHASE3B_DIR"

    if [ $? -eq 0 ]; then
        PHASE3B_COMPLETED=$((PHASE3B_COMPLETED + 1))
    else
        PHASE3B_FAILED=$((PHASE3B_FAILED + 1))
    fi

    # Progress update
    echo ""
    echo "Phase 3B Progress: ${RUN_NUM}/${TOTAL_3B} runs complete"
    echo ""

    RUN_NUM=$((RUN_NUM + 1))
done

#-------------------------------------------------------------------------------
# PHASE 3C: DISTILLATION INTERVAL SWEEP
#-------------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "PHASE 3C: Distillation Interval Sweep"
echo "==============================================================================="
echo ""

PHASE3C_COMPLETED=0
PHASE3C_FAILED=0

RUN_NUM=1
TOTAL_3C=${#DISTILLATION_INTERVALS[@]}

for distillation_interval in "${DISTILLATION_INTERVALS[@]}"; do
    overrides="lambda_trace=${FIXED_LAMBDA_TRACE} t_net_lr=${FIXED_T_NET_LR} t_net_kappa=${FIXED_T_NET_KAPPA} p_net_lr=${PHASE3C_P_NET_LR} t_net_decay=${PHASE3C_T_NET_DECAY} distillation_interval=${distillation_interval}"

    run_experiment "Phase 3C" "distillation_interval" "$distillation_interval" "$overrides" "$PHASE3C_DIR"

    if [ $? -eq 0 ]; then
        PHASE3C_COMPLETED=$((PHASE3C_COMPLETED + 1))
    else
        PHASE3C_FAILED=$((PHASE3C_FAILED + 1))
    fi

    # Progress update
    echo ""
    echo "Phase 3C Progress: ${RUN_NUM}/${TOTAL_3C} runs complete"
    echo ""

    RUN_NUM=$((RUN_NUM + 1))
done

#-------------------------------------------------------------------------------
# FINAL SUMMARY
#-------------------------------------------------------------------------------

END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))

echo ""
echo "==============================================================================="
echo "PHASE 3 COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Phase 3A: ${PHASE3A_COMPLETED} completed, ${PHASE3A_FAILED} failed"
echo "  Phase 3B: ${PHASE3B_COMPLETED} completed, ${PHASE3B_FAILED} failed"
echo "  Phase 3C: ${PHASE3C_COMPLETED} completed, ${PHASE3C_FAILED} failed"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""

