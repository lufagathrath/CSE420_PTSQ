#!/bin/bash
#===============================================================================
# PT-Stream-Q Phase 5 Hyperparameter Tuning
#===============================================================================
#
# Phase 5: Sparse initialization sweep for PT-Stream-Q
#   - Single-parameter sweep: 10 sparsity values
#   - 5 seeds per config for statistical significance
#   - Total: 50 runs
#
# Fixed parameters (from Phase 1-4 tuning):
#   - lambda_trace=0.3
#   - t_net_lr=1.0
#   - t_net_kappa=0.5
#   - p_net_lr=1e-6
#   - t_net_decay=0.95
#   - distillation_interval=65000
#
# Sweep parameter:
#   - sparsity: 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
#
# Expected total runs: 50
#
# Usage:
#   chmod +x script/phase5_sweep.sh
#   ./script/phase5_sweep.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s phase5
#   - Monitor progress: tail -f experiments/tuning_phase5/logs/*.log
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Training settings
SEEDS=(42 43 44 45 46)
TOTAL_STEPS=1500000      # 1.5M steps for tuning
SWITCH_INTERVAL=500000   # 500K steps = 2 environments

# Output organization
BASE_DIR="experiments"
PHASE5_DIR="${BASE_DIR}/tuning_phase5"

# Fixed parameters from Phase 1-4 (apply to ALL runs)
FIXED_LAMBDA_TRACE=0.3
FIXED_T_NET_LR=1.0
FIXED_T_NET_KAPPA=0.5
FIXED_P_NET_LR=1e-6
FIXED_T_NET_DECAY=0.95
FIXED_DISTILLATION_INTERVAL=65000

#-------------------------------------------------------------------------------
# HYPERPARAMETER SWEEP
#-------------------------------------------------------------------------------

# sparsity values
SPARSITY_VALUES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

#-------------------------------------------------------------------------------
# HELPER FUNCTIONS
#-------------------------------------------------------------------------------

# Run a single experiment with multiple overrides
run_experiment() {
    local config_name=$1
    local seed=$2
    local overrides=$3
    local output_dir=$4

    local exp_name="${config_name}_seed${seed}"
    local exp_dir="${output_dir}/${exp_name}"
    local log_dir="${output_dir}/logs"
    local log_file="${log_dir}/${exp_name}.log"

    # Check if experiment already exists (resumability)
    if [ -d "$exp_dir" ] && [ -f "${exp_dir}/metrics/episodes.csv" ]; then
        echo "[SKIP] Phase 5 ${exp_name} (already complete)"
        return 0
    fi

    # Create log directory
    mkdir -p "$log_dir"

    echo "----------------------------------------"
    echo "[START] Phase 5 ${exp_name}"
    echo "  Config: ${config_name}"
    echo "  Seed: ${seed}"
    echo "  Overrides: ${overrides}"
    echo "  Output: ${exp_dir}"
    echo "  Log: ${log_file}"
    echo "----------------------------------------"

    # Run training
    python train.py \
        --agent pt_stream_q \
        --seed $seed \
        --total-steps $TOTAL_STEPS \
        --switch-interval $SWITCH_INTERVAL \
        --override ${overrides} \
        --experiment-dir "$exp_dir" \
        > "$log_file" 2>&1

    local status=$?

    if [ $status -eq 0 ]; then
        echo "[SUCCESS] Phase 5 ${exp_name}"
    else
        echo "[FAILED] Phase 5 ${exp_name} (exit code: $status)"
        echo "          Check log: $log_file"
    fi

    return $status
}

# Print ranked summary aggregated by config (averaging across seeds)
print_phase_summary() {
    local phase_name=$1
    local phase_dir=$2

    echo ""
    echo "==============================================================================="
    echo "${phase_name} SUMMARY"
    echo "==============================================================================="
    echo ""

    # Create temporary file for results
    local tmp_file=$(mktemp)

    # Collect metrics for each config (averaging across seeds)
    declare -A config_metrics
    declare -A config_counts

    for exp_dir in "${phase_dir}"/*; do
        if [ -d "$exp_dir" ] && [ "$(basename "$exp_dir")" != "logs" ]; then
            local episodes_csv="${exp_dir}/metrics/episodes.csv"

            if [ -f "$episodes_csv" ]; then
                # Extract config name (remove _seedNN suffix)
                local exp_name=$(basename "$exp_dir")
                local config=$(echo "$exp_name" | sed 's/_seed[0-9]*$//')

                # Compute metric
                local metric=$(python plotting/compute_metric.py "$episodes_csv" --metric-only 2>/dev/null)

                if [ $? -eq 0 ]; then
                    # Accumulate metrics for averaging
                    if [ -z "${config_metrics[$config]}" ]; then
                        config_metrics[$config]="0"
                        config_counts[$config]="0"
                    fi
                    config_metrics[$config]=$(echo "${config_metrics[$config]} + $metric" | bc -l)
                    config_counts[$config]=$((${config_counts[$config]} + 1))
                else
                    echo "  [ERROR] Failed to compute metric for ${exp_name}"
                fi
            else
                echo "  [MISSING] episodes.csv not found for $(basename "$exp_dir")"
            fi
        fi
    done

    # Compute averages and write to temp file
    for config in "${!config_metrics[@]}"; do
        local total=${config_metrics[$config]}
        local count=${config_counts[$config]}
        local avg=$(echo "scale=6; $total / $count" | bc -l)
        echo "${avg} ${config} (n=${count})" >> "$tmp_file"
    done

    # Sort by metric (descending) and print ranked table
    if [ -s "$tmp_file" ]; then
        echo "Ranked Results (by mean avg_return_100, averaged across seeds):"
        echo ""
        printf "  %-5s %-25s %s\n" "Rank" "Config (sparsity)" "Metric (avg)"
        echo "  -----------------------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read metric config info; do
            printf "  %-5s %-25s %.4f  %s\n" "#${rank}" "$config" "$metric" "$info"
            rank=$((rank + 1))
        done

        echo ""
        echo "-----------------------------------------------------------------------"
        echo "Best configuration:"
        local best_line=$(sort -rn "$tmp_file" | head -1)
        local best_metric=$(echo "$best_line" | awk '{print $1}')
        local best_config=$(echo "$best_line" | awk '{print $2}')
        local best_sparsity=$(echo "$best_config" | sed 's/sparsity//')
        echo ""
        echo "  sparsity=${best_sparsity}"
        echo "  Mean metric: ${best_metric}"
        echo ""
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

NUM_CONFIGS=${#SPARSITY_VALUES[@]}
TOTAL_RUNS=$((NUM_CONFIGS * ${#SEEDS[@]}))

echo "==============================================================================="
echo "PT-Stream-Q Phase 5 Hyperparameter Tuning"
echo "==============================================================================="
echo ""
echo "Phase 5: Sparse initialization sweep"
echo ""
echo "This will run ${TOTAL_RUNS} experiments:"
echo "  ${NUM_CONFIGS} sparsity values × ${#SEEDS[@]} seeds = ${TOTAL_RUNS} runs"
echo ""
echo "Fixed parameters (from Phase 1-4):"
echo "  lambda_trace=${FIXED_LAMBDA_TRACE}"
echo "  t_net_lr=${FIXED_T_NET_LR}"
echo "  t_net_kappa=${FIXED_T_NET_KAPPA}"
echo "  p_net_lr=${FIXED_P_NET_LR}"
echo "  t_net_decay=${FIXED_T_NET_DECAY}"
echo "  distillation_interval=${FIXED_DISTILLATION_INTERVAL}"
echo ""
echo "Sweep parameter:"
echo "  sparsity: ${SPARSITY_VALUES[@]}"
echo ""
echo "Training settings:"
echo "  Seeds:           ${SEEDS[@]}"
echo "  Steps per run:   ${TOTAL_STEPS}"
echo "  Switch interval: ${SWITCH_INTERVAL}"
echo ""
echo "Output directory:"
echo "  ${PHASE5_DIR}"
echo ""
echo "Expected total runs: 50"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting Phase 5 sweep at $(date)"
echo ""

#-------------------------------------------------------------------------------
# PHASE 5: SPARSITY SWEEP
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PHASE 5: Sparsity Sweep"
echo "==============================================================================="
echo ""

PHASE5_COMPLETED=0
PHASE5_FAILED=0
START_TIME=$(date +%s)

RUN_NUM=1

for sparsity in "${SPARSITY_VALUES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        config_name="sparsity${sparsity}"
        overrides="lambda_trace=${FIXED_LAMBDA_TRACE} t_net_lr=${FIXED_T_NET_LR} t_net_kappa=${FIXED_T_NET_KAPPA} p_net_lr=${FIXED_P_NET_LR} t_net_decay=${FIXED_T_NET_DECAY} distillation_interval=${FIXED_DISTILLATION_INTERVAL} sparse_init_sparsity=${sparsity}"

        run_experiment "$config_name" "$seed" "$overrides" "$PHASE5_DIR"

        if [ $? -eq 0 ]; then
            PHASE5_COMPLETED=$((PHASE5_COMPLETED + 1))
        else
            PHASE5_FAILED=$((PHASE5_FAILED + 1))
        fi

        # Progress update
        echo ""
        echo "Phase 5 Progress: ${RUN_NUM}/${TOTAL_RUNS} runs complete"
        echo ""

        RUN_NUM=$((RUN_NUM + 1))
    done
done

#-------------------------------------------------------------------------------
# FINAL SUMMARY
#-------------------------------------------------------------------------------

END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))

echo ""
echo "==============================================================================="
echo "PHASE 5 COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Completed: ${PHASE5_COMPLETED}"
echo "  Failed:    ${PHASE5_FAILED}"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""
