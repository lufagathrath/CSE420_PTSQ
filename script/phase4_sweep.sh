#!/bin/bash
#===============================================================================
# PT-Stream-Q Phase 4 Hyperparameter Tuning
#===============================================================================
#
# Phase 4: Interaction testing for t_net_decay × distillation_interval
#   - 2D grid sweep: 4 decay values × 3 interval values = 12 configs
#   - 3 seeds per config for statistical significance
#   - Total: 36 runs
#
# Fixed parameters (from Phase 1-3):
#   - lambda_trace=0.3
#   - t_net_lr=1.0
#   - t_net_kappa=0.5
#   - p_net_lr=1e-6
#
# Sweep parameters:
#   - t_net_decay: 0.85, 0.9, 0.95, 1.0
#   - distillation_interval: 65000, 75000, 85000
#
# Usage:
#   chmod +x script/phase4_sweep.sh
#   ./script/phase4_sweep.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s phase4
#   - Monitor progress: tail -f experiments/tuning_phase4/logs/*.log
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Training settings
SEEDS=(45 46)
TOTAL_STEPS=1500000      # 1.5M steps for tuning
SWITCH_INTERVAL=500000   # 500K steps = 2 environments

# Output organization
BASE_DIR="experiments"
PHASE4_DIR="${BASE_DIR}/tuning_phase4"

# Fixed parameters from Phase 1-3 (apply to ALL runs)
FIXED_LAMBDA_TRACE=0.3
FIXED_T_NET_LR=1.0
FIXED_T_NET_KAPPA=0.5
FIXED_P_NET_LR=1e-6

#-------------------------------------------------------------------------------
# HYPERPARAMETER SWEEPS (2D GRID)
#-------------------------------------------------------------------------------

# t_net_decay values
T_NET_DECAYS=(0.85 0.9 0.95 1.0)

# distillation_interval values
DISTILLATION_INTERVALS=(65000 75000 85000)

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
        echo "[SKIP] Phase 4 ${exp_name} (already complete)"
        return 0
    fi

    # Create log directory
    mkdir -p "$log_dir"

    echo "----------------------------------------"
    echo "[START] Phase 4 ${exp_name}"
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
        echo "[SUCCESS] Phase 4 ${exp_name}"
    else
        echo "[FAILED] Phase 4 ${exp_name} (exit code: $status)"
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
        printf "  %-5s %-35s %s\n" "Rank" "Config (decay_interval)" "Metric (avg)"
        echo "  -----------------------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read metric config info; do
            printf "  %-5s %-35s %.4f  %s\n" "#${rank}" "$config" "$metric" "$info"
            rank=$((rank + 1))
        done

        echo ""
        echo "-----------------------------------------------------------------------"
        echo "Best configuration:"
        local best_line=$(sort -rn "$tmp_file" | head -1)
        local best_metric=$(echo "$best_line" | awk '{print $1}')
        local best_config=$(echo "$best_line" | awk '{print $2}')
        local best_decay=$(echo "$best_config" | sed 's/decay\([^_]*\)_interval.*/\1/')
        local best_interval=$(echo "$best_config" | sed 's/.*_interval//')
        echo ""
        echo "  t_net_decay=${best_decay}"
        echo "  distillation_interval=${best_interval}"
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

NUM_CONFIGS=$((${#T_NET_DECAYS[@]} * ${#DISTILLATION_INTERVALS[@]}))
TOTAL_RUNS=$((NUM_CONFIGS * ${#SEEDS[@]}))

echo "==============================================================================="
echo "PT-Stream-Q Phase 4 Hyperparameter Tuning"
echo "==============================================================================="
echo ""
echo "Phase 4: t_net_decay × distillation_interval interaction testing"
echo ""
echo "This will run ${TOTAL_RUNS} experiments:"
echo "  ${#T_NET_DECAYS[@]} decay values × ${#DISTILLATION_INTERVALS[@]} interval values = ${NUM_CONFIGS} configs"
echo "  ${NUM_CONFIGS} configs × ${#SEEDS[@]} seeds = ${TOTAL_RUNS} runs"
echo ""
echo "Fixed parameters (from Phase 1-3):"
echo "  lambda_trace=${FIXED_LAMBDA_TRACE}"
echo "  t_net_lr=${FIXED_T_NET_LR}"
echo "  t_net_kappa=${FIXED_T_NET_KAPPA}"
echo "  p_net_lr=${FIXED_P_NET_LR}"
echo ""
echo "Sweep parameters:"
echo "  t_net_decay:          ${T_NET_DECAYS[@]}"
echo "  distillation_interval: ${DISTILLATION_INTERVALS[@]}"
echo ""
echo "Training settings:"
echo "  Seeds:                ${SEEDS[@]}"
echo "  Steps per run:        ${TOTAL_STEPS}"
echo "  Switch interval:      ${SWITCH_INTERVAL}"
echo ""
echo "Output directory:"
echo "  ${PHASE4_DIR}"
echo ""
echo "Expected total runs: 36"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting Phase 4 sweep at $(date)"
echo ""

#-------------------------------------------------------------------------------
# PHASE 4: t_net_decay × distillation_interval GRID SWEEP
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PHASE 4: t_net_decay × distillation_interval Grid Sweep"
echo "==============================================================================="
echo ""

PHASE4_COMPLETED=0
PHASE4_FAILED=0
START_TIME=$(date +%s)

RUN_NUM=1

for decay in "${T_NET_DECAYS[@]}"; do
    for interval in "${DISTILLATION_INTERVALS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            config_name="decay${decay}_interval${interval}"
            overrides="lambda_trace=${FIXED_LAMBDA_TRACE} t_net_lr=${FIXED_T_NET_LR} t_net_kappa=${FIXED_T_NET_KAPPA} p_net_lr=${FIXED_P_NET_LR} t_net_decay=${decay} distillation_interval=${interval}"

            run_experiment "$config_name" "$seed" "$overrides" "$PHASE4_DIR"

            if [ $? -eq 0 ]; then
                PHASE4_COMPLETED=$((PHASE4_COMPLETED + 1))
            else
                PHASE4_FAILED=$((PHASE4_FAILED + 1))
            fi

            # Progress update
            echo ""
            echo "Phase 4 Progress: ${RUN_NUM}/${TOTAL_RUNS} runs complete"
            echo ""

            RUN_NUM=$((RUN_NUM + 1))
        done
    done
done

#-------------------------------------------------------------------------------
# FINAL SUMMARY
#-------------------------------------------------------------------------------

END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))

echo ""
echo "==============================================================================="
echo "PHASE 4 COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Completed: ${PHASE4_COMPLETED}"
echo "  Failed:    ${PHASE4_FAILED}"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""


