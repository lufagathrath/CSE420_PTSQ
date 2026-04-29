#!/bin/bash
#===============================================================================
# PT-Stream-Q Phase 2 Hyperparameter Tuning
#===============================================================================
#
# Phase 2: Fine-tuning and interaction testing based on Phase 1 findings
#   - Phase 2A: Kappa fine-tuning (15 runs)
#   - Phase 2B: Lambda × Kappa interaction (12 runs)
#   Total: 27 runs
#
# Based on Phase 1 results:
#   - Best lambda: 0.3
#   - Best LR: 1.0 (nearly flat, using default)
#   - Best kappa: 0.5 (clear winner)
#
# Usage:
#   chmod +x script/phase2_sweep.sh
#   ./script/phase2_sweep.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s phase2
#   - Monitor progress: tail -f experiments/tuning_phase2*/logs/*.log
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Training settings (fixed for all Phase 2)
SEEDS=(44)         # seeds for statistical significance
TOTAL_STEPS=1500000      # 1M steps for faster tuning
SWITCH_INTERVAL=500000   # 500K steps = 2 environments

# Output organization
BASE_DIR="experiments"
PHASE2A_DIR="${BASE_DIR}/tuning_phase2a"
PHASE2B_DIR="${BASE_DIR}/tuning_phase2b"

#-------------------------------------------------------------------------------
# HYPERPARAMETER SWEEPS
#-------------------------------------------------------------------------------

# Phase 2A: Kappa fine-tuning
# Fixed: lambda_trace=0.3, t_net_lr=1.0
# Sweep: t_net_kappa
PHASE2A_LAMBDA=0.3
PHASE2A_LR=1.0
PHASE2A_KAPPAS=(0.3 0.4 0.5 0.6 0.7)

# Phase 2B: Lambda × Kappa interaction
# Fixed: t_net_kappa=0.5, t_net_lr=1.0
# Sweep: lambda_trace
PHASE2B_KAPPA=0.5
PHASE2B_LR=1.0
PHASE2B_LAMBDAS=(0.0 0.1 0.2 0.3)

#-------------------------------------------------------------------------------
# HELPER FUNCTIONS
#-------------------------------------------------------------------------------

# Run a single experiment with multiple overrides
run_experiment() {
    local phase=$1
    local config_name=$2
    local seed=$3
    local overrides=$4
    local output_dir=$5

    local exp_name="${config_name}_seed${seed}"
    local exp_dir="${output_dir}/${exp_name}"
    local log_dir="${output_dir}/logs"
    local log_file="${log_dir}/${exp_name}.log"

    # Check if experiment already exists (resumability)
    if [ -d "$exp_dir" ] && [ -f "${exp_dir}/metrics/episodes.csv" ]; then
        echo "[SKIP] ${phase} ${exp_name} (already complete)"
        return 0
    fi

    # Create log directory
    mkdir -p "$log_dir"

    echo "----------------------------------------"
    echo "[START] ${phase} ${exp_name}"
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
    local config_param=$3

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
        local param_value=$(echo "$config" | sed "s/^${config_param}//")
        echo "${avg} ${param_value} (n=${count})" >> "$tmp_file"
    done

    # Sort by metric (descending) and print ranked table
    if [ -s "$tmp_file" ]; then
        echo "Ranked Results (by mean avg_return_100, averaged across seeds):"
        echo ""
        printf "  %-5s %-20s %s\n" "Rank" "${config_param}" "Metric (avg)"
        echo "  --------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read metric value info; do
            printf "  %-5s %-20s %.4f  %s\n" "#${rank}" "$value" "$metric" "$info"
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

TOTAL_RUNS=$((${#PHASE2A_KAPPAS[@]} * ${#SEEDS[@]} + ${#PHASE2B_LAMBDAS[@]} * ${#SEEDS[@]}))

echo "==============================================================================="
echo "PT-Stream-Q Phase 2 Hyperparameter Tuning"
echo "==============================================================================="
echo ""
echo "This will run ${TOTAL_RUNS} experiments across 2 sub-phases:"
echo ""
echo "  Phase 2A - Kappa fine-tuning:      ${#PHASE2A_KAPPAS[@]} configs × ${#SEEDS[@]} seeds = $((${#PHASE2A_KAPPAS[@]} * ${#SEEDS[@]})) runs"
echo "  Phase 2B - Lambda × Kappa:         ${#PHASE2B_LAMBDAS[@]} configs × ${#SEEDS[@]} seeds = $((${#PHASE2B_LAMBDAS[@]} * ${#SEEDS[@]})) runs"
echo ""
echo "Phase 2A Configuration:"
echo "  Fixed: lambda_trace=${PHASE2A_LAMBDA}, t_net_lr=${PHASE2A_LR}"
echo "  Sweep: t_net_kappa=${PHASE2A_KAPPAS[@]}"
echo ""
echo "Phase 2B Configuration:"
echo "  Fixed: t_net_kappa=${PHASE2B_KAPPA}, t_net_lr=${PHASE2B_LR}"
echo "  Sweep: lambda_trace=${PHASE2B_LAMBDAS[@]}"
echo ""
echo "Training settings:"
echo "  Seeds:                            ${SEEDS[@]}"
echo "  Steps per run:                    ${TOTAL_STEPS}"
echo "  Switch interval:                  ${SWITCH_INTERVAL}"
echo ""
echo "Output directories:"
echo "  ${PHASE2A_DIR}"
echo "  ${PHASE2B_DIR}"
echo ""
echo "Estimated time: ~$((TOTAL_RUNS * 1)) hours (assuming ~1 hour per 1M steps)"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting Phase 2 sweep at $(date)"
echo ""

#-------------------------------------------------------------------------------
# PHASE 2A: KAPPA FINE-TUNING
#-------------------------------------------------------------------------------

echo "==============================================================================="
echo "PHASE 2A: Kappa Fine-Tuning"
echo "==============================================================================="
echo ""

PHASE2A_COMPLETED=0
PHASE2A_FAILED=0
START_TIME=$(date +%s)

RUN_NUM=1
TOTAL_2A=$((${#PHASE2A_KAPPAS[@]} * ${#SEEDS[@]}))

for kappa in "${PHASE2A_KAPPAS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        config_name="kappa${kappa}"
        overrides="lambda_trace=${PHASE2A_LAMBDA} t_net_lr=${PHASE2A_LR} t_net_kappa=${kappa}"

        run_experiment "Phase 2A" "$config_name" "$seed" "$overrides" "$PHASE2A_DIR"

        if [ $? -eq 0 ]; then
            PHASE2A_COMPLETED=$((PHASE2A_COMPLETED + 1))
        else
            PHASE2A_FAILED=$((PHASE2A_FAILED + 1))
        fi

        # Progress update
        echo ""
        echo "Phase 2A Progress: ${RUN_NUM}/${TOTAL_2A} runs complete"
        echo ""

        RUN_NUM=$((RUN_NUM + 1))
    done
done

#-------------------------------------------------------------------------------
# PHASE 2B: LAMBDA × KAPPA INTERACTION
#-------------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "PHASE 2B: Lambda × Kappa Interaction"
echo "==============================================================================="
echo ""

PHASE2B_COMPLETED=0
PHASE2B_FAILED=0

RUN_NUM=1
TOTAL_2B=$((${#PHASE2B_LAMBDAS[@]} * ${#SEEDS[@]}))

for lambda in "${PHASE2B_LAMBDAS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        config_name="lambda${lambda}"
        overrides="lambda_trace=${lambda} t_net_lr=${PHASE2B_LR} t_net_kappa=${PHASE2B_KAPPA}"

        run_experiment "Phase 2B" "$config_name" "$seed" "$overrides" "$PHASE2B_DIR"

        if [ $? -eq 0 ]; then
            PHASE2B_COMPLETED=$((PHASE2B_COMPLETED + 1))
        else
            PHASE2B_FAILED=$((PHASE2B_FAILED + 1))
        fi

        # Progress update
        echo ""
        echo "Phase 2B Progress: ${RUN_NUM}/${TOTAL_2B} runs complete"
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
echo "PHASE 2 COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Phase 2A: ${PHASE2A_COMPLETED} completed, ${PHASE2A_FAILED} failed"
echo "  Phase 2B: ${PHASE2B_COMPLETED} completed, ${PHASE2B_FAILED} failed"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""


