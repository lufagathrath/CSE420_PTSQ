#!/bin/bash
#===============================================================================
# PT-Stream-Q Benchmark Comparison
#===============================================================================
#
# Compares four agent architectures on the continual learning task:
#   1. DQN (baseline)
#   2. Stream-Q (streaming learning baseline)
#   3. PT-DQN (permanent-transient baseline)
#   4. PT-Stream-Q (our tuned agent)
#
# Each agent is run with 5 seeds for statistical robustness.
# Total: 4 agents × 5 seeds = 20 runs
#
# Usage:
#   chmod +x script/benchmark_agents.sh
#   ./script/benchmark_agents.sh
#
# Tips:
#   - Run in tmux/screen for long experiments: tmux new -s benchmark
#   - Monitor progress: tail -f experiments/benchmark_comparison/logs/*.log
#   - Expected runtime: ~100+ hours (5M steps × 20 runs)
#
#===============================================================================

#-------------------------------------------------------------------------------
# EXPERIMENT CONFIGURATION
#-------------------------------------------------------------------------------

# Seeds for statistical robustness
SEEDS=(42 43 44 45 46)

# Training settings
TOTAL_STEPS=5000000       # 5M steps for full comparison
SWITCH_INTERVAL=500000    # 500K steps = 10 task switches total

# Environments (informational - handled by ContinualEnvManager)
ENVIRONMENTS=(asterix breakout space_invaders)

# Output organization
BASE_DIR="experiments"
BENCHMARK_DIR="${BASE_DIR}/benchmark_comparison"

#-------------------------------------------------------------------------------
# AGENT CONFIGURATIONS
#-------------------------------------------------------------------------------

# Agent types
AGENTS=("dqn" "stream_q" "pt_dqn" "pt_stream_q")

# PT-Stream-Q tuned hyperparameters
PT_STREAM_Q_OVERRIDES="lambda_trace=0.3 t_net_lr=1.0 t_net_kappa=0.5 p_net_lr=1e-6 t_net_decay=0.95 distillation_interval=65000 sparse_init_sparsity=0.0"

#-------------------------------------------------------------------------------
# HELPER FUNCTIONS
#-------------------------------------------------------------------------------

# Get overrides for an agent
get_agent_overrides() {
    local agent=$1

    case $agent in
        "pt_stream_q")
            echo "$PT_STREAM_Q_OVERRIDES"
            ;;
        *)
            # DQN, Stream-Q, PT-DQN use default configurations
            echo ""
            ;;
    esac
}

# Run a single experiment
run_experiment() {
    local agent=$1
    local seed=$2
    local output_dir=$3

    local exp_name="${agent}_seed${seed}"
    local exp_dir="${output_dir}/${exp_name}"
    local log_dir="${output_dir}/logs"
    local log_file="${log_dir}/${exp_name}.log"

    # Check if experiment already exists (resumability)
    if [ -d "$exp_dir" ] && [ -f "${exp_dir}/metrics/episodes.csv" ]; then
        echo "[SKIP] Benchmark ${exp_name} (already complete)"
        return 0
    fi

    # Create log directory
    mkdir -p "$log_dir"

    # Get agent-specific overrides
    local overrides=$(get_agent_overrides "$agent")

    echo "----------------------------------------"
    echo "[START] Benchmark ${exp_name}"
    echo "  Agent: ${agent}"
    echo "  Seed: ${seed}"
    if [ -n "$overrides" ]; then
        echo "  Overrides: ${overrides}"
    fi
    echo "  Output: ${exp_dir}"
    echo "  Log: ${log_file}"
    echo "----------------------------------------"

    # Build command
    local cmd="python train.py --agent $agent --seed $seed --total-steps $TOTAL_STEPS --switch-interval $SWITCH_INTERVAL --experiment-dir $exp_dir"

    if [ -n "$overrides" ]; then
        cmd="$cmd --override $overrides"
    fi

    # Run training
    eval "$cmd" > "$log_file" 2>&1

    local status=$?

    if [ $status -eq 0 ]; then
        echo "[SUCCESS] Benchmark ${exp_name}"
    else
        echo "[FAILED] Benchmark ${exp_name} (exit code: $status)"
        echo "          Check log: $log_file"
    fi

    return $status
}

# Print summary for an agent (averaging across seeds)
print_agent_summary() {
    local agent=$1
    local output_dir=$2

    local tmp_file=$(mktemp)
    local total_metric=0
    local count=0

    for seed in "${SEEDS[@]}"; do
        local exp_dir="${output_dir}/${agent}_seed${seed}"
        local episodes_csv="${exp_dir}/metrics/episodes.csv"

        if [ -f "$episodes_csv" ]; then
            local metric=$(python plotting/compute_metric.py "$episodes_csv" --metric-only 2>/dev/null)

            if [ $? -eq 0 ]; then
                echo "$metric $seed" >> "$tmp_file"
                total_metric=$(echo "$total_metric + $metric" | bc -l)
                count=$((count + 1))
            fi
        fi
    done

    if [ $count -gt 0 ]; then
        local avg_metric=$(echo "scale=4; $total_metric / $count" | bc -l)
        echo "$avg_metric $agent (n=$count)" >> "${tmp_file}.summary"

        # Individual seed results
        echo "    Seeds: $(cat "$tmp_file" | awk '{printf "%.2f ", $1}')"
    else
        echo "    No valid results"
    fi

    rm -f "$tmp_file" "${tmp_file}.summary"
}

# Print final ranked summary
print_ranked_summary() {
    local output_dir=$1

    echo ""
    echo "==============================================================================="
    echo "BENCHMARK SUMMARY - RANKED BY PERFORMANCE"
    echo "==============================================================================="
    echo ""

    local tmp_file=$(mktemp)

    for agent in "${AGENTS[@]}"; do
        local total_metric=0
        local count=0
        local metrics=""

        for seed in "${SEEDS[@]}"; do
            local exp_dir="${output_dir}/${agent}_seed${seed}"
            local episodes_csv="${exp_dir}/metrics/episodes.csv"

            if [ -f "$episodes_csv" ]; then
                local metric=$(python plotting/compute_metric.py "$episodes_csv" --metric-only 2>/dev/null)

                if [ $? -eq 0 ]; then
                    total_metric=$(echo "$total_metric + $metric" | bc -l)
                    count=$((count + 1))
                    metrics="$metrics $metric"
                fi
            fi
        done

        if [ $count -gt 0 ]; then
            local avg_metric=$(echo "scale=6; $total_metric / $count" | bc -l)

            # Compute standard deviation
            local sum_sq=0
            for m in $metrics; do
                local diff=$(echo "$m - $avg_metric" | bc -l)
                local sq=$(echo "$diff * $diff" | bc -l)
                sum_sq=$(echo "$sum_sq + $sq" | bc -l)
            done
            local variance=$(echo "scale=6; $sum_sq / $count" | bc -l)
            local std=$(echo "scale=4; sqrt($variance)" | bc -l)

            echo "$avg_metric $agent $std $count" >> "$tmp_file"
        fi
    done

    if [ -s "$tmp_file" ]; then
        echo "Ranked Results (by mean avg_return_100 across seeds):"
        echo ""
        printf "  %-5s %-20s %-12s %-12s %s\n" "Rank" "Agent" "Mean" "Std Dev" "Seeds"
        echo "  ------------------------------------------------------------------------"

        local rank=1
        sort -rn "$tmp_file" | while read avg agent std count; do
            printf "  %-5s %-20s %-12.4f %-12.4f n=%s\n" "#${rank}" "$agent" "$avg" "$std" "$count"
            rank=$((rank + 1))
        done

        echo ""
        echo "------------------------------------------------------------------------"
        echo "Best performing agent:"
        local best_line=$(sort -rn "$tmp_file" | head -1)
        local best_agent=$(echo "$best_line" | awk '{print $2}')
        local best_metric=$(echo "$best_line" | awk '{print $1}')
        echo ""
        echo "  $best_agent: ${best_metric}"
        echo ""
    else
        echo "  No valid results found."
    fi

    rm -f "$tmp_file"
}

#-------------------------------------------------------------------------------
# CONFIRMATION
#-------------------------------------------------------------------------------

TOTAL_RUNS=$((${#AGENTS[@]} * ${#SEEDS[@]}))

echo "==============================================================================="
echo "PT-Stream-Q Benchmark Comparison"
echo "==============================================================================="
echo ""
echo "Comparing ${#AGENTS[@]} agent architectures with ${#SEEDS[@]} seeds each:"
echo ""
echo "  Agents:"
for agent in "${AGENTS[@]}"; do
    if [ "$agent" == "pt_stream_q" ]; then
        echo "    - ${agent} (tuned configuration)"
    else
        echo "    - ${agent} (default configuration)"
    fi
done
echo ""
echo "  Total runs: ${TOTAL_RUNS}"
echo ""
echo "Training configuration:"
echo "  Seeds:                ${SEEDS[@]}"
echo "  Total steps:          ${TOTAL_STEPS}"
echo "  Switch interval:      ${SWITCH_INTERVAL}"
echo "  Task switches:        $((TOTAL_STEPS / SWITCH_INTERVAL))"
echo "  Environments:         ${ENVIRONMENTS[@]}"
echo ""
echo "PT-Stream-Q tuned parameters:"
echo "  lambda_trace=0.3"
echo "  t_net_lr=1.0"
echo "  t_net_kappa=0.5"
echo "  p_net_lr=1e-6"
echo "  t_net_decay=0.95"
echo "  distillation_interval=65000"
echo "  sparse_init_sparsity=0.0"
echo ""
echo "Output directory:"
echo "  ${BENCHMARK_DIR}"
echo ""

read -p "Continue? [y/N] " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting benchmark at $(date)"
echo ""

#-------------------------------------------------------------------------------
# MAIN BENCHMARK LOOP
#-------------------------------------------------------------------------------

COMPLETED=0
FAILED=0
START_TIME=$(date +%s)
RUN_NUM=1

for agent in "${AGENTS[@]}"; do
    echo ""
    echo "==============================================================================="
    echo "AGENT: ${agent}"
    echo "==============================================================================="
    echo ""

    for seed in "${SEEDS[@]}"; do
        run_experiment "$agent" "$seed" "$BENCHMARK_DIR"

        if [ $? -eq 0 ]; then
            COMPLETED=$((COMPLETED + 1))
        else
            FAILED=$((FAILED + 1))
        fi

        # Progress update
        echo ""
        echo "Benchmark Progress: ${RUN_NUM}/${TOTAL_RUNS} runs"

        # Time estimate
        ELAPSED=$(($(date +%s) - START_TIME))
        if [ $RUN_NUM -gt 0 ]; then
            AVG_TIME=$((ELAPSED / RUN_NUM))
            REMAINING=$(((TOTAL_RUNS - RUN_NUM) * AVG_TIME))
            echo "Elapsed: $((ELAPSED / 3600))h $((ELAPSED % 3600 / 60))m | ETA: $((REMAINING / 3600))h $((REMAINING % 3600 / 60))m"
        fi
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
echo "BENCHMARK COMPLETE"
echo "==============================================================================="
echo ""
echo "Results:"
echo "  Completed: ${COMPLETED}"
echo "  Failed:    ${FAILED}"
echo ""
echo "Total time: $((TOTAL_TIME / 3600))h $((TOTAL_TIME % 3600 / 60))m"
echo ""
