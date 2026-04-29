#!/bin/bash
# PT-DQN P-Net Freeze Ablation Study
# Experiment 1: freeze at 100k steps
# Experiment 2: freeze at 1.5M steps
# 5 seeds each (42-46), 5M steps per run
#
# NOTE: Paper Section IV-B4 currently reports the early-freeze step as 150K.
# The runs that produced the reported figures used 100K (this script is the
# source of truth for what was actually executed). Update the paper text in a
# future revision to read "100K" rather than "150K".

set -e

TOTAL_STEPS=5000000

# Experiment 1: Freeze P-Net at step 100,000
for SEED in 42 43 44 45 46; do
    echo "=== Experiment 1: freeze=100000, seed=$SEED ==="
    python train.py --agent pt_dqn --seed $SEED --total-steps $TOTAL_STEPS \
        --override freeze_p_net_at_step=100000
done

# Experiment 2: Freeze P-Net at step 1,500,000
for SEED in 42 43 44 45 46; do
    echo "=== Experiment 2: freeze=1500000, seed=$SEED ==="
    python train.py --agent pt_dqn --seed $SEED --total-steps $TOTAL_STEPS \
        --override freeze_p_net_at_step=1500000
done

echo "All freeze ablation experiments complete."
