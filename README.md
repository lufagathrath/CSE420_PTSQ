# CSE420 PT-Stream-Q

PT-Stream-Q is a continual reinforcement learning agent that combines the
permanent-transient (PT) architecture from PT-DQN (Anand & Precup, NeurIPS 2023)
with the streaming-update mechanism from Stream-Q (Elsayed, Vasan & Mahmood,
2024). The agent learns across a fixed cycle of MinAtar tasks (Asterix,
Breakout, SpaceInvaders) without task identity, decomposing its action-value
function as `Q(s,a) = P(s,a) + T(s,a)` where the T-Net is updated online with
ObGD + eligibility traces and the P-Net is periodically distilled from
T-Net plus the previously-stored P value.

The repository ships four agents — `dqn`, `stream_q`, `pt_dqn`, and
`pt_stream_q` — behind a single training driver, plus a continual environment
manager, a config system with CLI overrides, and plotting utilities.

## Installation

```bash
pip install -r requirements.txt
```

PyTorch with CUDA can be installed separately following the comment at the
bottom of `requirements.txt`. Training auto-detects CUDA and falls back to CPU.

## Quick start

Train PT-Stream-Q with the canonical defaults (seed 42, 5M steps, 500K-step
task switches):

```bash
python train.py --agent pt_stream_q
```

Train any of the other agents by changing `--agent`:

```bash
python train.py --agent dqn
python train.py --agent stream_q
python train.py --agent pt_dqn
```

## Training driver

`train.py` accepts the following flags:

| Flag | Default | Purpose |
|---|---|---|
| `--agent` | `pt_stream_q` | One of `dqn`, `stream_q`, `pt_dqn`, `pt_stream_q` |
| `--seed` | `42` | RNG seed (also seeds the env manager) |
| `--total-steps` | `5000000` | Total environment steps |
| `--switch-interval` | `500000` | Steps between environment switches |
| `--log-interval` | `1000` | Steps between training-metric logs |
| `--print-interval` | `10000` | Steps between status prints |
| `--checkpoint-interval` | `1000000` | Steps between weight checkpoints |
| `--experiment-dir` | `experiments` | Base directory for run output |
| `--config` | — | Path to a JSON config file to use as the agent base |
| `--override` | — | Space-separated `key=value` overrides on the agent config |
| `--load-model` | — | Warm-start path to a `model.pt` checkpoint (weights only) |

### Overriding agent hyperparameters

Each agent has its own dataclass under `configs/`. Any field on that dataclass
can be overridden from the command line with `--override key=value`. Examples:

```bash
# Change PT-Stream-Q's eligibility-trace decay and distillation interval
python train.py --agent pt_stream_q --override lambda_trace=0.5 distillation_interval=50000

# Freeze PT-DQN's P-Net partway through training
python train.py --agent pt_dqn --override freeze_p_net_at_step=1000000

# Replace PT-DQN's P-Net with a constant (ablation)
python train.py --agent pt_dqn --override constant_p_value=0.055
```

Booleans accept `true`/`false`/`1`/`0`/`yes`/`no` (case-insensitive). `Optional`
fields can be set to `None` by passing `none`. See `configs/<agent>_config.py`
for the full field list and types.

### Loading a base config from JSON

```bash
python train.py --agent pt_stream_q --config path/to/agent_config.json
```

Command-line `--override` values are applied on top of the JSON file.

### Warm-starting from a checkpoint

```bash
python train.py --agent pt_dqn \
    --load-model experiments/pt_dqn_seed42_2025-06-15_14-30-22/final/model.pt
```

This loads weights only (no optimizer state, no replay buffer); the rest of the
training run starts fresh.

## Output structure

Every run creates a timestamped directory under `--experiment-dir`:

```
experiments/<agent>_seed<N>_<YYYY-MM-DD_HH-MM-SS>/
├── config.json              # merged training + agent config
├── metrics/
│   ├── episodes.csv         # per-episode return, length, env_name
│   ├── training.csv         # per-log-interval losses, TD errors, epsilon
│   ├── training_supp.csv    # diagnostic metrics (Q magnitudes, agreements, norms)
│   └── p_net_training.csv   # P-Net distillation losses (PT agents only)
├── checkpoints/
│   └── step_<N>.pt          # periodic weight snapshots
└── final/
    └── model.pt             # weights at end of training
```

## Plotting and analysis

Utilities in `plotting/` consume the CSVs above:

- `plotting/plot_benchmark.py` — multi-seed aggregation plots
- `plotting/compare_agents.py` — side-by-side agent comparison from CSV logs
- `plotting/compute_metric.py` — scalar tuning metric used by the sweep scripts

Run any of them with `--help` for available flags.

## Batch experiments

Pre-built shell scripts under `script/` demonstrate larger experiment patterns:

- `script/benchmark_agents.sh` — run all four agents across seeds 42–46
- `script/freeze_ablation_pt_dqn.sh` — PT-DQN P-Net freeze ablation
- `script/phase{1..5}_sweep.sh` — five-phase hyperparameter sweep for PT-Stream-Q

These are bash scripts that loop over `python train.py` invocations; read them
as worked examples for assembling your own sweeps.

## Repository layout

```
agents/         # BaseAgent + the four agent implementations
configs/        # Dataclass configs + override parsing + JSON I/O
environments/   # ContinualEnvManager (task cycling, padded obs)
networks/       # CNN architectures (full-size and half-size)
stream_utils/   # ObGD optimizer, sparse init helper
utils/          # ExperimentManager, MetricLogger, CheckpointManager, replay buffers
plotting/       # Plotting and metric extraction
script/         # Bash drivers for batch experiments
train.py        # Entry point
```
