"""
Training entry point for continual RL experiments. See README for usage.
"""

import argparse
import random
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from environments.env_manager import ContinualEnvManager
from agents.pt_dqn_agent import PTDQNAgent
from agents.dqn_agent import DQNAgent
from agents.stream_q_agent import StreamQAgent
from agents.pt_stream_q_agent import PTStreamQAgent
from utils.experiment import ExperimentManager, CheckpointManager
from configs import (
    get_config_class,
    parse_overrides,
    TrainingConfig,
)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    # Enable cuDNN benchmark for faster training (slight non-determinism tradeoff)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def make_agent(agent_name: str, agent_config, in_channels: int, num_actions: int, device: torch.device):
    """
    Factory function to create agents.

    Args:
        agent_name: Name of agent type ("pt_dqn", "dqn", "stream_q", "pt_stream_q")
        agent_config: Configuration dataclass for the agent
        in_channels: Number of input channels
        num_actions: Size of action space
        device: Torch device

    Returns:
        Instantiated agent
    """
    if agent_name == "pt_dqn":
        return PTDQNAgent(
            in_channels=in_channels,
            num_actions=num_actions,
            device=device,
            gamma=agent_config.gamma,
            epsilon=agent_config.epsilon,
            lr_p=agent_config.lr_p,
            lr_t=agent_config.lr_t,
            batch_size=agent_config.batch_size,
            update_interval=agent_config.update_interval,
            decay=agent_config.decay,
            target_update_interval=agent_config.target_update_interval,
            replay_size=agent_config.replay_size,
            freeze_p_net_at_step=agent_config.freeze_p_net_at_step,
            ignore_p_net_in_loss=agent_config.ignore_p_net_in_loss,
            constant_p_value=agent_config.constant_p_value,
        )
    elif agent_name == "dqn":
        return DQNAgent(
            in_channels=in_channels,
            num_actions=num_actions,
            device=device,
            gamma=agent_config.gamma,
            epsilon=agent_config.epsilon,
            lr=agent_config.lr,
            batch_size=agent_config.batch_size,
            target_update_interval=agent_config.target_update_interval,
            replay_size=agent_config.replay_size,
        )
    elif agent_name == "stream_q":
        return StreamQAgent(
            in_channels=in_channels,
            num_actions=num_actions,
            device=device,
            gamma=agent_config.gamma,
            epsilon=agent_config.epsilon,
            lamda=agent_config.lamda,
            lr=agent_config.lr,
            kappa=agent_config.kappa,
        )
    elif agent_name == "pt_stream_q":
        return PTStreamQAgent(
            in_channels=in_channels,
            num_actions=num_actions,
            device=device,
            gamma=agent_config.gamma,
            lambda_trace=agent_config.lambda_trace,
            t_net_lr=agent_config.t_net_lr,
            t_net_kappa=agent_config.t_net_kappa,
            p_net_lr=agent_config.p_net_lr,
            t_net_decay=agent_config.t_net_decay,
            distillation_interval=agent_config.distillation_interval,
            pm_buffer_size=agent_config.pm_buffer_size,
            distillation_batch_size=agent_config.distillation_batch_size,
            epsilon_start=agent_config.epsilon_start,
            epsilon_end=agent_config.epsilon_end,
            epsilon_decay_fraction=agent_config.epsilon_decay_fraction,
            epsilon_fixed=agent_config.epsilon_fixed,
            sparse_init_sparsity=agent_config.sparse_init_sparsity,
            freeze_p_net_at_step=agent_config.freeze_p_net_at_step,
        )
    else:
        raise ValueError(f"Unknown agent: {agent_name}")


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.0f}m {seconds % 60:.0f}s"
    else:
        hours = seconds / 3600
        minutes = (seconds % 3600) / 60
        return f"{hours:.0f}h {minutes:.0f}m"


def print_status(
    step: int,
    total_steps: int,
    episode_count: int,
    env_name: str,
    steps_in_env: int,
    switch_interval: int,
    last_episode_return: float,
    last_episode_length: int,
    avg_return_100: float,
    best_avg_return: float,
    best_avg_return_step: int,
    t_net_loss: float,
    td_error_mean: float,
    td_error_max: float,
    p_net_loss: Optional[float],
    p_net_last_step: Optional[int],
    last_checkpoint_step: int,
    checkpoint_interval: int,
    elapsed_time: float,
    epsilon: Optional[float] = None,
):
    """Print comprehensive training status."""
    progress_pct = 100.0 * step / total_steps
    steps_per_sec = step / elapsed_time if elapsed_time > 0 else 0
    remaining_steps = total_steps - step
    eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0

    steps_until_checkpoint = checkpoint_interval - (step % checkpoint_interval)

    # Format P-Net loss display
    if p_net_loss is not None and p_net_last_step is not None:
        p_net_display = f"{p_net_loss:.6f} (trained at step {p_net_last_step})"
    else:
        p_net_display = "N/A (not yet trained)"

    print("=" * 80)
    print(f"Step {step}/{total_steps} ({progress_pct:.1f}%) | Episode {episode_count}")
    print("-" * 80)
    print(f"Environment:    {env_name} [step {steps_in_env}/{switch_interval} until switch]")
    print("-" * 80)
    print("Performance:")
    print(f"  Last Episode Return:    {last_episode_return:.1f} (length: {last_episode_length})")
    print(f"  Avg Return (100 ep):    {avg_return_100:.2f}")
    print(f"  Best Avg Return:        {best_avg_return:.2f} (at step {best_avg_return_step})")
    print("-" * 80)
    print("Training Metrics (last 10k steps):")
    print(f"  T-Net Loss:             {t_net_loss:.6f}")
    print(f"  TD Error (mean/max):    {td_error_mean:.4f} / {td_error_max:.4f}")
    print(f"  P-Net Loss:             {p_net_display}")
    if epsilon is not None:
        print(f"  Epsilon:                {epsilon:.4f}")
    print("-" * 80)
    print("Checkpoints:")
    print(f"  Last saved:             step {last_checkpoint_step}")
    print(f"  Next checkpoint:        step {step + steps_until_checkpoint} (in {steps_until_checkpoint} steps)")
    print("-" * 80)
    print("Time:")
    print(f"  Elapsed:                {format_time(elapsed_time)}")
    print(f"  Steps/sec:              {steps_per_sec:.1f}")
    print(f"  ETA:                    {format_time(eta_seconds)}")
    print("=" * 80)
    print()


def train(args):
    """Main training loop with comprehensive logging."""
    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Environment
    env_names = ["Asterix-v0", "Breakout-v0", "SpaceInvaders-v0"]
    env = ContinualEnvManager(
        env_names=env_names,
        switch_interval=args.switch_interval,
        master_seed=args.seed,
    )

    # Get dimensions
    obs_shape = env.observation_space.shape
    in_channels = obs_shape[2]
    num_actions = env.action_space.n

    # =========================================================================
    # Configuration setup
    # =========================================================================

    # Get config class for the agent
    config_class = get_config_class(args.agent)

    # Create base agent config (from file or defaults)
    if args.config:
        agent_config = config_class.from_file(Path(args.config))
        print(f"Loaded config from: {args.config}")
    else:
        agent_config = config_class()

    # Apply overrides if provided
    if args.override:
        overrides = parse_overrides(args.override, config_class)
        agent_config = agent_config.with_overrides(**overrides)
        print(f"Applied overrides: {overrides}")

    # Create training config from args
    training_config = TrainingConfig(
        agent=args.agent,
        seed=args.seed,
        total_steps=args.total_steps,
        switch_interval=args.switch_interval,
        log_interval=args.log_interval,
        print_interval=args.print_interval,
        checkpoint_interval=args.checkpoint_interval,
        experiment_dir=args.experiment_dir,
        load_model=args.load_model,
        env_names=env_names,
    )

    # Create agent with config
    agent = make_agent(args.agent, agent_config, in_channels, num_actions, device)
    print(f"Created agent: {args.agent}")

    # Warm-start if specified
    if args.load_model:
        load_path = Path(args.load_model)
        print(f"Loading pretrained weights from: {load_path}")
        CheckpointManager.load(agent, load_path)
        print("Weights loaded successfully. Starting fresh training run.")

    # Setup experiment management
    exp = ExperimentManager(
        agent_name=args.agent,
        seed=args.seed,
        base_dir=args.experiment_dir,
    )
    print(f"Experiment directory: {exp.run_dir}")

    # Save merged config (training + agent)
    full_config = {
        "training": training_config.to_dict(),
        "agent": agent_config.to_dict(),
    }
    exp.save_config(full_config)

    # Create logger and checkpoint manager
    logger = exp.create_metric_logger()
    checkpointer = exp.create_checkpoint_manager()

    # =========================================================================
    # Tracking variables
    # =========================================================================

    # Episode tracking
    episode_count = 0
    episode_return = 0.0
    episode_length = 0
    recent_returns = deque(maxlen=100)
    last_episode_return = 0.0
    last_episode_length = 0

    # Best performance tracking
    best_avg_return = float('-inf')
    best_avg_return_step = 0

    # Checkpoint tracking
    last_checkpoint_step = 0

    # P-Net tracking (for status display)
    last_p_net_loss: Optional[float] = None
    last_p_net_step: Optional[int] = None

    # Epsilon tracking (for Stream-Q status display)
    last_epsilon: Optional[float] = None

    # Metrics accumulators for 10k print window
    print_window_t_losses = []
    print_window_td_errors_mean = []
    print_window_td_errors_max = []

    # Timing
    training_start_time = time.time()

    # =========================================================================
    # Initialize environment
    # =========================================================================
    obs, info = env.reset()

    # =========================================================================
    # Main training loop
    # =========================================================================
    for step in range(args.total_steps):
        # Act (must be called before step due to internal state behavior)
        action = agent.act(obs)

        # Step environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_return += reward
        episode_length += 1

        # Agent step
        agent.step(obs, action, next_obs, reward, done, step)

        # Update state
        obs = next_obs

        # ---------------------------------------------------------------------
        # Log training metrics every log_interval steps
        # ---------------------------------------------------------------------
        if (step + 1) % args.log_interval == 0:
            metrics = agent.get_training_metrics()

            # Get values with defaults
            t_net_loss = metrics.get("t_net_loss", metrics.get("loss", float('nan')))
            td_error_mean = metrics.get("td_error_mean", float('nan'))
            td_error_max = metrics.get("td_error_max", float('nan'))
            p_net_loss = metrics.get("p_net_loss", float('nan'))

            # Log to training.csv
            logger.log_training(
                step=step + 1,
                t_net_loss=t_net_loss,
                td_error_mean=td_error_mean,
                td_error_max=td_error_max,
                p_net_loss=p_net_loss,
                epsilon=metrics.get("epsilon", float('nan')),
            )

            # Log supplementary diagnostic metrics
            if hasattr(agent, 'get_supplementary_metrics'):
                supp = agent.get_supplementary_metrics()
                logger.log_supplementary(
                    step=step + 1,
                    t_net_q_mean=supp.get('t_net_q_mean', float('nan')),
                    t_net_q_max=supp.get('t_net_q_max', float('nan')),
                    p_net_q_mean=supp.get('p_net_q_mean', float('nan')),
                    p_net_q_max=supp.get('p_net_q_max', float('nan')),
                    t_contribution_ratio=supp.get('t_contribution_ratio', float('nan')),
                    pt_agreement_rate=supp.get('pt_agreement_rate', float('nan')),
                    t_action_agreement_rate=supp.get('t_action_agreement_rate', float('nan')),
                    p_action_agreement_rate=supp.get('p_action_agreement_rate', float('nan')),
                    t_pt_agreement_rate=supp.get('t_pt_agreement_rate', float('nan')),
                    p_pt_agreement_rate=supp.get('p_pt_agreement_rate', float('nan')),
                    t_net_weight_norm=supp.get('t_net_weight_norm', float('nan')),
                    p_net_weight_norm=supp.get('p_net_weight_norm', float('nan')),
                    t_net_grad_norm=supp.get('t_net_grad_norm', float('nan')),
                    trace_norm_mean=supp.get('trace_norm_mean', float('nan')),
                    trace_norm_max=supp.get('trace_norm_max', float('nan')),
                    effective_lr_mean=supp.get('effective_lr_mean', float('nan')),
                    effective_lr_min=supp.get('effective_lr_min', float('nan')),
                )

            # Log to p_net_training.csv if P-Net was trained
            if "p_net_loss" in metrics:
                logger.log_p_net(step + 1, metrics["p_net_loss"])
                last_p_net_loss = metrics["p_net_loss"]
                last_p_net_step = step + 1

            # Track epsilon for display (Stream-Q specific)
            if "epsilon" in metrics:
                last_epsilon = metrics["epsilon"]

            # Accumulate for print window
            if not np.isnan(t_net_loss):
                print_window_t_losses.append(t_net_loss)
            if not np.isnan(td_error_mean):
                print_window_td_errors_mean.append(td_error_mean)
            if not np.isnan(td_error_max):
                print_window_td_errors_max.append(td_error_max)

        # ---------------------------------------------------------------------
        # Episode end handling
        # ---------------------------------------------------------------------
        if done:
            # Update recent returns
            recent_returns.append(episode_return)
            avg_return_100 = sum(recent_returns) / len(recent_returns)

            # Track best
            if avg_return_100 > best_avg_return:
                best_avg_return = avg_return_100
                best_avg_return_step = step + 1

            # Check for environment switch
            env_switch = info.get("switch_occurred", False)

            # Log episode
            logger.log_episode(
                step=step + 1,
                episode=episode_count,
                return_=episode_return,
                length=episode_length,
                avg_return_100=avg_return_100,
                env_name=info.get("env_name", "unknown"),
                env_switch=env_switch,
            )

            # Save for status display
            last_episode_return = episode_return
            last_episode_length = episode_length

            # Reset episode tracking
            episode_count += 1
            episode_return = 0.0
            episode_length = 0

            # Reset environment
            obs, info = env.reset()

        # ---------------------------------------------------------------------
        # Checkpoint saving
        # ---------------------------------------------------------------------
        if (step + 1) % args.checkpoint_interval == 0:
            checkpointer.save(agent, step + 1)
            last_checkpoint_step = step + 1
            print(f"Checkpoint saved at step {step + 1}")

        # ---------------------------------------------------------------------
        # Status printing
        # ---------------------------------------------------------------------
        if (step + 1) % args.print_interval == 0:
            elapsed = time.time() - training_start_time

            # Compute aggregated metrics for print window
            agg_t_loss = (
                sum(print_window_t_losses) / len(print_window_t_losses)
                if print_window_t_losses else float('nan')
            )
            agg_td_mean = (
                sum(print_window_td_errors_mean) / len(print_window_td_errors_mean)
                if print_window_td_errors_mean else float('nan')
            )
            agg_td_max = (
                max(print_window_td_errors_max)
                if print_window_td_errors_max else float('nan')
            )

            # Current avg return
            current_avg = sum(recent_returns) / len(recent_returns) if recent_returns else 0.0

            print_status(
                step=step + 1,
                total_steps=args.total_steps,
                episode_count=episode_count,
                env_name=env.current_env_name or "unknown",
                steps_in_env=env.steps_in_current_env,
                switch_interval=args.switch_interval,
                last_episode_return=last_episode_return,
                last_episode_length=last_episode_length,
                avg_return_100=current_avg,
                best_avg_return=best_avg_return if best_avg_return > float('-inf') else 0.0,
                best_avg_return_step=best_avg_return_step,
                t_net_loss=agg_t_loss,
                td_error_mean=agg_td_mean,
                td_error_max=agg_td_max,
                p_net_loss=last_p_net_loss,
                p_net_last_step=last_p_net_step,
                last_checkpoint_step=last_checkpoint_step,
                checkpoint_interval=args.checkpoint_interval,
                elapsed_time=elapsed,
                epsilon=last_epsilon,
            )

            # Reset print window accumulators
            print_window_t_losses = []
            print_window_td_errors_mean = []
            print_window_td_errors_max = []

    # =========================================================================
    # Training complete
    # =========================================================================
    checkpointer.save_final(agent)
    logger.close()
    env.close()

    total_time = time.time() - training_start_time
    print("\nTraining complete!")
    print(f"Total time: {format_time(total_time)}")
    print(f"Final model saved to: {exp.run_dir / 'final' / 'model.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continual RL Training")

    # Agent and seed
    parser.add_argument("--agent", type=str, default="pt_stream_q",
                        help="Agent type")

    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # Training
    parser.add_argument("--total-steps", type=int, default=5000000,
                        help="Total training steps")
    parser.add_argument("--switch-interval", type=int, default=500000,
                        help="Environment switch interval")

    # Logging and checkpoints
    parser.add_argument("--log-interval", type=int, default=1000,
                        help="Steps between training metric logs")
    parser.add_argument("--print-interval", type=int, default=10000,
                        help="Steps between status prints")
    parser.add_argument("--checkpoint-interval", type=int, default=1000000,
                        help="Steps between checkpoints")
    parser.add_argument("--experiment-dir", type=str, default="experiments",
                        help="Base directory for experiments")

    # Warm-start
    parser.add_argument("--load-model", type=str, default=None,
                        help="Path to checkpoint for warm-start (weights only)")

    # Configuration
    parser.add_argument("--config", type=str, default=None,
                        help="Path to JSON config file to use as base")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config values: key=value key2=value2")

    args = parser.parse_args()
    train(args)
