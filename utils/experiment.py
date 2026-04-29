"""
Run directory layout, CSV logging, and checkpoint I/O.
"""

import csv
import json
import torch
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents.base_agent import BaseAgent


class ExperimentManager:
    """
    Creates and manages experiment directory structure.

    Usage:
        exp = ExperimentManager(agent_name="pt_dqn", seed=0)
        exp.save_config(config_dict)
        logger = exp.create_metric_logger()
        checkpointer = exp.create_checkpoint_manager()
    """

    def __init__(self, agent_name: str, seed: int, base_dir: str = "experiments"):
        """
        Create timestamped experiment directory.

        Creates:
            {base_dir}/{agent_name}_seed{seed}_{timestamp}/
                ├── metrics/
                ├── checkpoints/
                └── final/

        Args:
            agent_name: Name of the agent (e.g., "pt_dqn")
            seed: Random seed used for the experiment
            base_dir: Base directory for all experiments
        """
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_name = f"{agent_name}_seed{seed}_{self.timestamp}"
        self._run_dir = Path(base_dir) / self.run_name

        # Create directory structure
        self._metrics_dir = self._run_dir / "metrics"
        self._checkpoints_dir = self._run_dir / "checkpoints"
        self._final_dir = self._run_dir / "final"

        self._metrics_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self._final_dir.mkdir(parents=True, exist_ok=True)

    @property
    def run_dir(self) -> Path:
        """Return path to experiment directory."""
        return self._run_dir

    def save_config(self, config: dict) -> None:
        """Save configuration to config.json."""
        config_path = self._run_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    def create_metric_logger(self) -> "MetricLogger":
        """Create MetricLogger writing to this experiment's metrics/ dir."""
        return MetricLogger(self._metrics_dir)

    def create_checkpoint_manager(self) -> "CheckpointManager":
        """Create CheckpointManager for this experiment."""
        return CheckpointManager(self._checkpoints_dir, self._final_dir)


class MetricLogger:
    """
    Logs metrics to CSV files.

    Handles four files:
    - episodes.csv: Per-episode metrics
    - training.csv: Aggregated training metrics
    - p_net_training.csv: P-Net specific logs
    - training_supp.csv: Supplementary diagnostic metrics

    Uses newline='' for cross-platform CSV compatibility.
    """

    def __init__(self, metrics_dir: Path):
        """
        Initialize CSV files with headers.

        Args:
            metrics_dir: Directory to write CSV files to
        """
        self._metrics_dir = metrics_dir

        # Open files and write headers
        # Use newline='' for cross-platform compatibility
        self._episodes_file = open(
            metrics_dir / "episodes.csv", 'w', newline=''
        )
        self._episodes_writer = csv.writer(self._episodes_file)
        self._episodes_writer.writerow([
            "step", "episode", "return", "length",
            "avg_return_100", "env_name", "env_switch"
        ])

        self._training_file = open(
            metrics_dir / "training.csv", 'w', newline=''
        )
        self._training_writer = csv.writer(self._training_file)
        self._training_writer.writerow([
            "step", "t_net_loss", "td_error_mean", "td_error_max", "p_net_loss", "epsilon"
        ])

        self._p_net_file = open(
            metrics_dir / "p_net_training.csv", 'w', newline=''
        )
        self._p_net_writer = csv.writer(self._p_net_file)
        self._p_net_writer.writerow(["step", "p_net_loss"])

        # Supplementary training metrics (diagnostic)
        self._supp_file = open(
            metrics_dir / "training_supp.csv", 'w', newline=''
        )
        self._supp_writer = csv.writer(self._supp_file)
        self._supp_writer.writerow([
            "step",
            "t_net_q_mean", "t_net_q_max",
            "p_net_q_mean", "p_net_q_max",
            "t_contribution_ratio",
            "pt_agreement_rate", "t_action_agreement_rate", "p_action_agreement_rate",
            "t_pt_agreement_rate", "p_pt_agreement_rate",
            "t_net_weight_norm", "p_net_weight_norm",
            "t_net_grad_norm",
            "trace_norm_mean", "trace_norm_max",
            "effective_lr_mean", "effective_lr_min"
        ])

    def log_episode(
        self,
        step: int,
        episode: int,
        return_: float,
        length: int,
        avg_return_100: float,
        env_name: str,
        env_switch: bool,
    ) -> None:
        """
        Write one row to episodes.csv.

        Args:
            step: Global step when episode ended
            episode: Episode number (0-indexed)
            return_: Total undiscounted episode return
            length: Episode length in steps
            avg_return_100: Rolling average of last 100 episode returns
            env_name: Environment where episode ran
            env_switch: True if episode was truncated by environment switch
        """
        self._episodes_writer.writerow([
            step, episode, return_, length,
            avg_return_100, env_name, env_switch
        ])
        self._episodes_file.flush()  # Ensure data is written

    def log_training(
        self,
        step: int,
        t_net_loss: float,
        td_error_mean: float,
        td_error_max: float,
        p_net_loss: float = float('nan'),
        epsilon: float = float('nan'),
    ) -> None:
        """
        Write one row to training.csv.

        Args:
            step: Global step
            t_net_loss: Mean T-Net loss over the window
            td_error_mean: Mean absolute TD error over window
            td_error_max: Maximum absolute TD error over window
            p_net_loss: P-Net loss if trained in this window, else NaN
            epsilon: Current exploration rate (for Stream-Q), else NaN
        """
        self._training_writer.writerow([
            step, t_net_loss, td_error_mean, td_error_max, p_net_loss, epsilon
        ])
        self._training_file.flush()

    def log_p_net(self, step: int, p_net_loss: float) -> None:
        """
        Write one row to p_net_training.csv.

        Args:
            step: Global step when P-Net was trained
            p_net_loss: Average P-Net loss from that training session
        """
        self._p_net_writer.writerow([step, p_net_loss])
        self._p_net_file.flush()

    def log_supplementary(
        self,
        step: int,
        t_net_q_mean: float,
        t_net_q_max: float,
        p_net_q_mean: float,
        p_net_q_max: float,
        t_contribution_ratio: float,
        pt_agreement_rate: float,
        t_action_agreement_rate: float,
        p_action_agreement_rate: float,
        t_pt_agreement_rate: float,
        p_pt_agreement_rate: float,
        t_net_weight_norm: float,
        p_net_weight_norm: float,
        t_net_grad_norm: float,
        trace_norm_mean: float,
        trace_norm_max: float,
        effective_lr_mean: float,
        effective_lr_min: float,
    ) -> None:
        """Write one row to training_supp.csv."""
        self._supp_writer.writerow([
            step,
            t_net_q_mean, t_net_q_max,
            p_net_q_mean, p_net_q_max,
            t_contribution_ratio,
            pt_agreement_rate, t_action_agreement_rate, p_action_agreement_rate,
            t_pt_agreement_rate, p_pt_agreement_rate,
            t_net_weight_norm, p_net_weight_norm,
            t_net_grad_norm,
            trace_norm_mean, trace_norm_max,
            effective_lr_mean, effective_lr_min
        ])
        self._supp_file.flush()

    def close(self) -> None:
        """Flush and close all file handles."""
        self._episodes_file.close()
        self._training_file.close()
        self._p_net_file.close()
        self._supp_file.close()


class CheckpointManager:
    """
    Manages model checkpoints.

    Usage:
        manager.save(agent, step=1000000)
        manager.save_final(agent)
        CheckpointManager.load(agent, path)  # Static method for warm-start
    """

    def __init__(self, checkpoint_dir: Path, final_dir: Path):
        """
        Initialize checkpoint directories.

        Args:
            checkpoint_dir: Directory for periodic checkpoints
            final_dir: Directory for final model
        """
        self._checkpoint_dir = checkpoint_dir
        self._final_dir = final_dir

    def save(self, agent: "BaseAgent", step: int) -> Path:
        """
        Save checkpoint to checkpoints/step_{step}.pt

        Args:
            agent: Agent instance to checkpoint
            step: Current step number

        Returns:
            Path to saved checkpoint
        """
        state_dict = agent.get_state_dict()
        state_dict["step"] = step

        path = self._checkpoint_dir / f"step_{step}.pt"
        torch.save(state_dict, path)
        return path

    def save_final(self, agent: "BaseAgent") -> Path:
        """
        Save final model to final/model.pt

        Args:
            agent: Agent instance to save

        Returns:
            Path to saved final model
        """
        state_dict = agent.get_state_dict()

        path = self._final_dir / "model.pt"
        torch.save(state_dict, path)
        return path

    @staticmethod
    def load(agent: "BaseAgent", path: Path) -> None:
        """
        Load weights into agent from checkpoint file.

        Args:
            agent: Agent instance to load weights into
            path: Path to checkpoint file (.pt)
        """
        state_dict = torch.load(path, map_location="cpu")
        # Remove 'step' key if present (not needed for loading)
        state_dict.pop("step", None)
        agent.load_state_dict(state_dict)
