"""
Abstract base class defining the agent interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class BaseAgent(ABC):
    """
    Abstract base class for RL agents.

    Agents own their networks, optimizers, and replay buffers.
    The training loop only needs to call act() and step().
    """

    @abstractmethod
    def act(self, observation: np.ndarray) -> int:
        """
        Select an action given the current observation.

        Args:
            observation: Environment observation, shape (H, W, C) as float32

        Returns:
            action: Selected action (integer)
        """
        pass

    @abstractmethod
    def step(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_num: int,
    ) -> None:
        """
        Process one environment transition.

        Handles storage, training, and any periodic updates.

        Args:
            obs: Observation before action
            action: Action taken
            next_obs: Observation after action
            reward: Reward received
            done: Whether episode terminated
            step_num: Current step number (0-indexed)
        """
        pass

    @abstractmethod
    def get_training_metrics(self) -> Dict[str, float]:
        """
        Return aggregated training metrics and reset internal accumulators.

        Called periodically by training loop (e.g., every 1000 steps).
        Returns dict with agent-specific metrics. Keys vary by agent:
        - DQN: returns 'loss' (single Q-net training loss)
        - PT-DQN / PT-Stream-Q: returns 't_net_loss' (T-Net loss); 'p_net_loss'
          is included only when distillation occurred this window
        - All agents may include 'td_error_mean' and 'td_error_max'
        - Stream-based agents may include 'epsilon'

        train.py reads 't_net_loss' first and falls back to 'loss' so both
        conventions are supported without renaming.

        After returning, internal accumulators should be reset.
        """
        pass

    @abstractmethod
    def get_state_dict(self) -> Dict[str, Any]:
        """
        Return model weights for checkpointing.

        Should include all network state_dicts needed to resume training.
        Does NOT include optimizer state, replay buffer, or counters.
        """
        pass

    @abstractmethod
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """
        Load model weights from checkpoint.

        Used for warm-starting from a pretrained model.
        """
        pass
