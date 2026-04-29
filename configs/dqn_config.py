"""
DQN-specific configuration.
"""

from dataclasses import dataclass

from configs.base_config import BaseAgentConfig


@dataclass
class DQNConfig(BaseAgentConfig):
    """
    Configuration for the standard DQN agent.

    Uses a single Q-network with a target network for stable training.
    """
    gamma: float = 0.99
    epsilon: float = 0.1
    lr: float = 1e-4
    batch_size: int = 64
    target_update_interval: int = 1000
    replay_size: int = 100000
