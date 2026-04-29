"""
Stream-Q-specific configuration.
"""

from dataclasses import dataclass

from configs.base_config import BaseAgentConfig


@dataclass
class StreamQConfig(BaseAgentConfig):
    """
    Configuration for the Stream-Q agent.

    Uses single-sample updates with eligibility traces and ObGD optimizer.
    No replay buffer, no target network.
    """
    gamma: float = 0.99
    epsilon: float = 0.1
    lamda: float = 0.8      # Eligibility trace decay (lambda)
    lr: float = 1.0         # ObGD step size
    kappa: float = 2.0      # ObGD scaling factor
