"""
PT-DQN-specific configuration.
"""

from dataclasses import dataclass
from typing import Optional

from configs.base_config import BaseAgentConfig


@dataclass
class PTDQNConfig(BaseAgentConfig):
    """
    Configuration for the PT-DQN (Permanent-Transient DQN) agent.

    Uses two networks:
    - T-Net (Transient): Learns new information, periodically decayed
    - P-Net (Permanent): Accumulates knowledge distilled from T-Net
    """
    gamma: float = 0.99
    epsilon: float = 0.1
    lr_p: float = 1e-8          # P-Net learning rate (SGD)
    lr_t: float = 1e-4          # T-Net learning rate (Adam)
    batch_size: int = 64
    update_interval: int = 50000    # P-Net distillation interval
    decay: float = 0.75             # T-Net weight decay after distillation
    target_update_interval: int = 1000
    replay_size: int = 100000
    freeze_p_net_at_step: Optional[int] = None  # Step to freeze P-Net (None = never freeze)
    ignore_p_net_in_loss: bool = False          # Ablation: exclude P-Net from T-Net loss
    constant_p_value: Optional[float] = None    # Ablation: replace P-Net with fixed constant
