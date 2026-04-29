"""
PT-Stream-Q-specific configuration.

Final tuned configuration (Section III-D of paper).
"""

from dataclasses import dataclass
from typing import Optional

from configs.base_config import BaseAgentConfig


@dataclass
class PTStreamQConfig(BaseAgentConfig):
    """
    Configuration for the PT-Stream-Q (Permanent-Transient Stream-Q) agent.

    Combines PT-DQN's permanent-transient architecture with Stream-Q's
    streaming learning techniques:
    - Q(s,a) = P(s,a) + T(s,a) (additive decomposition)
    - T-Net: Streaming updates with ObGD and eligibility traces
    - P-Net: Periodic distillation from T-Net

    Final tuned configuration (Section III-D of paper).
    """
    gamma: float = 0.99
    lambda_trace: float = 0.3           # Eligibility trace decay
    t_net_lr: float = 1.0               # T-Net ObGD step size
    t_net_kappa: float = 0.5            # T-Net ObGD scaling factor
    p_net_lr: float = 1e-7              # P-Net SGD learning rate
    t_net_decay: float = 0.95           # T-Net weight decay after distillation
    distillation_interval: int = 65000  # Steps between P-Net updates
    pm_buffer_size: int = 50000         # Permanent memory buffer size
    distillation_batch_size: int = 64   # Batch size for P-Net training
    epsilon_start: float = 1.0          # Initial exploration rate
    epsilon_end: float = 0.01           # Final exploration rate
    epsilon_decay_fraction: float = 0.10  # Fraction of interval for decay
    epsilon_fixed: bool = True          # If True, use fixed epsilon=0.1
    sparse_init_sparsity: float = 0.9   # T-Net sparse initialization
    freeze_p_net_at_step: Optional[int] = None  # Step to freeze P-Net (None = never freeze)
