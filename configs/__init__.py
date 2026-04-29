"""
Dataclass-based configuration for all agents.
"""

from typing import Dict, Type

from configs.base_config import (
    BaseAgentConfig,
    TrainingConfig,
    parse_value,
    parse_overrides,
)
from configs.dqn_config import DQNConfig
from configs.pt_dqn_config import PTDQNConfig
from configs.stream_q_config import StreamQConfig
from configs.pt_stream_q_config import PTStreamQConfig


# Mapping from agent names to their config classes
AGENT_CONFIG_MAP: Dict[str, Type[BaseAgentConfig]] = {
    "dqn": DQNConfig,
    "pt_dqn": PTDQNConfig,
    "stream_q": StreamQConfig,
    "pt_stream_q": PTStreamQConfig,
}


def get_config_class(agent_name: str) -> Type[BaseAgentConfig]:
    """
    Get the configuration class for a given agent name.

    Args:
        agent_name: Name of the agent (e.g., "dqn", "pt_stream_q")

    Returns:
        Configuration class for the agent

    Raises:
        ValueError: If agent_name is not recognized
    """
    if agent_name not in AGENT_CONFIG_MAP:
        valid_agents = list(AGENT_CONFIG_MAP.keys())
        raise ValueError(
            f"Unknown agent: '{agent_name}'. Valid agents: {valid_agents}"
        )
    return AGENT_CONFIG_MAP[agent_name]


__all__ = [
    # Base classes
    "BaseAgentConfig",
    "TrainingConfig",
    # Agent configs
    "DQNConfig",
    "PTDQNConfig",
    "StreamQConfig",
    "PTStreamQConfig",
    # Helpers
    "parse_value",
    "parse_overrides",
    "get_config_class",
    "AGENT_CONFIG_MAP",
]
