"""
Base config dataclasses and CLI override parsing.
"""

from dataclasses import dataclass, asdict, fields, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, get_origin, get_args
import json


def parse_value(value_str: str, target_type: Type) -> Any:
    """
    Convert a string value to the target type.

    Args:
        value_str: String value from command line
        target_type: Target Python type to convert to

    Returns:
        Converted value

    Raises:
        ValueError: If conversion fails
    """
    # Handle Optional types (e.g., Optional[str] -> str)
    origin = get_origin(target_type)
    if origin is type(None):
        return None

    # Handle Optional[X] which is Union[X, None]
    if origin is not None:
        args = get_args(target_type)
        # Filter out NoneType to get the actual type
        non_none_args = [a for a in args if a is not type(None)]
        if non_none_args:
            target_type = non_none_args[0]

    # Boolean parsing (case-insensitive)
    if target_type is bool:
        lower_val = value_str.lower()
        if lower_val in {"true", "1", "yes"}:
            return True
        elif lower_val in {"false", "0", "no"}:
            return False
        else:
            raise ValueError(
                f"Invalid boolean value: '{value_str}'. "
                f"Valid values: true, false, 1, 0, yes, no (case-insensitive)"
            )

    # Integer parsing
    if target_type is int:
        return int(value_str)

    # Float parsing
    if target_type is float:
        return float(value_str)

    # String - return as-is
    if target_type is str:
        return value_str

    # Fallback: try direct conversion
    return target_type(value_str)


def parse_overrides(override_list: List[str], config_class: Type) -> Dict[str, Any]:
    """
    Parse a list of 'key=value' override strings into a dict.

    Args:
        override_list: List of strings like ["key=value", "key2=value2"]
        config_class: Target dataclass type for type information

    Returns:
        Dict of parsed overrides

    Raises:
        ValueError: If field not found or value conversion fails
    """
    if not override_list:
        return {}

    # Get field names and types from the dataclass
    field_info = {f.name: f.type for f in fields(config_class)}
    valid_fields = list(field_info.keys())

    overrides = {}
    for override_str in override_list:
        # Split on first '=' only (value might contain '=')
        if "=" not in override_str:
            raise ValueError(
                f"Invalid override format: '{override_str}'. Expected 'key=value'"
            )

        key, value_str = override_str.split("=", 1)
        key = key.strip()
        value_str = value_str.strip()

        # Check if field exists
        if key not in field_info:
            raise ValueError(
                f"Unknown config field: '{key}'. Valid fields: {valid_fields}"
            )

        # Get the target type and parse the value
        target_type = field_info[key]
        try:
            overrides[key] = parse_value(value_str, target_type)
        except Exception as e:
            raise ValueError(
                f"Failed to parse '{key}={value_str}': {e}"
            )

    return overrides


@dataclass
class BaseAgentConfig:
    """
    Base configuration for all agents.

    Contains fields common to ALL agents. Agent-specific configs
    should inherit from this class.
    """
    gamma: float = 0.99

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        """
        Create instance from dictionary, ignoring extra keys.

        Args:
            d: Dictionary with configuration values

        Returns:
            New instance of the config class
        """
        # Get valid field names for this class
        valid_fields = {f.name for f in fields(cls)}
        # Filter dict to only include valid fields
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_file(cls, path: Path):
        """
        Load configuration from a JSON file.

        Args:
            path: Path to JSON config file

        Returns:
            New instance of the config class
        """
        with open(path, "r") as f:
            data = json.load(f)

        # If the file has nested structure (training/agent), extract agent section
        if "agent" in data and isinstance(data["agent"], dict):
            data = data["agent"]

        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        """
        Save configuration to a JSON file.

        Args:
            path: Path to save JSON config file
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def with_overrides(self, **kwargs):
        """
        Return a new instance with specified fields replaced.

        Args:
            **kwargs: Field names and new values

        Returns:
            New instance with overridden values
        """
        current = self.to_dict()
        current.update(kwargs)
        return self.__class__.from_dict(current)


@dataclass
class TrainingConfig:
    """
    Configuration for training parameters (non-agent specific).

    These are the parameters that control the training loop itself,
    not the agent's learning algorithm.
    """
    agent: str = "pt_stream_q"
    seed: int = 0
    total_steps: int = 5000000
    switch_interval: int = 500000
    log_interval: int = 1000
    print_interval: int = 10000
    checkpoint_interval: int = 1000000
    experiment_dir: str = "experiments"
    load_model: Optional[str] = None
    env_names: List[str] = field(default_factory=lambda: ["Asterix-v0", "Breakout-v0", "SpaceInvaders-v0"])

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        """
        Create instance from dictionary, ignoring extra keys.

        Args:
            d: Dictionary with configuration values

        Returns:
            New instance of TrainingConfig
        """
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_file(cls, path: Path):
        """
        Load configuration from a JSON file.

        Args:
            path: Path to JSON config file

        Returns:
            New instance of TrainingConfig
        """
        with open(path, "r") as f:
            data = json.load(f)

        # If the file has nested structure, extract training section
        if "training" in data and isinstance(data["training"], dict):
            data = data["training"]

        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        """
        Save configuration to a JSON file.

        Args:
            path: Path to save JSON config file
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def with_overrides(self, **kwargs):
        """
        Return a new instance with specified fields replaced.

        Args:
            **kwargs: Field names and new values

        Returns:
            New instance with overridden values
        """
        current = self.to_dict()
        current.update(kwargs)
        return self.__class__.from_dict(current)
