"""
Gymnasium wrapper that cycles through MinAtar environments without leaking
task identity to the agent.

Author: Andrew Westfall
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import gymnasium
from gymnasium import spaces

# Register MinAtar environments with gymnasium
# This must be done before calling gymnasium.make('MinAtar/...')
#
# Note: We use v0 environments for consistent 6-action space across all games.
# v1 environments use minimal action sets which vary per game.
# Gymnasium may show deprecation warnings suggesting v1 - these can be ignored
# as we intentionally use v0 for action space consistency (matching PT-DQN paper).

try:
    from minatar.gym import register_envs

    register_envs()
    MINATAR_AVAILABLE = True
except ImportError:
    MINATAR_AVAILABLE = False


class ContinualEnvManager(gymnasium.Env):
    """
    A continual RL environment manager that cycles through multiple MinAtar
    environments with step-based switching.

    The manager presents a unified gymnasium interface with:
    - Padded observations to a common shape (10, 10, 6)
    - Unified action space (Discrete(6))
    - Automatic environment switching every N steps
    - No task identity information leaked to the agent

    Attributes:
        current_env_name: Name of the current environment
        current_env_index: Index of current environment in cycle
        steps_in_current_env: Steps since last environment switch
        total_steps: Total steps taken across all environments
        episodes_completed: Total episodes completed across all environments
        current_episode_return: Cumulative reward in current episode
        current_episode_length: Steps taken in current episode
        switch_history: List of (step, env_name) tuples for each switch

    """

    # Default environment cycle order
    DEFAULT_ENV_NAMES = ["Asterix-v0", "Breakout-v0", "SpaceInvaders-v0"]

    # Default padded observation shape (max channels across all MinAtar envs)
    DEFAULT_PADDED_SHAPE = (10, 10, 6)

    def __init__(
            self,
            env_names: Optional[List[str]] = None,
            switch_interval: int = 500_000,
            master_seed: int = 42,
            padded_obs_shape: Tuple[int, int, int] = None,
    ):
        """
        Initialize the Continual Environment Manager.

        Environments are NOT created here (lazy initialization on first reset()).

        Args:
            env_names: List of MinAtar environment IDs in cycle order.
                      Default: ["Asterix-v0", "Breakout-v0", "SpaceInvaders-v0"]
            switch_interval: Number of steps between environment switches.
                            Default: 500,000 (matches PT-DQN)
            master_seed: Base seed for reproducibility. Actual environment seed
                        is computed as master_seed + total_switch_count.
                        Default: 42
            padded_obs_shape: Target shape for observation padding.
                             Default: (10, 10, 6)
        """
        super().__init__()

        # Configuration (immutable after init)
        self._env_names: List[str] = env_names if env_names is not None else self.DEFAULT_ENV_NAMES.copy()
        self._switch_interval: int = switch_interval
        self._master_seed: int = master_seed
        self._padded_obs_shape: Tuple[int, int, int] = (
            padded_obs_shape if padded_obs_shape is not None else self.DEFAULT_PADDED_SHAPE
        )

        # Validate configuration
        if len(self._env_names) == 0:
            raise ValueError("env_names must contain at least one environment")
        if self._switch_interval <= 0:
            raise ValueError("switch_interval must be positive")

        # Environment state (lazy initialization)
        self._current_env: Optional[gymnasium.Env] = None
        self._current_env_idx: int = 0
        self._initialized: bool = False

        # Counters
        self._total_steps: int = 0
        self._steps_in_current_env: int = 0
        self._total_switches: int = 0
        self._episodes_completed: int = 0

        # Episode tracking
        self._current_episode_return: float = 0.0
        self._current_episode_length: int = 0

        # History
        self._switch_history: List[Tuple[int, str]] = []

        # Define spaces (these are static)
        self._observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=self._padded_obs_shape,
            dtype=np.float32,
        )
        self._action_space = spaces.Discrete(6)

    # =========================================================================
    # Gymnasium Interface
    # =========================================================================

    @property
    def observation_space(self) -> spaces.Box:
        """Returns unified observation space: Box(0, 1, padded_obs_shape, float32)"""
        return self._observation_space

    @property
    def action_space(self) -> spaces.Discrete:
        """Returns unified action space: Discrete(6)"""
        return self._action_space

    def reset(
            self,
            *,
            seed: Optional[int] = None,
            options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the current environment (or initialize if first call).

        Does NOT trigger environment switch regardless of step count.
        Switching is determined solely by step count in step().

        Args:
            seed: If provided, used for this reset only (does not affect
                  master_seed or future environment creation)
            options: Additional options passed to underlying environment

        Returns:
            observation: Padded observation array of shape padded_obs_shape
            info: Dictionary containing environment metadata
        """
        # Lazy initialization on first reset
        if not self._initialized:
            self._initialized = True
            self._current_env_idx = 0
            self._current_env = self._create_environment(self._env_names[0])
            # Record initial environment in switch history
            self._switch_history.append((0, self._env_names[0]))

        # Reset episode counters
        self._current_episode_return = 0.0
        self._current_episode_length = 0

        # Determine seed to use
        # Use provided seed, or calculate from master_seed + switches
        reset_seed = seed if seed is not None else self._get_current_seed()

        # Reset underlying environment
        obs, base_info = self._current_env.reset(seed=reset_seed, options=options)

        # Pad observation (also converts bool to float32)
        padded_obs = self._pad_observation(obs)

        # Build info dict
        info = self._build_info_dict(base_info)

        return padded_obs, info

    def step(
            self,
            action: int,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the current environment.

        May trigger environment switch if step count reaches switch_interval.
        On switch, the episode is truncated (not terminated) to allow proper
        bootstrapping in the learning algorithm.

        Args:
            action: Action to take (must be valid for Discrete(6))

        Returns:
            observation: Padded observation array
            reward: Raw reward from environment (unscaled)
            terminated: True if episode ended naturally
            truncated: True if episode cut short (switch or time limit)
            info: Dictionary containing metadata and switch information

        Raises:
            RuntimeError: If called before reset()
        """
        if not self._initialized:
            raise RuntimeError(
                "Environment not initialized. Call reset() before step()."
            )

        # Execute step in underlying environment
        obs, reward, terminated, truncated, base_info = self._current_env.step(action)

        # Update counters
        self._total_steps += 1
        self._steps_in_current_env += 1
        self._current_episode_return += reward
        self._current_episode_length += 1

        # Track if this was a natural truncation (before we potentially modify truncated)
        natural_truncation = truncated

        # Check for episode end (natural)
        episode_ended = terminated or truncated

        # Check switch condition
        switch_occurred = False
        prev_env = None
        new_env = None

        if self._should_switch():
            switch_occurred = True
            prev_env = self._env_names[self._current_env_idx]

            # Execute switch
            self._destroy_current_environment()
            self._current_env_idx = (self._current_env_idx + 1) % len(self._env_names)
            self._steps_in_current_env = 0
            self._total_switches += 1

            new_env = self._env_names[self._current_env_idx]
            self._current_env = self._create_environment(new_env)

            # Record new environment in history (just the new one, not the old)
            self._switch_history.append((self._total_steps, new_env))

            # Set truncated if not already terminated
            # (terminated takes precedence - no need to bootstrap if truly done)
            if not terminated:
                truncated = True
                episode_ended = True

        # Update episodes completed if episode ended
        if episode_ended:
            self._episodes_completed += 1

        # Pad observation
        padded_obs = self._pad_observation(obs)

        # Build info dict
        info = self._build_info_dict(
            base_info,
            switch_occurred=switch_occurred,
            natural_truncation=natural_truncation,
            prev_env=prev_env,
            new_env=new_env,
        )

        return padded_obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Clean up current environment if one exists."""
        if self._current_env is not None:
            self._current_env.close()
            self._current_env = None
        self._initialized = False

    def render(self):
        """Render the current environment (if supported)."""
        if self._current_env is not None:
            return self._current_env.render()
        return None

    # =========================================================================
    # Metadata Properties (Read-Only)
    # =========================================================================

    @property
    def current_env_name(self) -> Optional[str]:
        """Name of current environment, or None if not initialized."""
        if not self._initialized:
            return None
        return self._env_names[self._current_env_idx]

    @property
    def current_env_index(self) -> int:
        """Index of current environment in cycle (0, 1, or 2 for default config)."""
        return self._current_env_idx

    @property
    def steps_in_current_env(self) -> int:
        """Steps taken since last environment switch."""
        return self._steps_in_current_env

    @property
    def total_steps(self) -> int:
        """Total steps taken across all environments."""
        return self._total_steps

    @property
    def episodes_completed(self) -> int:
        """Total episodes completed across all environments."""
        return self._episodes_completed

    @property
    def current_episode_return(self) -> float:
        """Cumulative reward in current episode."""
        return self._current_episode_return

    @property
    def current_episode_length(self) -> int:
        """Steps taken in current episode."""
        return self._current_episode_length

    @property
    def switch_history(self) -> List[Tuple[int, str]]:
        """
        List of (step_number, env_name) for each switch event.

        Note: Returns a copy to prevent external modification.
        """
        return self._switch_history.copy()

    @property
    def switch_interval(self) -> int:
        """Number of steps between environment switches."""
        return self._switch_interval

    @property
    def num_environments(self) -> int:
        """Number of environments in the cycle."""
        return len(self._env_names)

    @property
    def env_names(self) -> List[str]:
        """List of environment names in cycle order (copy)."""
        return self._env_names.copy()

    # =========================================================================
    # Internal Methods
    # =========================================================================

    def _create_environment(self, env_name: str) -> gymnasium.Env:
        """
        Create a new MinAtar environment instance using gymnasium.

        Uses sticky actions (p=0.1) matching the MinAtar paper defaults.
        """
        if not MINATAR_AVAILABLE:
            raise ImportError(
                "MinAtar is not installed. Install with: pip install minatar"
            )

        full_id = f"MinAtar/{env_name}"
        # MinAtar v0 envs use sticky_action_prob=0.1 by default. I'm making it explicit anyways
        env = gymnasium.make(full_id, sticky_action_prob=0.1)
        return env

    def _destroy_current_environment(self) -> None:
        """Close and dereference current environment."""
        if self._current_env is not None:
            self._current_env.close()
            self._current_env = None

    def _should_switch(self) -> bool:
        """
        Check if switch condition is met.

        Switch occurs when steps_in_current_env reaches switch_interval.
        """
        return self._steps_in_current_env >= self._switch_interval

    def _get_current_seed(self) -> int:
        """
        Calculate seed for current environment.

        Formula: master_seed + total_switches

        This ensures:
        - First Asterix gets seed master_seed
        - First Breakout gets seed master_seed + 1
        - First SpaceInvaders gets seed master_seed + 2
        - Second Asterix gets seed master_seed + 3
        - etc.
        """
        return self._master_seed + self._total_switches

    def _pad_observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Pad observation to unified shape by adding zero channels.

        Also converts from bool dtype (used by MinAtar) to float32.

        Args:
            obs: Original observation of shape (10, 10, n_channels)
                 where n_channels <= padded_obs_shape[2]

        Returns:
            Padded observation of shape padded_obs_shape as float32
        """
        # If already correct shape, just ensure float32
        if obs.shape == self._padded_obs_shape:
            return obs.astype(np.float32)

        # Create zero-padded array
        padded = np.zeros(self._padded_obs_shape, dtype=np.float32)

        # Copy original channels (converting bool to float32)
        n_channels = obs.shape[2]
        padded[:, :, :n_channels] = obs.astype(np.float32)

        return padded

    def _build_info_dict(
            self,
            base_info: Dict[str, Any],
            switch_occurred: bool = False,
            natural_truncation: bool = False,
            prev_env: Optional[str] = None,
            new_env: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Construct info dictionary with all metadata.

        Args:
            base_info: Info dict from underlying environment
            switch_occurred: Whether an environment switch happened this step
            natural_truncation: Whether a natural truncation occurred
            prev_env: Previous environment name (if switch occurred)
            new_env: New environment name (if switch occurred)

        Returns:
            Merged info dictionary with manager metadata
        """
        # Start with base info from underlying environment
        info = dict(base_info) if base_info else {}

        # Add manager metadata
        info["env_name"] = self._env_names[self._current_env_idx]
        info["env_index"] = self._current_env_idx
        info["total_steps"] = self._total_steps

        # Add truncation info if applicable
        if natural_truncation:
            info["natural_truncation"] = True
            info["TimeLimit.truncated"] = True

        # Add switch info if applicable
        if switch_occurred:
            info["switch_occurred"] = True
            info["prev_env"] = prev_env
            info["new_env"] = new_env
            info["TimeLimit.truncated"] = True  # Gymnasium convention

            # If both natural and switch truncation, both flags are True
            if natural_truncation:
                info["natural_truncation"] = True

        return info

    # =========================================================================
    # String Representations
    # =========================================================================

    def __repr__(self) -> str:
        return (
            f"ContinualEnvManager("
            f"envs={self._env_names}, "
            f"switch_interval={self._switch_interval}, "
            f"current_env={self.current_env_name}, "
            f"total_steps={self._total_steps})"
        )

    def __str__(self) -> str:
        if not self._initialized:
            return "ContinualEnvManager(not initialized)"
        return (
            f"ContinualEnvManager: {self.current_env_name} "
            f"[step {self._total_steps}, "
            f"{self._steps_in_current_env}/{self._switch_interval} until switch]"
        )