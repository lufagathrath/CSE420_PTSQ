"""
Stream-Q agent (Elsayed, Vasan & Mahmood, 2024).

Author: Adapted from official implementation by Andrew Westfall
"""

from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn

from agents.base_agent import BaseAgent
from networks.models import CNN_StreamQ
from stream_utils.optim import ObGD
from stream_utils.sparse_init import sparse_init


class StreamQAgent(BaseAgent):
    """
    Stream-Q(λ) agent for streaming deep reinforcement learning.

    Uses Watkin's Q(λ) with eligibility traces, ObGD optimizer for stable
    updates, and running normalization for observations and rewards.

    Key features:
    - No replay buffer (single-sample updates)
    - No target network
    - Eligibility traces reset on non-greedy actions and episode boundaries
    - LayerNorm network architecture for stability
    - Sparse initialization for sample efficiency

    Reference: Algorithm 8 (Stream Q(λ)) in the Stream-Q paper
    """

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        device: torch.device,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        lamda: float = 0.8,  # λ for eligibility traces (spelled as in original)
        lr: float = 1.0,
        kappa: float = 2.0,
    ):
        """
        Initialize Stream-Q agent.

        Args:
            in_channels: Number of input channels (6 for padded MinAtar)
            num_actions: Size of action space (6 for MinAtar)
            device: Torch device for computation
            gamma: Discount factor (default: 0.99)
            epsilon: Exploration rate for epsilon-greedy (default: 0.1)
            lamda: Eligibility trace decay parameter λ (default: 0.8)
            lr: Learning rate for ObGD optimizer (default: 1.0)
            kappa: Scaling factor for ObGD step-size adjustment (default: 2.0)
        """
        self.device = device
        self.num_actions = num_actions

        # Hyperparameters
        self.gamma = gamma
        self.lamda = lamda
        self.epsilon = epsilon

        # Network with LayerNorm and LeakyReLU
        self.network = CNN_StreamQ(in_channels, num_actions).to(device)

        # Apply sparse initialization (90% sparsity as per paper)
        self._apply_sparse_init()

        # ObGD optimizer (handles eligibility traces internally)
        self.optimizer = ObGD(
            list(self.network.parameters()),
            lr=lr,
            gamma=gamma,
            lamda=lamda,
            kappa=kappa,
        )

        # Observation normalization state (Welford's algorithm)
        self._obs_count: int = 0
        self._obs_mean: Optional[np.ndarray] = None
        self._obs_var_sum: Optional[np.ndarray] = None  # Sum of squared differences

        # Reward scaling state (return-based variance, Algorithm 5)
        self._return_estimate: float = 0.0
        self._return_count: int = 0
        self._return_mean: float = 0.0
        self._return_var_sum: float = 0.0

        # Action tracking for trace reset
        self._last_action_was_nongreedy: bool = False
        self._cached_normalized_obs: Optional[np.ndarray] = None

        # Metric accumulators
        self._td_errors: List[float] = []

        # ObGD diagnostic accumulators (reset after get_supplementary_metrics() call)
        self._trace_norms: List[float] = []
        self._effective_lrs: List[float] = []

    def _apply_sparse_init(self) -> None:
        """Apply sparse initialization to network weights (90% sparsity)."""
        def init_weights(m):
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                sparse_init(m.weight, sparsity=0.9)
                m.bias.data.fill_(0.0)

        self.network.apply(init_weights)

    def _normalize_obs(self, obs: np.ndarray, update_stats: bool = True) -> np.ndarray:
        """
        Normalize observation using running mean and variance (Welford's algorithm).

        Implements Algorithm 6 (NormalizeObservation) from Stream-Q paper.

        Args:
            obs: Raw observation array
            update_stats: Whether to update running statistics

        Returns:
            Normalized observation
        """
        # Initialize on first observation
        if self._obs_mean is None:
            self._obs_mean = np.zeros_like(obs, dtype=np.float64)
            self._obs_var_sum = np.zeros_like(obs, dtype=np.float64)

        if update_stats:
            self._obs_count += 1
            delta = obs - self._obs_mean
            self._obs_mean += delta / self._obs_count
            delta2 = obs - self._obs_mean
            self._obs_var_sum += delta * delta2

        # Compute variance (use n-1 for unbiased estimate, minimum 1 to avoid division by zero)
        if self._obs_count >= 2:
            variance = self._obs_var_sum / (self._obs_count - 1)
        else:
            variance = np.ones_like(self._obs_mean)

        # Normalize
        normalized = (obs - self._obs_mean) / np.sqrt(variance + 1e-8)
        return normalized.astype(np.float32)

    def _scale_reward(self, reward: float, done: bool) -> float:
        """
        Scale reward using running return variance estimate.

        Implements Algorithm 5 (ScaleReward) from Stream-Q paper.
        Uses the discounted return estimate to compute variance for scaling.

        Args:
            reward: Raw reward from environment
            done: Whether episode terminated

        Returns:
            Scaled reward
        """
        # Update running return estimate: u = γ(1-T)u + r
        self._return_estimate = self.gamma * (1 - float(done)) * self._return_estimate + reward

        # Update variance estimate using Welford's algorithm
        self._return_count += 1
        delta = self._return_estimate - self._return_mean
        self._return_mean += delta / self._return_count
        delta2 = self._return_estimate - self._return_mean
        self._return_var_sum += delta * delta2

        # Compute variance
        if self._return_count >= 2:
            variance = self._return_var_sum / (self._return_count - 1)
        else:
            variance = 1.0

        # Scale reward by standard deviation
        scaled = reward / np.sqrt(variance + 1e-8)
        return scaled

    def act(self, observation: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy.

        Normalizes observation, computes Q-values, and selects action.
        Tracks whether action was non-greedy for eligibility trace reset.

        Args:
            observation: Environment observation, shape (H, W, C) as float32

        Returns:
            Selected action (integer)
        """
        # Normalize observation and cache for step()
        normalized_obs = self._normalize_obs(observation, update_stats=True)
        self._cached_normalized_obs = normalized_obs

        # Convert HWC -> CHW and to tensor (use ascontiguousarray for zero-copy when possible)
        obs_chw = np.ascontiguousarray(np.moveaxis(normalized_obs, 2, 0), dtype=np.float32)
        obs_tensor = torch.as_tensor(obs_chw, device=self.device)

        # Compute Q-values
        with torch.no_grad():
            q_values = self.network.q(obs_tensor)

        greedy_action = torch.argmax(q_values).item()

        # Epsilon-greedy action selection
        if np.random.random() < self.epsilon:
            random_action = np.random.randint(self.num_actions)
            # Non-greedy only if random action differs from greedy
            self._last_action_was_nongreedy = (random_action != greedy_action)
            return random_action
        else:
            self._last_action_was_nongreedy = False
            return greedy_action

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
        Process one environment transition with streaming update.

        Implements the Stream Q(λ) update from Algorithm 8:
        1. Normalize observations and scale reward
        2. Compute TD error
        3. Update network using ObGD with eligibility traces

        Args:
            obs: Observation before action (HWC format)
            action: Action taken
            next_obs: Observation after action (HWC format)
            reward: Raw reward received (logged for metrics, then scaled for learning)
            done: Whether episode ended
            step_num: Current step number (0-indexed)
        """
        # Use cached normalized obs from act(), normalize next_obs
        if self._cached_normalized_obs is not None:
            normalized_obs = self._cached_normalized_obs
        else:
            # Fallback if act() wasn't called (shouldn't happen in normal use)
            normalized_obs = self._normalize_obs(obs, update_stats=False)

        normalized_next_obs = self._normalize_obs(next_obs, update_stats=False)

        # Scale reward for learning (using return-based variance)
        scaled_reward = self._scale_reward(reward, done)

        # Convert to tensors (HWC -> CHW, use ascontiguousarray for zero-copy when possible)
        obs_chw = np.ascontiguousarray(np.moveaxis(normalized_obs, 2, 0), dtype=np.float32)
        next_obs_chw = np.ascontiguousarray(np.moveaxis(normalized_next_obs, 2, 0), dtype=np.float32)

        obs_tensor = torch.as_tensor(obs_chw, device=self.device)
        next_obs_tensor = torch.as_tensor(next_obs_chw, device=self.device)
        reward_tensor = torch.tensor(scaled_reward, dtype=torch.float32, device=self.device)
        done_mask = torch.tensor(0.0 if done else 1.0, dtype=torch.float32, device=self.device)

        # Compute Q(s, a)
        q_values = self.network.q(obs_tensor)
        q_sa = q_values[action]

        # Compute max Q(s', a') for TD target
        with torch.no_grad():
            next_q_values = self.network.q(next_obs_tensor)
            max_next_q = torch.max(next_q_values)

        # TD target: r + γ * max_a' Q(s', a') * (1 - done)
        td_target = reward_tensor + self.gamma * max_next_q * done_mask

        # TD error: δ = target - Q(s, a)
        delta = td_target - q_sa

        # Store |δ| for metrics
        self._td_errors.append(abs(delta.item()))

        # Compute gradient for eligibility trace accumulation
        # We compute gradient of -Q(s,a) because we want ∇Q, and backward computes -∇(-Q) = ∇Q
        self.optimizer.zero_grad()
        (-q_sa).backward()

        # Update using ObGD (handles eligibility traces internally)
        # Reset traces on non-greedy action or episode end (Watkin's Q(λ))
        self.optimizer.step(
            delta.item(),
            reset=(done or self._last_action_was_nongreedy),
        )

        # === ObGD Diagnostic Tracking (after optimizer step) ===
        self._trace_norms.append(self.optimizer.get_trace_norm())
        self._effective_lrs.append(self.optimizer.get_effective_lr())

        # Clear cached observation
        self._cached_normalized_obs = None

    def get_training_metrics(self) -> Dict[str, float]:
        """
        Return aggregated training metrics and reset accumulators.

        Returns dict with:
        - td_error_mean: Mean |TD error| since last call
        - td_error_max: Max |TD error| since last call
        """
        metrics = {}

        # TD errors
        if self._td_errors:
            metrics["td_error_mean"] = sum(self._td_errors) / len(self._td_errors)
            metrics["td_error_max"] = max(self._td_errors)
        else:
            metrics["td_error_mean"] = float('nan')
            metrics["td_error_max"] = float('nan')

        # Reset accumulators
        self._td_errors = []

        return metrics

    def get_supplementary_metrics(self) -> Dict[str, float]:
        """
        Return diagnostic metrics for training_supp.csv.

        Stream-Q has no T-Net/P-Net, so those metrics are NaN.
        ObGD metrics provide baseline for "healthy" trace behavior.
        """
        metrics = {}

        # T-Net / P-Net metrics: N/A for Stream-Q
        metrics['t_net_q_mean'] = float('nan')
        metrics['t_net_q_max'] = float('nan')
        metrics['p_net_q_mean'] = float('nan')
        metrics['p_net_q_max'] = float('nan')
        metrics['t_contribution_ratio'] = float('nan')
        metrics['pt_agreement_rate'] = float('nan')
        metrics['t_action_agreement_rate'] = float('nan')
        metrics['p_action_agreement_rate'] = float('nan')
        metrics['t_net_weight_norm'] = float('nan')
        metrics['p_net_weight_norm'] = float('nan')
        metrics['t_net_grad_norm'] = float('nan')

        # ObGD metrics
        if self._trace_norms:
            metrics['trace_norm_mean'] = float(np.mean(self._trace_norms))
            metrics['trace_norm_max'] = float(np.max(self._trace_norms))
            metrics['effective_lr_mean'] = float(np.mean(self._effective_lrs))
            metrics['effective_lr_min'] = float(np.min(self._effective_lrs))
        else:
            metrics['trace_norm_mean'] = float('nan')
            metrics['trace_norm_max'] = float('nan')
            metrics['effective_lr_mean'] = float('nan')
            metrics['effective_lr_min'] = float('nan')

        # Clear accumulators
        self._trace_norms.clear()
        self._effective_lrs.clear()

        return metrics

    def get_state_dict(self) -> Dict[str, Any]:
        """
        Return network weights for checkpointing.

        Note: Normalization statistics are intentionally NOT saved.
        This maintains the streaming paradigm where statistics are
        built up from scratch during deployment.
        """
        return {
            "q_net": self.network.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """
        Load network weights from checkpoint.

        Note: Only loads network weights, not normalization statistics
        or optimizer state. This is intentional for warm-start scenarios.
        """
        self.network.load_state_dict(state_dict["q_net"])
