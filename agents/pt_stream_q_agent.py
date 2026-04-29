"""
PT-Stream-Q agent. Combines the PT architecture from PT-DQN with Stream-Q's
streaming updates: Q(s,a) = P(s,a) + T(s,a).

Author: Andrew Westfall
"""

from collections import deque
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base_agent import BaseAgent
from networks.models import CNN_StreamQ_half
from stream_utils.optim import ObGD
from stream_utils.sparse_init import sparse_init


class PMBuffer:
    """
    Permanent Memory Buffer for P-Net distillation.

    Stores (raw_observation, action, P_value) tuples.
    Stores RAW observations (not normalized) to allow on-the-fly
    normalization during distillation with current statistics.

    Uses deque with maxlen for O(1) FIFO operations (instead of list.pop(0) which is O(n)).
    """

    def __init__(self, max_size: int):
        self.max_size = max_size
        # deque with maxlen automatically drops oldest items when full (O(1) vs O(n) for list.pop(0))
        self.observations = deque(maxlen=max_size)  # Raw numpy arrays (HWC format)
        self.actions = deque(maxlen=max_size)
        self.p_values = deque(maxlen=max_size)

    def store(self, obs: np.ndarray, action: int, p_value: float):
        """Store a transition. Automatically overwrites oldest if full (FIFO via deque maxlen)."""
        self.observations.append(obs.copy())  # Store copy of raw obs (HWC)
        self.actions.append(action)
        self.p_values.append(p_value)

    def get_all(self):
        """Return all stored data as numpy arrays."""
        return (
            np.array(list(self.observations), dtype=np.float32),  # Shape: (N, H, W, C)
            np.array(list(self.actions), dtype=np.int64),
            np.array(list(self.p_values), dtype=np.float32)
        )

    def clear(self):
        """Clear the buffer."""
        self.observations.clear()
        self.actions.clear()
        self.p_values.clear()

    def __len__(self):
        return len(self.observations)


class WelfordNormalizer:
    """
    Online observation normalization using Welford's algorithm.

    Maintains running mean and variance for incremental normalization.
    Reference: Stream-Q Algorithm 6
    """

    def __init__(self, epsilon: float = 1e-8):
        self.mean = None
        self.var_sum = None  # Sum of squared differences (for unbiased variance)
        self.count = 0
        self.epsilon = epsilon

    def update(self, obs: np.ndarray):
        """
        Update running statistics with new observation (HWC format).

        Uses Welford's algorithm to maintain sum of squared differences.
        Matches Stream-Q implementation exactly (lines 140-145).
        """
        obs = np.asarray(obs, dtype=np.float32)

        if self.mean is None:
            # Initialize with zeros (same shape as observation)
            self.mean = np.zeros_like(obs, dtype=np.float64)
            self.var_sum = np.zeros_like(obs, dtype=np.float64)

        self.count += 1
        delta = obs - self.mean
        self.mean += delta / self.count
        delta2 = obs - self.mean
        self.var_sum += delta * delta2

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """
        Normalize a single observation (HWC format) -> CHW format.

        Uses unbiased variance estimator (n-1 denominator).
        Matches Stream-Q implementation (lines 147-155).
        """
        obs = np.asarray(obs, dtype=np.float32)
        if self.mean is None:
            # No statistics yet, just convert to CHW
            return np.ascontiguousarray(np.moveaxis(obs, 2, 0), dtype=np.float32)

        # Compute variance with unbiased estimator (divide by n-1)
        if self.count >= 2:
            variance = self.var_sum / (self.count - 1)
        else:
            variance = np.ones_like(self.mean)

        # Normalize in HWC format
        normalized = (obs - self.mean) / (np.sqrt(variance) + self.epsilon)
        # Convert to CHW
        return np.ascontiguousarray(np.moveaxis(normalized, 2, 0), dtype=np.float32)

    def normalize_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """
        Normalize a batch of observations (N, H, W, C) -> (N, C, H, W).

        Uses unbiased variance estimator (n-1 denominator).
        """
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if self.mean is None:
            # No statistics yet, just convert to NCHW
            return np.ascontiguousarray(np.moveaxis(obs_batch, 3, 1), dtype=np.float32)

        # Compute variance with unbiased estimator (divide by n-1)
        if self.count >= 2:
            variance = self.var_sum / (self.count - 1)
        else:
            variance = np.ones_like(self.mean)

        # Normalize in NHWC format (broadcasting over batch dimension)
        normalized = (obs_batch - self.mean) / (np.sqrt(variance) + self.epsilon)
        # Convert to NCHW
        return np.ascontiguousarray(np.moveaxis(normalized, 3, 1), dtype=np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            'mean': self.mean,
            'var_sum': self.var_sum,
            'count': self.count
        }

    def load_state_dict(self, state: Dict[str, Any]):
        self.mean = state['mean']
        self.var_sum = state['var_sum']
        self.count = state['count']


class ReturnBasedRewardScaler:
    """
    Return-based variance scaling from Stream-Q (Algorithm 5).

    Scales rewards to have unit variance of returns.
    Maintains running estimate of discounted return variance.
    """

    def __init__(self, gamma: float = 0.99, epsilon: float = 1e-8):
        self.gamma = gamma
        self.epsilon = epsilon
        self.return_estimate = 0.0
        self.return_mean = 0.0      # Mean of return estimates (for Welford's algorithm)
        self.return_var_sum = 0.0   # Sum of squared differences (for Welford's algorithm)
        self.count = 0

    def scale(self, reward: float, terminal: bool) -> float:
        """
        Scale reward and update return statistics.

        Uses Welford's algorithm to track variance of discounted return estimates.
        Matches Stream-Q implementation (Algorithm 5).

        Args:
            reward: Raw reward
            terminal: True if episode ended (done OR truncated)

        Returns:
            Scaled reward
        """
        # Update return estimate: u = γ(1-T)u + r
        if terminal:
            self.return_estimate = reward
        else:
            self.return_estimate = self.gamma * self.return_estimate + reward

        # Update variance estimate using Welford's algorithm
        # (Same as Stream-Q lines 174-179)
        self.count += 1
        delta = self.return_estimate - self.return_mean
        self.return_mean += delta / self.count
        delta2 = self.return_estimate - self.return_mean
        self.return_var_sum += delta * delta2

        # Compute variance (unbiased estimator)
        if self.count >= 2:
            variance = self.return_var_sum / (self.count - 1)
        else:
            variance = 1.0

        # Scale reward by standard deviation of returns
        std = np.sqrt(variance + self.epsilon)
        return reward / std

    def state_dict(self) -> Dict[str, Any]:
        return {
            'return_estimate': self.return_estimate,
            'return_mean': self.return_mean,
            'return_var_sum': self.return_var_sum,
            'count': self.count
        }

    def load_state_dict(self, state: Dict[str, Any]):
        self.return_estimate = state['return_estimate']
        self.return_mean = state['return_mean']
        self.return_var_sum = state['return_var_sum']
        self.count = state['count']


class PTStreamQAgent(BaseAgent):
    """
    PT-Stream-Q: Hybrid agent combining PT-DQN and Stream-Q.

    Architecture:
    - Q(s,a) = P(s,a) + T(s,a)  # Additive decomposition
    - P-Net: Permanent network, learns via periodic distillation
    - T-Net: Transient network, learns via streaming (no replay, no target network)

    Key features:
    - Streaming T-Net updates with ObGD and eligibility traces
    - Periodic P-Net distillation every distillation_interval steps (default 65K)
    - Observation normalization and reward scaling
    - Sparse initialization for T-Net
    - NO target network (intentional design choice)
    """

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        device: torch.device,
        gamma: float = 0.99,
        lambda_trace: float = 0.8,
        t_net_lr: float = 1.0,
        t_net_kappa: float = 2.0,
        p_net_lr: float = 1e-8,
        t_net_decay: float = 0.75,
        distillation_interval: int = 50000,
        pm_buffer_size: int = 50000,
        distillation_batch_size: int = 64,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay_fraction: float = 0.05,
        epsilon_fixed: bool = True,
        sparse_init_sparsity: float = 0.9,
        freeze_p_net_at_step: Optional[int] = None,
    ):
        """
        Initialize PT-Stream-Q agent.

        Args:
            in_channels: Number of observation channels (6 for padded MinAtar)
            num_actions: Number of discrete actions (6 for MinAtar)
            device: torch.device for computation
            gamma: Discount factor
            lambda_trace: Eligibility trace decay
            t_net_lr: Learning rate for ObGD
            t_net_kappa: Scaling factor for ObGD
            p_net_lr: Learning rate for P-Net SGD
            t_net_decay: Decay factor applied to T-Net after distillation
            distillation_interval: Steps between P-Net distillations
            pm_buffer_size: Size of permanent memory buffer
            distillation_batch_size: Batch size for P-Net training
            epsilon_start: Starting exploration rate (1.0 = 100% random)
            epsilon_end: Minimum exploration rate (0.01 = 1% random)
            epsilon_decay_fraction: Fraction of distillation interval over which to decay epsilon (0.10 = 10%)
            epsilon_fixed: If True, use fixed epsilon=0.1 instead of decaying schedule
            sparse_init_sparsity: Sparsity for T-Net initialization (0.9 = 90% zeros)
            freeze_p_net_at_step: Step at which to freeze P-Net (None = never freeze)
        """
        self.device = device
        self.num_actions = num_actions

        # Hyperparameters
        self.gamma = gamma
        self.lambda_trace = lambda_trace
        self.t_net_decay = t_net_decay
        self.distillation_interval = distillation_interval
        self.distillation_batch_size = distillation_batch_size

        # Epsilon decay parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_fraction = epsilon_decay_fraction
        self.epsilon_decay_steps = int(distillation_interval * epsilon_decay_fraction)
        self.epsilon_fixed = epsilon_fixed

        # Networks
        self.p_net = CNN_StreamQ_half(in_channels, num_actions).to(device)
        self.t_net = CNN_StreamQ_half(in_channels, num_actions).to(device)
        # NO target network - this is intentional!

        # Apply sparse initialization to T-Net only (90% sparsity)
        self._sparse_init(self.t_net, sparsity=sparse_init_sparsity)
        # P-Net uses standard PyTorch initialization

        # Optimizers
        self.t_optimizer = ObGD(
            self.t_net.parameters(),
            lr=t_net_lr,
            gamma=gamma,
            lamda=lambda_trace,
            kappa=t_net_kappa
        )
        self.p_optimizer = torch.optim.SGD(
            self.p_net.parameters(),
            lr=p_net_lr
        )

        # PM Buffer - stores (raw_obs, action, P_value)
        self.pm_buffer = PMBuffer(max_size=pm_buffer_size)

        # Observation normalizer (shared between P-Net and T-Net)
        self.obs_normalizer = WelfordNormalizer()

        # Reward scaler (return-based variance scaling from Stream-Q)
        self.reward_scaler = ReturnBasedRewardScaler(gamma=gamma)

        # P-Net freeze control
        self.freeze_p_net_at_step = freeze_p_net_at_step
        self._p_net_frozen = False

        # Tracking
        self.step_count = 0
        self.steps_since_distillation = 0
        self._was_non_greedy = False
        self._cached_p_value = None  # P-value cached from act() for PM buffer
        self._cached_normalized_obs = None  # Normalized obs cached from act() for step()
        self._cached_p_greedy: Optional[int] = None   # argmax(P) cached from act()
        self._cached_t_greedy: Optional[int] = None   # argmax(T) cached from act()
        self._cached_pt_greedy: Optional[int] = None  # argmax(P+T) cached from act()

        # Metric accumulators (reset after get_training_metrics() call)
        self._td_errors: List[float] = []
        self._p_net_loss: Optional[float] = None  # Set when P-Net trains

        # Diagnostic metric accumulators (reset after get_supplementary_metrics() call)
        self._t_net_q_values: List[float] = []
        self._p_net_q_values: List[float] = []
        self._pt_agreements: List[bool] = []       # argmax(P) == argmax(T)
        self._t_action_agreements: List[bool] = [] # argmax(T) == action_taken
        self._p_action_agreements: List[bool] = [] # argmax(P) == action_taken
        self._t_pt_agreements: List[bool] = []     # argmax(T) == argmax(P+T)
        self._p_pt_agreements: List[bool] = []     # argmax(P) == argmax(P+T)
        self._grad_norms: List[float] = []
        self._trace_norms: List[float] = []
        self._effective_lrs: List[float] = []

    def _sparse_init(self, network: nn.Module, sparsity: float = 0.9):
        """
        Apply sparse initialization to network weights.
        Sets sparsity% of weights to zero.

        From Stream-Q paper - helps with sample efficiency.
        """
        for name, param in network.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                sparse_init(param.data, sparsity=sparsity)

    def _get_epsilon(self) -> float:
        """
        Compute current epsilon value based on steps since last distillation.

        Epsilon starts at epsilon_start (1.0) after each distillation and decays
        linearly to epsilon_end (0.01) over the first epsilon_decay_fraction (10%)
        of the distillation interval. After the decay period, epsilon remains at
        epsilon_end until the next distillation.

        Returns:
            Current epsilon value for epsilon-greedy action selection
        """
        if self.epsilon_fixed:
            return 0.1

        # If P-Net is frozen, always return epsilon_end
        if self._p_net_frozen:
            return self.epsilon_end

        if self.steps_since_distillation <= self.epsilon_decay_steps:
            # Linear decay from epsilon_start to epsilon_end
            decay_progress = self.steps_since_distillation / self.epsilon_decay_steps
            epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * decay_progress
        else:
            # Decay period complete, use minimum epsilon
            epsilon = self.epsilon_end

        return epsilon

    def act(self, observation: np.ndarray) -> int:
        """
        Select action using ε-greedy on Q = P + T.

        Args:
            observation: Raw observation in HWC format (not normalized)

        Returns:
            action: Selected action index
        """
        # Update normalizer statistics with this observation FIRST
        self.obs_normalizer.update(observation)

        # Normalize observation using UPDATED stats (HWC -> CHW)
        normalized_obs = self.obs_normalizer.normalize(observation)

        # Cache normalized observation for reuse in step() so act() and step()
        # see the same normalized observation.
        self._cached_normalized_obs = normalized_obs

        obs_tensor = torch.as_tensor(normalized_obs, device=self.device)

        with torch.no_grad():
            p_values = self.p_net.forward_single(obs_tensor)
            t_values = self.t_net.forward_single(obs_tensor)
            q_values = p_values + t_values

        greedy_action = q_values.argmax().item()

        # Cache greedy action indices for reuse in step() diagnostic tracking
        self._cached_p_greedy = torch.argmax(p_values).item()
        self._cached_t_greedy = torch.argmax(t_values).item()
        self._cached_pt_greedy = greedy_action  # already = argmax(p_values + t_values)

        # Epsilon-greedy action selection with decaying epsilon
        current_epsilon = self._get_epsilon()
        if np.random.random() < current_epsilon:
            action = np.random.randint(self.num_actions)
            self._was_non_greedy = (action != greedy_action)
        else:
            action = greedy_action
            self._was_non_greedy = False

        # Cache P-value for PM buffer (will be stored in step())
        self._cached_p_value = p_values[action].item()

        return action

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
        Perform streaming T-Net update and manage PM buffer.

        Called every transition (no batching).

        Args:
            obs: Current observation (raw, HWC format)
            action: Action taken
            reward: Reward received
            next_obs: Next observation (raw, HWC format)
            done: Episode terminated (true terminal state)
            step_num: Current step number (0-indexed)
        """
        # Detect truncation: In MinAtar continual setting, done is only set for
        # true terminal states. For task switches, we rely on external signaling
        # or assume no truncation. For this implementation, we'll assume done
        # covers both terminal and truncated states.
        truncated = False  # Could be extended if environment provides this info

        # Reuse cached normalized observation from act() so action selection
        # and the learning update share the same state representation.
        if self._cached_normalized_obs is not None:
            normalized_obs = self._cached_normalized_obs
        else:
            # Fallback if act() wasn't called (shouldn't happen in normal training)
            normalized_obs = self.obs_normalizer.normalize(obs)

        # Normalize next_obs WITHOUT updating stats (Stream-Q pattern)
        # We don't update stats for next_obs because we haven't acted from it yet
        normalized_next_obs = self.obs_normalizer.normalize(next_obs)

        # Clear cached observation
        self._cached_normalized_obs = None

        # Convert to tensors
        obs_t = torch.as_tensor(normalized_obs, device=self.device)
        next_obs_t = torch.as_tensor(normalized_next_obs, device=self.device)

        # Store in PM buffer only if P-Net is not frozen
        if not self._p_net_frozen:
            self.pm_buffer.store(obs, action, self._cached_p_value)

        # Scale reward using return-based variance scaling
        terminal_flag = done or truncated
        scaled_reward = self.reward_scaler.scale(reward, terminal_flag)

        # === T-Net Streaming Update ===

        # Compute values (P-Net frozen)
        with torch.no_grad():
            p_sa_tensor = self.p_net.forward_single(obs_t)[action]
            p_next = self.p_net.forward_single(next_obs_t)
            t_next = self.t_net.forward_single(next_obs_t)

            # Bootstrap target (no target network!)
            if done:
                target = scaled_reward
            else:
                max_next_q = (p_next + t_next).max()
                target = scaled_reward + self.gamma * max_next_q

        # T(s,a) with gradients enabled
        t_sa = self.t_net.forward_single(obs_t)[action]

        # TD error: δ = target - (P(s,a) + T(s,a))
        td_error = target - (p_sa_tensor + t_sa)

        # Compute gradient of -T(s,a) w.r.t. T-Net parameters
        # CRITICAL: Must use negative gradient to match ObGD optimizer convention
        # (same pattern as Stream-Q line 295: (-q_sa).backward())
        self.t_optimizer.zero_grad()
        (-t_sa).backward()  # Yields ∇_T T(s,a) for eligibility traces

        # Update via ObGD with eligibility traces
        # Reset traces on: done, truncated, or non-greedy action (Watkin's Q(λ))
        reset_traces = done or truncated or self._was_non_greedy
        self.t_optimizer.step(td_error.item(), reset=reset_traces)

        # Track TD error for metrics
        self._td_errors.append(abs(td_error.item()))

        # === Diagnostic Tracking ===

        # Track Q-value magnitudes (detached values)
        t_val = abs(t_sa.detach().item())
        p_val = abs(p_sa_tensor.item())  # Already detached
        self._t_net_q_values.append(t_val)
        self._p_net_q_values.append(p_val)

        # Track action agreement metrics (reuse cached greedy actions from act())
        p_greedy = self._cached_p_greedy
        t_greedy = self._cached_t_greedy
        pt_greedy = self._cached_pt_greedy
        self._pt_agreements.append(p_greedy == t_greedy)
        self._t_action_agreements.append(t_greedy == action)
        self._p_action_agreements.append(p_greedy == action)
        self._t_pt_agreements.append(t_greedy == pt_greedy)
        self._p_pt_agreements.append(p_greedy == pt_greedy)

        # Track gradient norm (computed after backward, before optimizer step was called)
        grad_norm = 0.0
        for p in self.t_net.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        self._grad_norms.append(grad_norm ** 0.5)

        # Track ObGD metrics (after optimizer step)
        self._trace_norms.append(self.t_optimizer.get_trace_norm())
        self._effective_lrs.append(self.t_optimizer.get_effective_lr())

        # Increment step counters
        self.step_count += 1
        self.steps_since_distillation += 1

        # === Periodic P-Net Distillation (skip if frozen) ===
        if self.step_count % self.distillation_interval == 0:
            # Evaluate freeze condition BEFORE deciding whether to distill
            if (not self._p_net_frozen
                    and self.freeze_p_net_at_step is not None
                    and self.step_count >= self.freeze_p_net_at_step):
                self._p_net_frozen = True
                print(f"[Step {self.step_count}] P-Net frozen - distillation disabled")

            if not self._p_net_frozen:
                self._distill_p_net()

    def _distill_p_net(self):
        """
        Distill knowledge from T-Net to P-Net.

        Called every distillation_interval steps. Process:
        1. Shuffle PM buffer
        2. Iterate through in mini-batches
        3. Train P-Net: target = old_P_value + current_T_value
        4. Decay T-Net weights by t_net_decay factor (default 0.95)
        5. Reset T-Net optimizer eligibility traces
        6. Clear PM buffer
        """
        if len(self.pm_buffer) == 0:
            return

        # Get all data from PM buffer
        raw_obs_batch, actions_batch, old_p_values_batch = self.pm_buffer.get_all()

        # Shuffle indices
        indices = np.random.permutation(len(raw_obs_batch))

        total_loss = 0.0
        num_batches = 0

        # Process in mini-batches
        for start_idx in range(0, len(indices), self.distillation_batch_size):
            batch_indices = indices[start_idx:start_idx + self.distillation_batch_size]

            # Get batch data
            raw_obs = raw_obs_batch[batch_indices]  # (B, H, W, C)
            actions = actions_batch[batch_indices]
            old_p_values = old_p_values_batch[batch_indices]

            # Normalize observations ON-THE-FLY with current normalizer stats
            # (B, H, W, C) -> (B, C, H, W)
            normalized_obs = self.obs_normalizer.normalize_batch(raw_obs)

            # Convert to tensors
            obs_t = torch.as_tensor(normalized_obs, device=self.device)
            actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
            old_p_t = torch.as_tensor(old_p_values, device=self.device).unsqueeze(1)

            # Get current T-values (no gradients needed)
            with torch.no_grad():
                t_values = self.t_net.forward_batch(obs_t)
                t_sa = t_values.gather(1, actions_t)

            # Get current P-values (with gradients)
            p_values = self.p_net.forward_batch(obs_t)
            p_sa = p_values.gather(1, actions_t)

            # Target: old_P + current_T
            target = old_p_t + t_sa

            # MSE Loss
            loss = F.mse_loss(p_sa, target)

            # Gradient step
            self.p_optimizer.zero_grad()
            loss.backward()
            self.p_optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        # Decay T-Net weights
        with torch.no_grad():
            for param in self.t_net.parameters():
                param.data *= self.t_net_decay

        # Reset T-Net optimizer eligibility traces
        # ObGD stores traces in optimizer state, clear them manually
        for group in self.t_optimizer.param_groups:
            for p in group["params"]:
                state = self.t_optimizer.state[p]
                if len(state) > 0 and "eligibility_trace" in state:
                    state["eligibility_trace"].zero_()

        # Clear PM buffer
        self.pm_buffer.clear()

        # Reset steps counter for epsilon decay
        self.steps_since_distillation = 0

        # Store P-Net loss for metrics
        avg_loss = total_loss / max(num_batches, 1)
        self._p_net_loss = avg_loss

        print(f"[Step {self.step_count}] P-Net distillation complete. Avg loss: {avg_loss:.6f}")

    def get_training_metrics(self) -> Dict[str, float]:
        """
        Return aggregated training metrics and reset internal accumulators.

        Called periodically by training loop (e.g., every 1000 steps).
        """
        metrics = {}

        # TD error statistics
        if len(self._td_errors) > 0:
            metrics['td_error_mean'] = float(np.mean(self._td_errors))
            metrics['td_error_max'] = float(np.max(self._td_errors))
            # T-Net "loss": mean squared TD error (Bellman error)
            # This is the streaming equivalent of batch loss
            metrics['t_net_loss'] = float(np.mean([e**2 for e in self._td_errors]))
        else:
            metrics['td_error_mean'] = 0.0
            metrics['td_error_max'] = 0.0
            metrics['t_net_loss'] = 0.0

        # P-Net loss (only if distillation occurred)
        if self._p_net_loss is not None:
            metrics['p_net_loss'] = self._p_net_loss

        # Current epsilon value (for tracking exploration)
        metrics['epsilon'] = self._get_epsilon()

        # Reset accumulators
        self._td_errors.clear()
        self._p_net_loss = None

        return metrics

    def get_supplementary_metrics(self) -> Dict[str, float]:
        """
        Return diagnostic metrics for training_supp.csv.

        Called at log_interval. Aggregates accumulated values and resets.
        Weight norms are snapshots (not accumulated).
        """
        metrics = {}

        # T-Net / P-Net Q-value magnitudes
        if self._t_net_q_values:
            t_arr = np.array(self._t_net_q_values)
            p_arr = np.array(self._p_net_q_values)

            metrics['t_net_q_mean'] = float(np.mean(t_arr))
            metrics['t_net_q_max'] = float(np.max(t_arr))
            metrics['p_net_q_mean'] = float(np.mean(p_arr))
            metrics['p_net_q_max'] = float(np.max(p_arr))

            # Contribution ratio: |T| / (|T| + |P| + ε)
            ratios = t_arr / (t_arr + p_arr + 1e-8)
            metrics['t_contribution_ratio'] = float(np.mean(ratios))
        else:
            metrics['t_net_q_mean'] = float('nan')
            metrics['t_net_q_max'] = float('nan')
            metrics['p_net_q_mean'] = float('nan')
            metrics['p_net_q_max'] = float('nan')
            metrics['t_contribution_ratio'] = float('nan')

        # Action agreement rates
        if self._pt_agreements:
            metrics['pt_agreement_rate'] = float(np.mean(self._pt_agreements))
            metrics['t_action_agreement_rate'] = float(np.mean(self._t_action_agreements))
            metrics['p_action_agreement_rate'] = float(np.mean(self._p_action_agreements))
            metrics['t_pt_agreement_rate'] = float(np.mean(self._t_pt_agreements))
            metrics['p_pt_agreement_rate'] = float(np.mean(self._p_pt_agreements))
        else:
            metrics['pt_agreement_rate'] = float('nan')
            metrics['t_action_agreement_rate'] = float('nan')
            metrics['p_action_agreement_rate'] = float('nan')
            metrics['t_pt_agreement_rate'] = float('nan')
            metrics['p_pt_agreement_rate'] = float('nan')

        # Weight norms (SNAPSHOT at log time, not accumulated)
        metrics['t_net_weight_norm'] = self._compute_weight_norm(self.t_net)
        metrics['p_net_weight_norm'] = self._compute_weight_norm(self.p_net)

        # Gradient norm (mean of accumulated single-sample norms)
        if self._grad_norms:
            metrics['t_net_grad_norm'] = float(np.mean(self._grad_norms))
        else:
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

        # Freeze state: 1 if P-Net is frozen, 0 otherwise
        metrics['p_net_frozen'] = int(self._p_net_frozen)

        # Clear accumulators
        self._t_net_q_values.clear()
        self._p_net_q_values.clear()
        self._pt_agreements.clear()
        self._t_action_agreements.clear()
        self._p_action_agreements.clear()
        self._t_pt_agreements.clear()
        self._p_pt_agreements.clear()
        self._grad_norms.clear()
        self._trace_norms.clear()
        self._effective_lrs.clear()

        return metrics

    def _compute_weight_norm(self, network) -> float:
        """Compute L2 norm of all parameters in a network."""
        total = 0.0
        for p in network.parameters():
            total += p.data.norm(2).item() ** 2
        return total ** 0.5

    def get_state_dict(self) -> Dict[str, Any]:
        """
        Return model weights for checkpointing.

        Includes network weights and normalizer/scaler statistics.
        Does NOT include optimizer state or PM buffer.
        """
        return {
            'p_net': self.p_net.state_dict(),
            't_net': self.t_net.state_dict(),
            'obs_normalizer': self.obs_normalizer.state_dict(),
            'reward_scaler': self.reward_scaler.state_dict(),
            'step_count': self.step_count,
            'steps_since_distillation': self.steps_since_distillation,
            '_p_net_frozen': self._p_net_frozen,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """
        Load model weights from checkpoint.

        Used for warm-starting from a pretrained model.
        """
        self.p_net.load_state_dict(state_dict['p_net'])
        self.t_net.load_state_dict(state_dict['t_net'])
        self.obs_normalizer.load_state_dict(state_dict['obs_normalizer'])
        self.reward_scaler.load_state_dict(state_dict['reward_scaler'])
        self.step_count = state_dict['step_count']
        # Load steps_since_distillation if present (for backward compatibility)
        self.steps_since_distillation = state_dict.get('steps_since_distillation', 0)
        self._p_net_frozen = state_dict.get('_p_net_frozen', False)
