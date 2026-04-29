"""
DQN agent (Mnih et al., 2013/2015).

Author: Andrew Westfall
"""

from typing import Dict, Any, List

import numpy as np
import torch
import torch.optim as optim
from networks.models import CNN

from agents.base_agent import BaseAgent
from utils.replay import expReplay


class DQNAgent(BaseAgent):
    """
    Standard DQN agent.
    Uses a single Q-network with a target network for stable training.
    Q(s,a) is directly estimated by the network.
    """

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        device: torch.device,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        lr: float = 1e-4,
        batch_size: int = 64,
        target_update_interval: int = 1000,
        replay_size: int = 100000,
    ):
        """
        Initialize DQN agent.
        Args:
            in_channels: Number of input channels (e.g., stacked frames)
            num_actions: Number of discrete actions
            device: Torch device (cuda/cpu)
            gamma: Discount factor
            epsilon: Exploration rate for epsilon-greedy
            lr: Learning rate for Adam optimizer
            batch_size: Batch size for training
            target_update_interval: Steps between target network updates
            replay_size: Maximum replay buffer size
        """
        self.device = device
        self.num_actions = num_actions

        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval

        # Networks
        self.Net = CNN(in_channels, num_actions).to(device)
        self.Target_net = CNN(in_channels, num_actions).to(device)
        self.Target_net.load_state_dict(self.Net.state_dict())

        # Optimizer
        self.opt = optim.Adam(self.Net.parameters(), lr=lr)

        # Loss function
        self.criterion = torch.nn.MSELoss()

        # Replay buffer
        self.exp_replay = expReplay(
            batch_size=batch_size,
            device=device,
        )

        # Metric accumulators (reset after get_training_metrics() call)
        self._losses: List[float] = []
        self._td_errors: List[float] = []

    def act(self, observation: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy.
        Args:
            observation: HWC format observation from environment
        Returns:
            action: Selected action
        """
        # Convert HWC -> CHW and to tensor (use as_tensor for zero-copy when possible)
        obs_chw = np.ascontiguousarray(np.moveaxis(observation, 2, 0), dtype=np.float32)
        obs_tensor = torch.as_tensor(obs_chw, device=self.device)

        with torch.no_grad():
            curr_Q_vals = self.Net(obs_tensor.unsqueeze(0))

        # Epsilon-greedy action selection
        if np.random.random() <= self.epsilon:
            action = np.random.randint(self.num_actions)
        else:
            action = curr_Q_vals.max(1)[1].item()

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
        Process transition: store in replay buffer and train.
        Args:
            obs: Observation before action (HWC format)
            action: Action taken
            next_obs: Observation after action (HWC format)
            reward: Reward received
            done: Whether episode ended
            step_num: Current step number (0-indexed)
        """
        # Store in replay buffer
        self.exp_replay.store(obs, action, next_obs, reward, done)

        # Train if buffer has enough samples
        if self.exp_replay.size() >= self.batch_size:
            self._train_Net()

        # Target network sync
        if (step_num + 1) % self.target_update_interval == 0:
            self.Target_net.load_state_dict(self.Net.state_dict())

    def _train_Net(self) -> float:
        """
        Train Q-network using TD learning.
        Loss: MSE(Q(s,a), r + gamma * max_a' Q_target(s',a'))
        Returns:
            loss: Training loss value
        """
        states, actions, next_states, rewards, done = self.exp_replay.sample()

        with torch.no_grad():
            next_pred = self.Target_net(next_states)
            next_pred = next_pred.max(1)[0]

        pred = self.Net(states)
        pred = pred.gather(1, actions)

        targets = rewards + (1 - done) * self.gamma * next_pred.reshape(-1, 1)

        # Compute TD error before loss (for metrics)
        with torch.no_grad():
            td_errors = pred - targets
            self._td_errors.extend(td_errors.abs().cpu().numpy().flatten())

        loss = self.criterion(pred, targets)

        # Store loss for metrics
        self._losses.append(loss.item())

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return loss.item()

    def get_training_metrics(self) -> Dict[str, float]:
        """
        Return aggregated metrics and reset accumulators.
        Returns dict with:
        - loss: Mean loss since last call
        - td_error_mean: Mean |TD error| since last call
        - td_error_max: Max |TD error| since last call
        """
        metrics = {}

        # Loss
        if self._losses:
            metrics["loss"] = sum(self._losses) / len(self._losses)
        else:
            metrics["loss"] = float('nan')

        # TD errors
        if self._td_errors:
            metrics["td_error_mean"] = sum(self._td_errors) / len(self._td_errors)
            metrics["td_error_max"] = max(self._td_errors)
        else:
            metrics["td_error_mean"] = float('nan')
            metrics["td_error_max"] = float('nan')

        # Reset accumulators
        self._losses = []
        self._td_errors = []

        return metrics

    def get_state_dict(self) -> Dict[str, Any]:
        """Return network weights for checkpointing."""
        return {
            "net": self.Net.state_dict(),
            "target_net": self.Target_net.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load network weights from checkpoint."""
        self.Net.load_state_dict(state_dict["net"])
        self.Target_net.load_state_dict(state_dict["target_net"])