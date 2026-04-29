"""
PT-DQN agent (Anand & Precup, NeurIPS 2023).

Author: Nishanth Anand (original), adapted by Andrew Westfall
"""

import itertools
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.optim as optim

from agents.base_agent import BaseAgent
from networks.models import CNN_half
from utils.replay import expReplay, expReplay_PM


class PTDQNAgent(BaseAgent):
    """
    Permanent-Transient DQN agent.

    Uses two networks:
        - T_Net (Transient): Learns new information, periodically decayed
        - P_Net (Permanent): Accumulates knowledge distilled from T_Net

    Q(s,a) = P(s,a) + T(s,a)
    """

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        device: torch.device,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        lr_p: float = 1e-8,      # lr1 in original: P_Net learning rate (SGD)
        lr_t: float = 1e-4,      # lr2 in original: T_Net learning rate (Adam)
        batch_size: int = 64,
        update_interval: int = 50000,  # P_Net update frequency
        decay: float = 0.75,           # T_Net weight decay after P_Net update
        target_update_interval: int = 1000,
        replay_size: int = 100000,
        freeze_p_net_at_step: Optional[int] = None,
        ignore_p_net_in_loss: bool = False,
        constant_p_value: Optional[float] = None,
    ):
        self.device = device
        self.num_actions = num_actions

        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.update_interval = update_interval
        self.decay = decay
        self.target_update_interval = target_update_interval

        # Networks
        self.T_Net = CNN_half(in_channels, num_actions).to(device)
        self.P_Net = CNN_half(in_channels, num_actions).to(device)
        self.Target_net = CNN_half(in_channels, num_actions).to(device)
        self.Target_net.load_state_dict(self.T_Net.state_dict())

        # Optimizers
        self.T_opt = optim.Adam(self.T_Net.parameters(), lr=lr_t)
        self.P_opt = optim.SGD(self.P_Net.parameters(), lr=lr_p)

        # Loss functions
        self.T_criterion = torch.nn.MSELoss()
        self.P_criterion = torch.nn.MSELoss()

        # Replay buffers
        self.exp_replay = expReplay(
            batch_size=batch_size,
            device=device,
        )
        self.exp_replay_PM = expReplay_PM(
            max_size=update_interval,
            batch_size=batch_size,
            device=device,
        )

        # Ablation flag
        self.ignore_p_net_in_loss = ignore_p_net_in_loss

        # P-Net freeze control
        self.freeze_p_net_at_step = freeze_p_net_at_step
        self._p_net_frozen = False

        # Constant P-Net ablation
        self.constant_p_value = constant_p_value
        if self.constant_p_value is not None and self.freeze_p_net_at_step is not None:
            print("Warning: constant_p_value is set; freeze_p_net_at_step has no effect")

        # Cached value for PM buffer storage
        self._cached_val_p = None

        # Metric accumulators (reset after get_training_metrics() call)
        self._t_net_losses: List[float] = []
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

    def act(self, observation: np.ndarray) -> int:
        """
        Select action using epsilon-greedy over Q = P + T.

        Caches P-value for later storage in PM buffer.

        Args:
            observation: HWC format observation from environment

        Returns:
            action: Selected action
        """
        # Convert HWC -> CHW and to tensor (use as_tensor for zero-copy when possible)
        obs_chw = np.ascontiguousarray(np.moveaxis(observation, 2, 0), dtype=np.float32)
        obs_tensor = torch.as_tensor(obs_chw, device=self.device)

        with torch.no_grad():
            curr_T_vals = self.T_Net(obs_tensor.unsqueeze(0))
            if self.constant_p_value is not None:
                curr_P_vals = torch.full(
                    (1, self.num_actions), self.constant_p_value, device=self.device
                )
            else:
                curr_P_vals = self.P_Net(obs_tensor.unsqueeze(0))
            curr_Q_vals = curr_T_vals + curr_P_vals

        # Epsilon-greedy action selection
        if np.random.random() <= self.epsilon:
            action = np.random.randint(self.num_actions)
        else:
            action = curr_Q_vals.max(1)[1].item()

        # Cache P-value for PM buffer (will be stored in step())
        self._cached_val_p = curr_P_vals[0][action].item()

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
        Process transition: store, train T-Net, and handle periodic updates.

        Args:
            obs: Observation before action (HWC format)
            action: Action taken
            next_obs: Observation after action (HWC format)
            reward: Reward received
            done: Whether episode ended
            step_num: Current step number (0-indexed)
        """
        # Store in T-Net replay buffer (always)
        self.exp_replay.store(obs, action, next_obs, reward, done)

        # Only store to PM buffer if P-Net is not frozen and not using constant
        if not self._p_net_frozen and self.constant_p_value is None:
            self.exp_replay_PM.store(obs, action, self._cached_val_p)

        # Train T-Net if buffer has enough samples (always continues)
        if self.exp_replay.size() >= self.batch_size:
            self._train_T_Net()

        # Periodic P-Net update and T-Net decay
        if (step_num + 1) % self.update_interval == 0:
            # Evaluate freeze condition BEFORE deciding whether to distill
            if (not self._p_net_frozen
                    and self.freeze_p_net_at_step is not None
                    and (step_num + 1) >= self.freeze_p_net_at_step):
                self._p_net_frozen = True
                print(f"[Step {step_num + 1}] P-Net frozen - distillation disabled")

            if not self._p_net_frozen and self.constant_p_value is None:
                self._train_P_Net()
                self.exp_replay_PM.delete()  # Clear PM buffer after distillation

            # T-Net decay always occurs at update interval (frozen or not)
            self._decay_T_Net()

        # Target network sync
        if (step_num + 1) % self.target_update_interval == 0:
            self.Target_net.load_state_dict(self.T_Net.state_dict())

    def _train_T_Net(self) -> float:
        """
        Train transient network using TD learning.

        Loss: MSE(T(s,a) + P(s,a), r + gamma * max_a'[P(s',a') + T_target(s',a')])
        Only T_Net parameters are updated.

        Also tracks TD errors for metrics.

        Returns:
            loss: Training loss value
        """
        states, actions, next_states, rewards, done = self.exp_replay.sample()

        with torch.no_grad():
            T_next_pred = self.Target_net(next_states)
            if self.constant_p_value is not None:
                batch_size = next_states.shape[0]
                P_next_pred = torch.full(
                    (batch_size, self.num_actions), self.constant_p_value, device=self.device
                )
                P_pred = torch.full(
                    (batch_size, 1), self.constant_p_value, device=self.device
                )
            else:
                P_next_pred = self.P_Net(next_states)
                P_pred = self.P_Net(states).gather(1, actions)

        T_pred = self.T_Net(states)
        T_pred = T_pred.gather(1, actions)

        if self.ignore_p_net_in_loss:
            targets = rewards + (1 - done) * self.gamma * (
                T_next_pred.max(1)[0]
            ).reshape(-1, 1)
            with torch.no_grad():
                td_errors = T_pred - targets
                self._td_errors.extend(td_errors.abs().cpu().numpy().flatten())
        else:
            targets = rewards + (1 - done) * self.gamma * (
                (P_next_pred + T_next_pred).max(1)[0]
            ).reshape(-1, 1)
            # Compute TD error before loss (for metrics)
            with torch.no_grad():
                td_errors = (T_pred + P_pred) - targets
                self._td_errors.extend(td_errors.abs().cpu().numpy().flatten())

        # === Diagnostic Tracking ===
        with torch.no_grad():
            # Track Q-value magnitudes from the batch
            self._t_net_q_values.extend(T_pred.abs().cpu().numpy().flatten().tolist())
            self._p_net_q_values.extend(P_pred.abs().cpu().numpy().flatten().tolist())

            # Action agreement metrics for each sample in batch
            # T_pred and P_pred are (batch, 1) after gather, need full Q-values
            T_full = self.T_Net(states)  # (batch, num_actions)
            if self.constant_p_value is not None:
                P_full = torch.full_like(T_full, self.constant_p_value)
            else:
                P_full = self.P_Net(states)  # (batch, num_actions)
            p_greedy = torch.argmax(P_full, dim=1)
            t_greedy = torch.argmax(T_full, dim=1)
            # actions is (batch, 1) from replay buffer — squeeze to (batch,)
            actions_flat = actions.squeeze(1)
            pt_greedy = torch.argmax(P_full + T_full, dim=1)
            self._pt_agreements.extend((p_greedy == t_greedy).cpu().numpy().tolist())
            self._t_action_agreements.extend((t_greedy == actions_flat).cpu().numpy().tolist())
            self._p_action_agreements.extend((p_greedy == actions_flat).cpu().numpy().tolist())
            self._t_pt_agreements.extend((t_greedy == pt_greedy).cpu().numpy().tolist())
            self._p_pt_agreements.extend((p_greedy == pt_greedy).cpu().numpy().tolist())

        if self.ignore_p_net_in_loss:
            loss = self.T_criterion(T_pred, targets)
        else:
            loss = self.T_criterion(T_pred + P_pred, targets)

        # Store loss for metrics
        self._t_net_losses.append(loss.item())

        self.T_opt.zero_grad()
        loss.backward()

        # Track gradient norm (AFTER backward, BEFORE optimizer step)
        # Note: This is batch gradient, not single-sample
        grad_norm = 0.0
        for p in self.T_Net.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        self._grad_norms.append(grad_norm ** 0.5)

        self.T_opt.step()

        return loss.item()

    def _train_P_Net(self) -> float:
        """
        Train permanent network by distilling from T_Net.

        Iterates through PM buffer sequentially in batches.
        Loss: MSE(P(s,a), T(s,a) + old_P(s,a))

        Returns:
            loss: Average training loss
        """
        loss_total = 0.0
        num_batches = (self.exp_replay_PM.size() // self.batch_size) - 1

        if num_batches <= 0:
            return 0.0

        for batch_idx in range(num_batches):
            # Get batch from PM buffer (sequential iteration)
            start_idx = batch_idx * self.batch_size
            end_idx = (batch_idx + 1) * self.batch_size
            curr_batch = list(
                itertools.islice(self.exp_replay_PM.memory, start_idx, end_idx)
            )

            # Unzip and convert from numpy storage format
            states_np, actions_list, old_p_vals_list = zip(*curr_batch)
            states = torch.from_numpy(np.stack(states_np)).to(self.device).contiguous()
            actions = torch.tensor(actions_list, dtype=torch.int64, device=self.device).unsqueeze(1)
            old_p_vals = torch.tensor(old_p_vals_list, dtype=torch.float32, device=self.device).unsqueeze(1)

            with torch.no_grad():
                T_pred = self.T_Net(states).gather(1, actions)

            P_pred = self.P_Net(states).gather(1, actions)
            loss = self.P_criterion(P_pred, T_pred + old_p_vals)

            self.P_opt.zero_grad()
            loss.backward()
            self.P_opt.step()

            loss_total += loss.item()

        avg_loss = loss_total / num_batches

        # Store P-Net loss for metrics
        self._p_net_loss = avg_loss

        return avg_loss

    def _decay_T_Net(self) -> None:
        """Decay T-Net weights after P-Net update."""
        for params in self.T_Net.parameters():
            params.data *= self.decay

    def get_training_metrics(self) -> Dict[str, float]:
        """
        Return aggregated metrics and reset accumulators.

        Returns dict with:
        - t_net_loss: Mean T-Net loss since last call
        - td_error_mean: Mean |TD error| since last call
        - td_error_max: Max |TD error| since last call
        - p_net_loss: (only if P-Net trained) P-Net loss value
        """
        metrics = {}

        # T-Net loss
        if self._t_net_losses:
            metrics["t_net_loss"] = sum(self._t_net_losses) / len(self._t_net_losses)
        else:
            metrics["t_net_loss"] = float('nan')

        # TD errors
        if self._td_errors:
            metrics["td_error_mean"] = sum(self._td_errors) / len(self._td_errors)
            metrics["td_error_max"] = max(self._td_errors)
        else:
            metrics["td_error_mean"] = float('nan')
            metrics["td_error_max"] = float('nan')

        # P-Net loss (only include key if P-Net was trained this window)
        if self._p_net_loss is not None:
            metrics["p_net_loss"] = self._p_net_loss

        # Reset accumulators
        self._t_net_losses = []
        self._td_errors = []
        self._p_net_loss = None

        return metrics

    def get_supplementary_metrics(self) -> Dict[str, float]:
        """
        Return diagnostic metrics for training_supp.csv.

        Called at log_interval. PT-DQN does not use ObGD, so those metrics are NaN.
        Note: t_net_grad_norm is BATCH gradient (64 samples), not single-sample.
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

        # Weight norms (snapshot)
        metrics['t_net_weight_norm'] = self._compute_weight_norm(self.T_Net)
        metrics['p_net_weight_norm'] = self._compute_weight_norm(self.P_Net)

        # Gradient norm (batch gradient)
        if self._grad_norms:
            metrics['t_net_grad_norm'] = float(np.mean(self._grad_norms))
        else:
            metrics['t_net_grad_norm'] = float('nan')

        # ObGD metrics: N/A for PT-DQN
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

        return metrics

    def _compute_weight_norm(self, network) -> float:
        """Compute L2 norm of all parameters in a network."""
        total = 0.0
        for p in network.parameters():
            total += p.data.norm(2).item() ** 2
        return total ** 0.5

    def get_state_dict(self) -> Dict[str, Any]:
        """Return network weights for checkpointing."""
        return {
            "t_net": self.T_Net.state_dict(),
            "p_net": self.P_Net.state_dict(),
            "target_net": self.Target_net.state_dict(),
            "_p_net_frozen": self._p_net_frozen,
            "ignore_p_net_in_loss": self.ignore_p_net_in_loss,
            "constant_p_value": self.constant_p_value,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load network weights from checkpoint."""
        self.T_Net.load_state_dict(state_dict["t_net"])
        self.P_Net.load_state_dict(state_dict["p_net"])
        self.Target_net.load_state_dict(state_dict["target_net"])
        self._p_net_frozen = state_dict.get('_p_net_frozen', False)
        self.ignore_p_net_in_loss = state_dict.get('ignore_p_net_in_loss', False)
