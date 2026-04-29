"""
ObGD optimizer with eligibility traces (Stream-Q).
"""

import torch

class ObGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1.0, gamma=0.99, lamda=0.8, kappa=2.0):
        defaults = dict(lr=lr, gamma=gamma, lamda=lamda, kappa=kappa)
        super(ObGD, self).__init__(params, defaults)
    def step(self, delta, reset=False):
        z_sum = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["eligibility_trace"] = torch.zeros_like(p.data)
                e = state["eligibility_trace"]
                # FIXED: Reset BEFORE accumulation for Watkin's Q(λ)
                # Per Algorithm 8: if action is non-greedy, zero traces before gradient accumulation
                if reset:
                    e.zero_()
                e.mul_(group["gamma"] * group["lamda"]).add_(p.grad, alpha=1.0)
                z_sum += e.abs().sum().item()

        delta_bar = max(abs(delta), 1.0)
        dot_product = delta_bar * z_sum * group["lr"] * group["kappa"]
        if dot_product > 1:
            step_size = group["lr"] / dot_product
        else:
            step_size = group["lr"]

        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                e = state["eligibility_trace"]
                p.data.add_(delta * e, alpha=-step_size)

    def get_trace_norm(self) -> float:
        """
        Return total L1 norm of all eligibility traces.

        Returns 0.0 if no traces exist yet (before first step).
        """
        total = 0.0
        for group in self.param_groups:
            for p in group['params']:
                state = self.state.get(p, {})
                if 'eligibility_trace' in state:
                    total += state['eligibility_trace'].abs().sum().item()
        return total

    def get_effective_lr(self) -> float:
        """
        Return current effective learning rate after ObGD scaling.

        Formula: α / max(1, α · κ · ||e||_1)

        Returns base LR if no traces exist yet.
        """
        trace_norm = self.get_trace_norm()
        alpha = self.param_groups[0]['lr']
        kappa = self.param_groups[0].get('kappa', 1.0)
        denominator = max(1.0, alpha * kappa * trace_norm)
        return alpha / denominator
