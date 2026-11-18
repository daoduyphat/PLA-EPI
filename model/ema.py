"""
EPINTLM Model DEC-6: Online Exponential Moving Average (ModelEMA)
================================================================
Implements an online EMA tracking model with:
1. Decay warmup schedule: d_t = min(decay, (1 + t) / (10 + t))
2. AMP GradScaler step-skip detection (preserves EMA state when FP16 overflow occurs)
3. Synchronized BatchNorm running statistics (running_mean and running_var smoothed by d_t)
4. Full DDP unwrapping and independent evaluation model (requires_grad=False)
"""

from copy import deepcopy
from typing import Any, Dict, Optional
import torch
import torch.nn as nn


class ModelEMA:
    """
    Online Exponential Moving Average (EMA) of model parameters and buffers.

    Args:
        model: PyTorch model (nn.Module, can be DDP-wrapped).
        decay: Target momentum decay factor (default: 0.999).
        device: Optional target device for EMA model parameters.
    """
    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        raw_m = model.module if hasattr(model, "module") else model
        self.ema_model = deepcopy(raw_m)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        if device is not None:
            self.ema_model.to(device)

        self.decay = float(decay)
        self.step_count = 0

    def get_decay(self) -> float:
        """
        Decay warmup schedule:
            d_t = min(decay, (1 + step_count) / (10 + step_count))
        Ensures early training steps contribute meaningfully before reaching asymptotic decay.
        """
        return min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))

    @torch.no_grad()
    def update(self, model: nn.Module, step_skipped: bool = False) -> None:
        """
        Update EMA parameters and buffers from the current model state.

        Args:
            model: Current training model.
            step_skipped: If True (e.g. AMP GradScaler skipped the optimizer step
                          due to inf/nan gradients), skip this EMA update entirely.
        """
        if step_skipped:
            return

        self.step_count += 1
        d = self.get_decay()

        raw_m = model.module if hasattr(model, "module") else model

        # Update model parameters
        for ema_p, m_p in zip(self.ema_model.parameters(), raw_m.parameters()):
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(d).add_(m_p.data.to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - d)
            else:
                ema_p.copy_(m_p.data)

        # Smooth floating-point buffers (e.g. BatchNorm running_mean, running_var); copy integer buffers directly
        for ema_b, m_b in zip(self.ema_model.buffers(), raw_m.buffers()):
            if ema_b.dtype.is_floating_point:
                ema_b.mul_(d).add_(m_b.data.to(device=ema_b.device, dtype=ema_b.dtype), alpha=1.0 - d)
            else:
                ema_b.copy_(m_b.data.to(device=ema_b.device, dtype=ema_b.dtype))

    def state_dict(self) -> Dict[str, Any]:
        """Serialize EMA state."""
        return {
            "ema_model": self.ema_model.state_dict(),
            "decay": self.decay,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Deserialize EMA state."""
        self.ema_model.load_state_dict(state_dict["ema_model"])
        self.decay = float(state_dict.get("decay", self.decay))
        self.step_count = int(state_dict.get("step_count", self.step_count))

    def to(self, device: torch.device) -> "ModelEMA":
        """Move EMA model to device."""
        self.ema_model.to(device)
        return self
