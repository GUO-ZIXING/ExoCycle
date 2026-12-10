"""Calendar-only additive PatchTST control with 168 zero-initialized parameters."""
import torch
from torch import nn
from exo_modules import ExoWrapper, cycle_index

class CalendarPatchTST(ExoWrapper):
    """Add future phase effects and a history-phase-weighted target summary.

    The target forecast receives a learned hour-of-week lookup and a scalar
    interaction between history phases and observed historical target values.
    Historical targets are never residualized before the backbone.
    """
    def __init__(self, base, pred_len, n_exo):
        super().__init__(base, 'none', pred_len, n_exo)
        self.calendar = nn.Parameter(torch.zeros(168))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        forecast = super().forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        past = (self.calendar[cycle_index(x_mark_enc, 168)] * x_enc[..., -1]).mean(dim=1, keepdim=True)
        future = self.calendar[cycle_index(x_mark_dec[:, -self.pred_len:], 168)]
        target = forecast[..., -1:] + (future - past).unsqueeze(-1)
        return torch.cat((forecast[..., :-1], target), dim=-1)
