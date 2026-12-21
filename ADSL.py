"""Adaptive differential signature learning (ADSL).

Condition latent signatures on dose and combine masked MSE, curve-wise KL
divergence and adjacent log-dose slope supervision.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


# Latent Hill dose conditioning
# ----------------------------------------------------------------------
class ADSL(nn.Module):
    def __init__(self, hidden_dim, dropout, use_norm, mix):
        super().__init__()
        self.mix = mix
        self.use_norm = use_norm
        self.bias_norm = nn.BatchNorm1d(hidden_dim, eps=1e-05) if use_norm else nn.Identity()
        self.slope_norm = nn.BatchNorm1d(hidden_dim, eps=1e-05) if use_norm else nn.Identity()
        self.bias = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Dropout1d(dropout),
            nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), self.bias_norm,
        )
        self.slope = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Dropout1d(dropout),
            nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), self.slope_norm,
        )

    def forward(self, features, dose):
        bias = self.mix * self.bias(features) + (1 - self.mix) * features
        slope = self.mix * self.slope(features) + (1 - self.mix) * features
        return torch.sigmoid(bias.unsqueeze(1) - dose.unsqueeze(2) * slope.unsqueeze(1))


# Adjacent log-dose slope supervision
# ----------------------------------------------------------------------
def masked_log_dose_slope_loss(prediction, target, dose, mask, *,
                              min_log10_gap=0.05, huber_delta=1.0):
    """Match adjacent secant slopes on finite, positive doses.

    Sort the usable points within each curve. Ignore intervals between repeated
    doses or doses closer than `min_log10_gap`. Compute a Huber mean for each
    curve with at least one usable interval, then weight those curves equally.
    """
    if prediction.ndim != 2 or not (prediction.shape == target.shape == dose.shape == mask.shape):
        raise ValueError("prediction, target, dose and mask must have the same [batch, points] shape")
    if not math.isfinite(min_log10_gap) or min_log10_gap < 0:
        raise ValueError("min_log10_gap must be finite and nonnegative")
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("huber_delta must be finite and positive")

    dtype = (torch.float64 if torch.float64 in (prediction.dtype, target.dtype, dose.dtype)
             else torch.float32)
    prediction, target, dose = prediction.to(dtype), target.to(dtype), dose.to(dtype)
    valid = (mask.bool() & torch.isfinite(prediction) & torch.isfinite(target)
             & torch.isfinite(dose) & (dose > 0))
    log_dose = torch.where(valid, dose, 1.0).log10()
    order = log_dose.masked_fill(~valid, torch.inf).argsort(dim=1, stable=True)

    residual = torch.where(valid, prediction - target, 0.0).gather(1, order)
    gap = log_dose.gather(1, order).diff(dim=1)
    valid = valid.gather(1, order)
    usable = valid[:, :-1] & valid[:, 1:] & (gap > 0) & (gap >= min_log10_gap)

    # The change in residual divided by the gap equals pred_slope - true_slope.
    safe_gap = torch.where(usable, gap, 1.0)
    slope_error = torch.where(usable, residual.diff(dim=1) / safe_gap, 0.0)
    penalties = F.huber_loss(slope_error, torch.zeros_like(slope_error),
                             reduction="none", delta=huber_delta)
    pair_count = usable.sum(dim=1)
    curve_mean = penalties.sum(dim=1) / pair_count.clamp_min(1)
    return curve_mean.sum() / (pair_count > 0).sum().clamp_min(1)


# Masked response losses
# ----------------------------------------------------------------------
def masked_mse(pred, target, mask):
    import torch

    mask = mask.bool()
    if not torch.any(mask):
        raise ValueError("No valid dose points in batch")
    dtype = torch.float64 if torch.float64 in (pred.dtype, target.dtype) else torch.float32
    # Select before subtraction and squaring so masked NaN/inf cannot enter the
    # reduction or its gradients. FP32 also avoids FP16 square/sum overflow.
    residual = pred.to(dtype)[mask] - target.to(dtype)[mask]
    return residual.square().mean()


def masked_kl(pred, target, mask, temperature):
    """Legacy softmax KL, applied separately to each curve's real dose points."""
    import torch
    import torch.nn.functional as F

    mask = mask.bool()
    if not torch.all(mask.any(dim=1)):
        raise ValueError("Curve has no valid dose point")
    # Autocast protects softmax, but not the preceding temperature multiply.
    # Promote first so finite FP16 logits cannot overflow at that step.
    dtype = torch.float64 if torch.float64 in (pred.dtype, target.dtype) else torch.float32
    pred, target = pred.to(dtype), target.to(dtype)
    masked_pred = (pred * temperature).masked_fill(~mask, -torch.inf)
    masked_target = (target * temperature).masked_fill(~mask, -torch.inf)
    log_pred = F.log_softmax(masked_pred, dim=1).masked_fill(~mask, 0.0)
    true_dist = F.softmax(masked_target, dim=1)
    return F.kl_div(log_pred, true_dist, reduction="none").sum(dim=1).mean()


# Joint training objective
# ----------------------------------------------------------------------
def compute_loss_parts(prediction, batch, *, alpha, kl_temperature, slope_weight,
                mse_fn, kl_fn, slope_fn):
    mse = mse_fn(prediction, batch.response, batch.mask)
    kl = kl_fn(prediction, batch.response, batch.mask, kl_temperature)
    total = (1 - alpha) * mse + alpha * kl
    parts = {"MSE": mse, "KL": kl}
    if slope_weight:
        slope = slope_fn(prediction, batch.response, batch.dose, batch.mask)
        total = total + slope_weight * slope
        parts["slope"] = slope
    parts["total"] = total
    return total, parts
