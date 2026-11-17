"""Three-term masked CORN + Squared-EMD ordinal training loss (Eqs. 7-9)."""

import torch
import torch.nn.functional as F
from .heads import sacorn_cumprobs


def corn_loss_fn(logits: torch.Tensor, targets_rank: torch.Tensor) -> torch.Tensor:
    """Compute per-sample 3-term ordinal loss: L_cond + 0.5 * L_bce_uncond + 1.0 * L_emd."""
    B, n_thr = logits.shape
    device = logits.device
    idx = torch.arange(n_thr, device=device).unsqueeze(0).expand(B, -1)
    cond_target = (targets_rank.unsqueeze(1) > idx).float()
    cond_mask = (targets_rank.unsqueeze(1) >= idx).float()

    # Term 1: Conditional binary cross-entropy on active rank subsets
    bce_cond = F.binary_cross_entropy_with_logits(
        logits.float(), cond_target, reduction="none"
    )
    loss_cond = (bce_cond * cond_mask).sum(dim=-1) / cond_mask.sum(dim=-1).clamp(min=1.0)

    # Term 2: Unconditional BCE over clamped cumulative probabilities
    cum_p = sacorn_cumprobs(logits).clamp(1e-7, 1.0 - 1e-7)
    uncond_target = (targets_rank.unsqueeze(1) > idx).float()
    bce_uncond = -(
        uncond_target * torch.log(cum_p) + (1.0 - uncond_target) * torch.log(1.0 - cum_p)
    ).mean(dim=-1)

    # Term 3: Squared Earth Mover's Distance between discrete CDFs
    K = n_thr + 1
    p_k = torch.cat(
        [1.0 - cum_p[:, 0:1], cum_p[:, :-1] - cum_p[:, 1:], cum_p[:, -1:]],
        dim=1,
    ).clamp(min=1e-7)
    target_1hot = F.one_hot(targets_rank.clamp(0, K - 1), num_classes=K).float()
    cdf_pred = torch.cumsum(p_k, dim=1)[:, :-1]
    cdf_target = torch.cumsum(target_1hot, dim=1)[:, :-1]
    loss_emd = torch.mean((cdf_pred - cdf_target) ** 2, dim=1)

    return loss_cond + 0.5 * bce_uncond + 1.0 * loss_emd


def sacorn_loss(
    logits: torch.Tensor, targets_rank: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Masked batch average of 3-term ordinal loss (masked out when polyp is absent)."""
    m = mask.float()
    if m.sum() < 1e-6:
        return torch.tensor(0.0, device=logits.device, dtype=torch.float32, requires_grad=True)
    per_sample = corn_loss_fn(logits, targets_rank)
    return (per_sample * m).sum() / m.sum()
