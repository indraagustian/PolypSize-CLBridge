"""Ordinal and auxiliary classification heads for Florence-2 polyp sizing."""

import math
import torch
import torch.nn as nn


class CEHead(nn.Module):
    """Variant B open-loop linear cross-entropy head (d_in -> 4 classes)."""

    def __init__(self, d_in: int = 768, k: int = 4):
        super().__init__()
        self.fc = nn.Linear(d_in, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CoralHead(nn.Module):
    """Variant C open-loop CORAL rank-consistent linear head (shared weight + 3 biases)."""

    def __init__(self, d_in: int = 768, n_thr: int = 3):
        super().__init__()
        self.fc = nn.Linear(d_in, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(n_thr))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x) + self.bias


def sacorn_cumprobs(logits: torch.Tensor) -> torch.Tensor:
    """Compute monotonic cumulative exceedance probabilities P(y > k | x) = prod_{j<=k} sigma(z_j)."""
    cond_p = torch.sigmoid(logits.float())
    return torch.cumprod(cond_p, dim=-1)


def sacorn_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert cumulative exceedance probabilities into 4 normalized class probabilities."""
    cum_p = sacorn_cumprobs(logits)
    return torch.cat(
        [1.0 - cum_p[:, 0:1], cum_p[:, :-1] - cum_p[:, 1:], cum_p[:, -1:]],
        dim=1,
    )


def sacorn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Return argmax predicted ordinal bin index in {0, 1, 2, 3}."""
    return sacorn_probs(logits).argmax(dim=-1)


class SACornHead(nn.Module):
    """Variant D (Open-Loop, use_bridge=False): Spatial-Attentive CORN head (6,161 params at d_in=768)."""

    def __init__(self, d_in: int = 768, n_thr: int = 3):
        super().__init__()
        self.d_in = d_in
        self.n_thr = n_thr
        self.k = n_thr + 1
        self.use_bridge = False
        self.scale = 1.0 / math.sqrt(d_in)

        self.norm_in = nn.LayerNorm(d_in)
        self.attn_q = nn.Linear(d_in, 1)
        self.fg_mix = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5

        self.norm_pool = nn.LayerNorm(d_in)
        self.fc_ord = nn.Linear(d_in + 4, n_thr)
        nn.init.constant_(self.fc_ord.bias, 0.25)

    def _pool_and_logits(self, feats: torch.Tensor):
        if feats.dim() == 2:
            feats = feats.unsqueeze(1).expand(-1, 577, -1)
        cls_tok = feats[:, 0, :]
        patches = feats[:, 1:, :] if feats.shape[1] > 1 else feats
        M = patches.shape[1]

        p_norm = self.norm_in(patches)
        s = self.attn_q(p_norm).squeeze(-1) * self.scale
        a = torch.softmax(s.float(), dim=1).to(feats.dtype).unsqueeze(-1)

        fg_mean = (a * patches).sum(dim=1)
        mix = torch.sigmoid(self.fg_mix.to(feats.dtype))
        h_vis = self.norm_pool((1.0 - mix) * cls_tok + mix * fg_mean)

        # 4D spatial activation descriptors s_area computed in fp32 for stability
        gate_p = torch.sigmoid(s.float() / self.scale)
        area_mean = gate_p.mean(dim=1, keepdim=True)
        area_std = gate_p.std(dim=1, keepdim=True)
        area_max = torch.tanh(s.float().max(dim=1, keepdim=True)[0])
        af = a.squeeze(-1).float().clamp(min=1e-8)
        ent = -(af * torch.log(af)).sum(dim=1, keepdim=True) / max(math.log(M), 1.0)
        area_stats = torch.cat([area_mean, area_std, area_max, ent], dim=1).to(feats.dtype)

        h_ord = torch.cat([h_vis, area_stats], dim=1)
        logits = self.fc_ord(h_ord)
        return logits, fg_mean, area_stats, a

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self._pool_and_logits(feats)
        return logits

    def forward_bridge(self, feats: torch.Tensor, **kwargs):
        logits, _, _, _ = self._pool_and_logits(feats)
        return feats, logits


class CLBridgeHead(SACornHead):
    """Variant E (Closed-Loop, use_bridge=True): Closed-Loop Metric Token Bridge (16,916 params at d_in=768)."""

    def __init__(self, d_in: int = 768, n_thr: int = 3, use_bridge: bool = True):
        super().__init__(d_in=d_in, n_thr=n_thr)
        self.use_bridge = use_bridge
        d_metric = self.k + n_thr + 4  # 4 class probs + 3 cum probs + 4 area stats = 11D
        self.bridge_embed = nn.Sequential(
            nn.Linear(d_metric, d_in),
            nn.LayerNorm(d_in),
        )
        self.fg_scale = nn.Parameter(torch.tensor(0.5))
        self.gate_global = nn.Parameter(torch.zeros(1))
        self.gate_spatial = nn.Parameter(torch.zeros(1))

    def compute_bridge_payload(self, feats: torch.Tensor):
        """Build 11D metric descriptor and compute additive modulation payloads."""
        logits, fg_mean, area_stats, a = self._pool_and_logits(feats)
        cum_p = sacorn_cumprobs(logits)
        cls_p = torch.cat(
            [1.0 - cum_p[:, 0:1], cum_p[:, :-1] - cum_p[:, 1:], cum_p[:, -1:]],
            dim=1,
        ).to(feats.dtype)
        metric_desc = torch.cat([cls_p, cum_p.to(feats.dtype), area_stats], dim=1)
        m_vec = self.bridge_embed(metric_desc)

        fg_diff = fg_mean - feats[:, 0, :]
        f_sc = torch.sigmoid(self.fg_scale.to(feats.dtype))
        b_glob = (m_vec + f_sc * fg_diff).unsqueeze(1)
        b_spat = m_vec.unsqueeze(1)
        return logits, b_glob, b_spat, a

    def forward_bridge(
        self,
        feats: torch.Tensor,
        bridge_mode: str = "normal",
        external_payload=None,
    ):
        """Modulate visual Token 0 and 576 spatial patch tokens prior to BART encoding."""
        logits, b_glob, b_spat, a = self.compute_bridge_payload(feats)
        if feats.dim() == 2 or not self.use_bridge or bridge_mode == "zero_gates":
            return feats, logits
        if external_payload is not None:
            b_glob, b_spat, a = external_payload

        g_g = torch.tanh(self.gate_global.to(feats.dtype))
        g_s = torch.tanh(self.gate_spatial.to(feats.dtype))
        tok0 = feats[:, 0:1, :] + g_g * b_glob.to(feats.dtype)
        M = feats[:, 1:, :].shape[1]
        tok_p = feats[:, 1:, :] + g_s * (M * a.to(feats.dtype)) * b_spat.to(feats.dtype)
        return torch.cat([tok0, tok_p], dim=1), logits
