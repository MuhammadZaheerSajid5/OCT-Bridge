import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from .utils import (
    GLOBAL_CLASSES, KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES,
    DOMAIN_KERMANY, DOMAIN_OCTC8
)

class TimmFeatureBackbone(nn.Module):
    def __init__(self, name, pretrained=True):
        super().__init__()
        self.net = timm.create_model(
            name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-2, -1),
        )
        channels = self.net.feature_info.channels()
        self.early_channels = channels[0]
        self.deep_channels = channels[1]

    def forward(self, x):
        early, deep = self.net(x)
        return early, deep

class NormalAnatomyResidualizer(nn.Module):
    """
    Learns normal-anatomy prototypes and subtracts the matched normal reference
    from each retinal feature token. A vertical-position prior encourages
    prototypes to specialize at different retinal depths without requiring masks.
    """
    def __init__(
        self, dim, num_prototypes=8, temperature=0.10,
        vertical_bias_strength=2.0
    ):
        super().__init__()
        self.dim = dim
        self.num_prototypes = num_prototypes
        self.temperature = temperature
        self.vertical_bias_strength = vertical_bias_strength
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, dim) * 0.02)
        anchors = torch.linspace(0.05, 0.95, num_prototypes)
        anchors = torch.logit(anchors.clamp(0.01, 0.99))
        self.anchor_logits = nn.Parameter(anchors)

    def forward(self, x):
        # x: [B,D,H,W]
        B, D, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B,N,D]
        t = F.normalize(tokens, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        sim = torch.einsum("bnd,kd->bnk", t, p) / self.temperature

        y = torch.linspace(0, 1, H, device=x.device)
        y = y[:, None].expand(H, W).reshape(-1)  # [N]
        anchors = torch.sigmoid(self.anchor_logits)  # [K]
        vertical_bias = -torch.abs(y[:, None] - anchors[None, :])
        sim = sim + self.vertical_bias_strength * vertical_bias[None, :, :]

        attn = sim.softmax(dim=-1)
        normal_ref = torch.einsum("bnk,kd->bnd", attn, self.prototypes)
        residual = tokens - normal_ref
        residual_map = residual.transpose(1, 2).reshape(B, D, H, W)
        return residual_map, attn, normal_ref

class BiSSM1D(nn.Module):
    """
    Lightweight self-contained bidirectional state-space-inspired sequence mixer.
    It uses a stable learnable exponential state recurrence in both directions.
    This is intentionally implemented without mamba-ssm so the project is portable.
    """
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2)
        self.local = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.decay_logits = nn.Parameter(torch.zeros(dim))
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def _scan(self, u, reverse=False):
        # u: [B,L,D]
        if reverse:
            u = torch.flip(u, dims=[1])
        a = torch.sigmoid(self.decay_logits).view(1, 1, -1)
        h = torch.zeros_like(u[:, 0:1, :])
        outs = []
        for i in range(u.shape[1]):
            xt = u[:, i:i+1, :]
            h = a * h + (1.0 - a) * xt
            outs.append(h)
        y = torch.cat(outs, dim=1)
        if reverse:
            y = torch.flip(y, dims=[1])
        return y

    def forward(self, x):
        residual = x
        x = self.norm(x)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = self.local(u.transpose(1, 2)).transpose(1, 2)
        y = 0.5 * (self._scan(u, False) + self._scan(u, True))
        y = y * torch.sigmoid(gate)
        y = self.out_proj(y)
        return residual + self.dropout(y)

class RetinalEvidenceMixer(nn.Module):
    def __init__(self, dim, layers=2, dropout=0.1):
        super().__init__()
        self.row_layers = nn.ModuleList([BiSSM1D(dim, dropout) for _ in range(layers)])
        self.col_layers = nn.ModuleList([BiSSM1D(dim, dropout) for _ in range(layers)])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )

    def forward(self, x):
        B, D, H, W = x.shape
        rows = x.permute(0, 2, 3, 1).reshape(B * H, W, D)
        cols = x.permute(0, 3, 2, 1).reshape(B * W, H, D)
        for m in self.row_layers:
            rows = m(rows)
        for m in self.col_layers:
            cols = m(cols)
        row_map = rows.reshape(B, H, W, D).permute(0, 3, 1, 2)
        col_map = cols.reshape(B, W, H, D).permute(0, 3, 2, 1)
        return x + self.fuse(0.5 * (row_map + col_map))

class StyleStatistics(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=1)

    def forward(self, x):
        x = self.proj(x)
        mu = x.mean(dim=(2,3), keepdim=True)
        sigma = torch.sqrt(x.var(dim=(2,3), keepdim=True, unbiased=False) + 1e-6)
        return mu, sigma

def counterfactual_style_transfer(content, style_mu, style_sigma):
    mu = content.mean(dim=(2,3), keepdim=True)
    sigma = torch.sqrt(content.var(dim=(2,3), keepdim=True, unbiased=False) + 1e-6)
    normalized = (content - mu) / sigma
    return normalized * style_sigma + style_mu

class PrototypeBridge(nn.Module):
    def __init__(self, dim, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.kermany_prototypes = nn.Parameter(
            torch.randn(len(KERMANY_GLOBAL_INDICES), dim) * 0.02
        )
        self.octc8_prototypes = nn.Parameter(
            torch.randn(len(OCTC8_GLOBAL_INDICES), dim) * 0.02
        )
        self.register_buffer(
            "k_global", torch.tensor(KERMANY_GLOBAL_INDICES, dtype=torch.long)
        )
        self.register_buffer(
            "c8_global", torch.tensor(OCTC8_GLOBAL_INDICES, dtype=torch.long)
        )

    def forward(self, z, domains):
        z = F.normalize(z, dim=-1)
        kp = F.normalize(self.kermany_prototypes, dim=-1)
        cp = F.normalize(self.octc8_prototypes, dim=-1)

        logits = z.new_full((z.shape[0], len(GLOBAL_CLASSES)), -1e4)
        k_mask = domains == DOMAIN_KERMANY
        c_mask = domains == DOMAIN_OCTC8

        if k_mask.any():
            lk = z[k_mask] @ kp.t() / self.temperature
            rows = torch.where(k_mask)[0]
            logits[rows[:, None], self.k_global[None, :]] = lk
        if c_mask.any():
            lc = z[c_mask] @ cp.t() / self.temperature
            rows = torch.where(c_mask)[0]
            logits[rows[:, None], self.c8_global[None, :]] = lc
        return logits

    def shared_prototypes(self):
        # Kermany bank order is exactly CNV,DME,DRUSEN,NORMAL.
        # OCT-C8 indices in its 8-class bank:
        c8_positions = torch.tensor([1, 3, 5, 7], device=self.octc8_prototypes.device)
        return self.kermany_prototypes, self.octc8_prototypes[c8_positions]

class OCTBridge(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        mcfg = cfg["model"]
        self.cfg = cfg
        self.enable_nar = mcfg.get("enable_nar", True)
        self.enable_brem = mcfg.get("enable_brem", True)
        self.enable_cf = mcfg.get("enable_counterfactual_style", True)

        self.backbone = TimmFeatureBackbone(
            mcfg["backbone"], pretrained=mcfg.get("pretrained", True)
        )
        dim = mcfg["embed_dim"]
        self.deep_proj = nn.Conv2d(self.backbone.deep_channels, dim, kernel_size=1)
        self.style_stats = StyleStatistics(self.backbone.early_channels, dim)

        self.nar = NormalAnatomyResidualizer(
            dim=dim,
            num_prototypes=mcfg["num_normal_prototypes"],
            temperature=mcfg["nar_temperature"],
            vertical_bias_strength=mcfg["vertical_bias_strength"],
        )
        self.brem = RetinalEvidenceMixer(
            dim=dim,
            layers=mcfg["ssm_layers"],
            dropout=mcfg["ssm_dropout"],
        )
        self.pool_norm = nn.LayerNorm(dim)
        self.bridge = PrototypeBridge(
            dim=dim, temperature=mcfg["prototype_temperature"]
        )

    def encode_pathology(self, feature_map):
        if self.enable_brem:
            feature_map = self.brem(feature_map)
        z = feature_map.mean(dim=(2,3))
        return self.pool_norm(z), feature_map

    def forward(self, images, domains, cf_permutation=None, return_maps=False):
        early, deep = self.backbone(images)
        projected = self.deep_proj(deep)
        if return_maps and projected.requires_grad:
            projected.retain_grad()

        style_mu, style_sigma = self.style_stats(early)

        if self.enable_nar:
            residual, nar_attn, normal_ref = self.nar(projected)
        else:
            residual = projected
            nar_attn = None
            normal_ref = None

        z, evidence_map = self.encode_pathology(residual)
        logits = self.bridge(z, domains)

        cf_logits = None
        cf_embedding = None
        if self.enable_cf and cf_permutation is not None:
            swapped = counterfactual_style_transfer(
                residual,
                style_mu[cf_permutation],
                style_sigma[cf_permutation],
            )
            cf_embedding, _ = self.encode_pathology(swapped)
            cf_logits = self.bridge(cf_embedding, domains)

        out = {
            "logits": logits,
            "embedding": z,
            "residual_map": residual,
            "evidence_map": evidence_map,
            "nar_attention": nar_attn,
            "normal_reference": normal_ref,
            "cf_logits": cf_logits,
            "cf_embedding": cf_embedding,
        }
        if return_maps:
            out["projected_feature"] = projected
        return out
