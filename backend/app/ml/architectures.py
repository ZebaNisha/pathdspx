"""Self-contained PyTorch architectures matching the trained PathDSP-X checkpoints."""

from __future__ import annotations

from typing import Any
import torch
from torch import nn


class BaselineFNN(nn.Module):
    """Baseline feedforward neural network (Linear -> ReLU -> Dropout stack)."""

    def __init__(self, in_dim: int, hidden: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = int(in_dim)
        for width in hidden:
            layers.append(nn.Linear(prev_dim, int(width)))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=float(dropout)))
            prev_dim = int(width)
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PathDSPX(nn.Module):
    """Modality-wise encoder network with explicit drug-cell interaction block."""

    BLOCK_ORDER = ("drug", "dg", "exp", "mut", "cnv")

    def __init__(self, dims: dict[str, int], cfg: dict[str, Any]) -> None:
        super().__init__()
        x_cfg = cfg["x_model"] if "x_model" in cfg else cfg
        enc_dim = int(x_cfg["enc_dim"])
        drug_dropout = float(x_cfg["drug_dropout"])
        dropout = float(x_cfg["dropout"])
        head_hidden = [int(h) for h in x_cfg.get("head_hidden", [256, 64])]

        self.dims = {name: int(dims[name]) for name in self.BLOCK_ORDER}
        self.slices: dict[str, tuple[int, int]] = {}
        offset = 0
        for name in self.BLOCK_ORDER:
            d_m = self.dims[name]
            self.slices[name] = (offset, offset + d_m)
            offset += d_m
        self.total_dim = offset

        encoders: dict[str, nn.Module] = {}
        for name in self.BLOCK_ORDER:
            p_drop = drug_dropout if name == "drug" else dropout
            encoders[name] = nn.Sequential(
                nn.Linear(self.dims[name], enc_dim),
                nn.LayerNorm(enc_dim),
                nn.GELU(),
                nn.Dropout(p=p_drop),
            )
        self.encoders = nn.ModuleDict(encoders)
        self.drug_proj = nn.Linear(2 * enc_dim, enc_dim)
        self.cell_proj = nn.Linear(3 * enc_dim, enc_dim)

        h1, h2 = head_hidden
        self.head = nn.Sequential(
            nn.Linear(4 * enc_dim, h1),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded: dict[str, torch.Tensor] = {}
        for name in self.BLOCK_ORDER:
            start, end = self.slices[name]
            encoded[name] = self.encoders[name](x[:, start:end])

        d = self.drug_proj(torch.cat([encoded["drug"], encoded["dg"]], dim=-1))
        c = self.cell_proj(
            torch.cat([encoded["exp"], encoded["mut"], encoded["cnv"]], dim=-1)
        )
        z = torch.cat([d, c, d * c, torch.abs(d - c)], dim=-1)
        return self.head(z).squeeze(-1)
