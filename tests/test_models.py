"""Tests for BaselineFNN and PathDSPX architectures (S6)."""

from __future__ import annotations

import torch

from src.io_blocks import load_config
from src.models import BaselineFNN, PathDSPX


def test_baseline_fnn_shape_including_batch_one() -> None:
    """Verify BaselineFNN always outputs shape (batch,)."""
    model = BaselineFNN(in_dim=16, hidden=[32, 16], dropout=0.1)
    assert model(torch.randn(5, 16)).shape == (5,)
    assert model(torch.randn(1, 16)).shape == (1,)


def test_pathdspx_forward_params_and_encoder_gradients() -> None:
    """Verify PathDSPX shape, parameter counts for C2/C3, n_exp=187 support, and gradients."""
    cfg = load_config("configs/config.yaml")

    dims_c2 = {"drug": 256, "dg": 196, "exp": 187, "mut": 196, "cnv": 196}
    dims_c3 = {"drug": 256 + 343, "dg": 196, "exp": 187, "mut": 196, "cnv": 196}

    for name, dims in (("C2", dims_c2), ("C3", dims_c3)):
        model = PathDSPX(dims=dims, cfg=cfg)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{name} PathDSPX parameters: {n_params:,}")
        assert n_params > 0

        total_dim = sum(dims.values())
        x = torch.randn(4, total_dim)
        model.zero_grad()
        out = model(x)
        assert out.shape == (4,)

        loss = out.sum()
        loss.backward()

        for mod_name in PathDSPX.BLOCK_ORDER:
            linear = model.encoders[mod_name][0]
            assert linear.weight.grad is not None
            assert float(linear.weight.grad.abs().sum().item()) > 0.0

        assert model.drug_proj.weight.grad is not None
        assert float(model.drug_proj.weight.grad.abs().sum().item()) > 0.0
        assert model.cell_proj.weight.grad is not None
        assert float(model.cell_proj.weight.grad.abs().sum().item()) > 0.0
        assert model(torch.randn(1, total_dim)).shape == (1,)

