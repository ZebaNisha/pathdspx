"""Feature and pathway attribution engine (SHAP GradientExplainer or 50-step Integrated Gradients)."""

from __future__ import annotations

import importlib.util
import logging
from typing import Literal

import numpy as np
import torch

from app.schemas.prediction import (
    BlockContribution,
    ExplanationPayload,
    FeatureContribution,
    PathwayContribution,
)

logger = logging.getLogger("pathdsp.explainer")

BLOCK_DISPLAY = {
    "chem": "CHEM (Morgan FP)",
    "maccs": "MACCS Structural Keys",
    "desc": "RDKit 2D Descriptors",
    "dg": "DG-Net (Drug Target Pathways)",
    "exp": "EXP (Gene Expression Pathways)",
    "mut": "MUT-Net (Mutation Pathways)",
    "cnv": "CNV-Net (Copy Number Pathways)",
}

PATHWAY_PREFIXES = {
    "dg": "TARGETnNEIGHBOR_",
    "exp": "EXP_",
    "mut": "MUT_",
    "cnv": "CNV_",
}


def strip_pathway_prefix(col_name: str, block: str) -> str:
    """Strip modality prefix from pathway feature name."""
    prefix = PATHWAY_PREFIXES.get(block, "")
    if prefix and col_name.startswith(prefix):
        return col_name[len(prefix) :]
    return col_name


def _direction(val: float) -> Literal["increases_sensitivity", "decreases_sensitivity", "neutral"]:
    if val > 1e-6:
        return "increases_sensitivity"
    if val < -1e-6:
        return "decreases_sensitivity"
    return "neutral"


def _compute_integrated_gradients(
    model: torch.nn.Module, x_scaled: np.ndarray, steps: int = 50
) -> np.ndarray:
    """Compute exact 50-step Integrated Gradients from zero baseline in scaled space."""
    x_t = torch.from_numpy(x_scaled)
    alphas = torch.linspace(0.0, 1.0, steps=steps + 1)[1:]
    grad_sum = torch.zeros_like(x_t)
    for alpha in alphas:
        inp = (x_t * alpha).detach().requires_grad_(True)
        out = model(inp).sum()
        grad = torch.autograd.grad(out, inp)[0]
        grad_sum += grad.detach()
    ig = (x_t * (grad_sum / float(steps))).squeeze(0).detach().cpu().numpy().astype(np.float64)
    return ig


class ModelExplainer:
    """Computes genuine local model attributions without inventing values."""

    def __init__(self, ig_steps: int = 50) -> None:
        self.ig_steps = int(ig_steps)
        self.has_shap = importlib.util.find_spec("shap") is not None

    @property
    def backend_name(self) -> str:
        return (
            "shap.GradientExplainer (with IG fallback)"
            if self.has_shap
            else f"integrated_gradients_{self.ig_steps}_steps (shap not installed)"
        )

    def explain(
        self,
        model: torch.nn.Module,
        raw_vector: np.ndarray,
        scaled_vector: np.ndarray,
        feature_names: list[str],
        block_labels: list[str],
        global_pathways: list[dict[str, str | float]],
    ) -> ExplanationPayload:
        """Compute local feature, pathway, and block attributions."""
        method_used = f"integrated_gradients_{self.ig_steps}_steps"
        attrs: np.ndarray | None = None

        if self.has_shap:
            try:
                import shap  # type: ignore

                class _Wrap(torch.nn.Module):
                    def __init__(self, m: torch.nn.Module) -> None:
                        super().__init__()
                        self.m = m

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        return self.m(x).unsqueeze(-1)

                bg = torch.zeros_like(torch.from_numpy(scaled_vector))
                explainer = shap.GradientExplainer(_Wrap(model), bg)
                sv = explainer.shap_values(torch.from_numpy(scaled_vector))
                if isinstance(sv, list):
                    sv = sv[0]
                arr = np.asarray(sv, dtype=np.float64).reshape(-1)
                if arr.shape[0] == len(feature_names) and np.all(np.isfinite(arr)):
                    attrs = arr
                    method_used = "shap.GradientExplainer"
            except Exception as exc:
                logger.warning("SHAP failed (%s); falling back to Integrated Gradients.", exc)

        if attrs is None:
            attrs = _compute_integrated_gradients(model, scaled_vector, steps=self.ig_steps)

        scaled_flat = scaled_vector.reshape(-1)

        # Block aggregation
        block_stats: dict[str, dict[str, float]] = {}
        total_abs = float(np.sum(np.abs(attrs))) or 1.0
        for bl, attr_val in zip(block_labels, attrs):
            rec = block_stats.setdefault(bl, {"abs_sum": 0.0, "signed_sum": 0.0, "count": 0.0})
            rec["abs_sum"] += float(abs(attr_val))
            rec["signed_sum"] += float(attr_val)
            rec["count"] += 1.0

        block_contribs = [
            BlockContribution(
                block=bl,
                label=BLOCK_DISPLAY.get(bl, bl.upper()),
                mean_abs_attribution=round(vals["abs_sum"] / max(1.0, vals["count"]), 6),
                signed_attribution=round(vals["signed_sum"], 6),
                share_pct=round(vals["abs_sum"] / total_abs * 100.0, 2),
                n_features=int(vals["count"]),
            )
            for bl, vals in sorted(
                block_stats.items(), key=lambda kv: kv[1]["abs_sum"], reverse=True
            )
        ]

        # Pathway-level contributions (across pathway modalities dg, exp, mut, cnv)
        pw_entries: list[PathwayContribution] = []
        for fn, bl, raw_v, attr_v in zip(feature_names, block_labels, raw_vector, attrs):
            if bl not in ("dg", "exp", "mut", "cnv"):
                continue
            pw_entries.append(
                PathwayContribution(
                    pathway=strip_pathway_prefix(fn, bl),
                    block=bl.upper(),
                    enrichment_score=round(float(raw_v), 5),
                    attribution=round(float(attr_v), 6),
                    abs_attribution=round(float(abs(attr_v)), 6),
                    direction=_direction(float(attr_v)),
                )
            )
        top_pathways = sorted(pw_entries, key=lambda x: x.abs_attribution, reverse=True)[:20]

        # Top individual features across all blocks
        feat_entries = [
            FeatureContribution(
                feature=fn,
                block=bl.upper(),
                raw_value=round(float(rv), 5),
                scaled_value=round(float(sv), 5),
                attribution=round(float(av), 6),
                abs_attribution=round(float(abs(av)), 6),
                direction=_direction(float(av)),
            )
            for fn, bl, rv, sv, av in zip(feature_names, block_labels, raw_vector, scaled_flat, attrs)
        ]
        top_features = sorted(feat_entries, key=lambda x: x.abs_attribution, reverse=True)[:15]

        return ExplanationPayload(
            is_demo=False,
            method=method_used,
            caveat=(
                "Local attributions are associative gradient attributions from a zero baseline "
                "in scaled space, not causal biological effects. DG-Net pathway features are constant within each drug."
            ),
            block_contributions=block_contribs,
            top_pathways=top_pathways,
            top_features=top_features,
            global_top_pathways=global_pathways,
        )
