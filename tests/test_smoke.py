"""Lightweight smoke tests that run without external datasets or a GUI display."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import journal_pinn_app
import journal_pinn_core as core
import relaxation_plugin


ROOT = Path(__file__).resolve().parent.parent


def test_six_models_and_plugin_catalog_present() -> None:
    assert len(core.MODEL_KEYS) == 6
    assert len(relaxation_plugin.catalog()) == 6


def test_analytic_models_evaluate_and_satisfy_initial_condition() -> None:
    t = np.linspace(0.0, 60.0, 121)
    sigma0 = 320.0
    scale = 20.0
    for key, model in core.SIX_MODELS.items():
        params = {spec.name: spec.default for spec in model.parameter_specs}
        pred = core.evaluate_model_numpy(key, t, params, sigma0, scale)
        assert pred.shape == t.shape
        assert np.all(np.isfinite(pred))
        assert np.isclose(pred[0], sigma0, atol=1e-9)


def test_universal_hybrid_pinn_hard_initial_condition() -> None:
    pinn = core.UniversalHybridPINN(len(core.PARAMETER_NAMES)).to(dtype=torch.float64)
    t_norm = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    model_idx = torch.tensor([0, 0, 0], dtype=torch.long)
    cond_idx = torch.tensor([0, 0, 0], dtype=torch.long)
    strain = torch.tensor([0.3, 0.3, 0.3], dtype=torch.float64)
    param_feat = torch.zeros((3, len(core.PARAMETER_NAMES)), dtype=torch.float64)
    sigma0_norm = torch.ones(3, dtype=torch.float64)
    scale_norm = torch.ones(3, dtype=torch.float64)

    corr = pinn.correction(t_norm, model_idx, cond_idx, strain, param_feat, sigma0_norm, scale_norm)
    assert corr.shape == (3,)
    assert float(corr[0].item()) == 0.0


def test_synthetic_fit_and_pinn_smoke() -> None:
    t = np.linspace(0.0, 60.0, 80)
    true_params = {"alpha_factor": 0.5, "beta": 0.8}
    sigma = core.evaluate_model_numpy("paper_model_4", t, true_params, 310.0, 15.0)
    curve = core.RelaxationCurve(
        curve_id="ST_30",
        condition="ST",
        strain_level=0.30,
        time_s=t,
        stress_mpa=sigma,
        source="synthetic_smoke",
    )
    cfg = core.PipelineConfig(
        model_keys=("paper_model_4",),
        fit_starts=2,
        fit_adam_steps=80,
        fit_lbfgs_iter=20,
        pinn_points_per_fit=40,
        pinn_adam_steps=30,
        pinn_lbfgs_iter=10,
        pinn_residual_finetune_steps=10,
        device="cpu",
    )
    fit = core.fit_curve_model(curve, "paper_model_4", cfg)
    assert fit.accepted
    assert fit.r2 > 0.999

    pinn, history = core.train_universal_pinn({"ST_30": curve}, [fit], cfg)
    assert len(history) > 0
    metrics = core.evaluate_pinn_metrics(pinn, {"ST_30": curve}, [fit], torch.device("cpu"))
    assert len(metrics) == 1
    assert metrics[0].evaluated


def test_cli_help_exits_zero() -> None:
    parser = journal_pinn_app.build_parser()
    assert parser is not None
    proc = subprocess.run(
        [sys.executable, str(ROOT / "journal_pinn_app.py"), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--run" in proc.stdout
