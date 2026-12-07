# -*- coding: utf-8 -*-
"""
Refined stress-relaxation plugin for the six Manufacturing Letters models.

This plugin provides the 51-56 models (Power Law 1-3 and Logarithmic 4-6)
used in the journal-grade PINN workflow.

No external dependencies beyond numpy.
"""

from __future__ import annotations
import math
import sys
from typing import Callable, Dict, List, Optional, Tuple, Any
import numpy as np

# -----------------------------
# constants & small helpers
# -----------------------------
R_GAS = 8.31446261815324  # J/(mol*K)
K_BOLTZ = 1.380649e-23    # J/K

_MAX_LOG = math.log(sys.float_info.max)

def _sinh(x: float) -> float:
    ax = abs(x)
    if ax > _MAX_LOG:
        return math.copysign(float('inf'), x)
    if ax > 20.0:
        exp_ax = math.exp(ax)
        val = 0.5 * exp_ax
        return math.copysign(val, x)
    return math.sinh(x)

def _sign(x: float) -> float:
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)

def _pos(x: float) -> float:
    return x if x > 0.0 else 0.0

def _safe_log(x: np.ndarray, tiny: float = 1e-30) -> np.ndarray:
    return np.log(np.maximum(x, tiny))

# -----------------------------
# Registry scaffolding
# -----------------------------
class ModelDef:
    def __init__(self,
                 key: str,
                 kind: str,
                 doc: str,
                 params: List[str],
                 sigma_func: Optional[Callable] = None,
                 numeric_id: Optional[int] = None):
        self.key = key
        self.kind = kind
        self.doc = doc
        self.params = params
        self.sigma_func = sigma_func
        self.numeric_id = numeric_id

_REGISTRY: Dict[str, ModelDef] = {}
_ID_TO_KEY: Dict[int, str] = {}

def _register(model: ModelDef):
    _REGISTRY[model.key] = model
    if model.numeric_id is not None:
        _ID_TO_KEY[model.numeric_id] = model.key

def catalog() -> List[Dict[str, Any]]:
    items = []
    for k, m in _REGISTRY.items():
        items.append({
            "id": m.numeric_id,
            "key": m.key,
            "kind": m.kind,
            "params": m.params,
            "doc": m.doc
        })
    items.sort(key=lambda d: (10000 if d["id"] is None else d["id"], d["key"]))
    return items

def _get_model_key(model: Any) -> str:
    if isinstance(model, int):
        if model not in _ID_TO_KEY:
            raise KeyError(f"Unknown model id: {model}")
        return _ID_TO_KEY[model]
    elif isinstance(model, str):
        if model not in _REGISTRY:
            raise KeyError(f"Unknown model key: '{model}'")
        return model
    else:
        raise TypeError("model must be int id or str key")

# -----------------------------
# Model Implementations (51-56)
# -----------------------------

def _sigma_power_law_model_1(t, a, m, n, P_star, params, sigma_i):
    sigma_i = float(params["sigma_i"])
    P_star = float(params["P_star"])
    m = float(params["m"])
    a = float(params["a"])
    n = float(params["n"])
    base = -P_star * (1.0 - m) * (t + a)
    term = np.power(np.abs(base), -n)
    return sigma_i + term

def _sigma_power_law_model_2(t, a, C, n, chi, params, sigma_i):
    sigma_i = float(params["sigma_i"])
    chi = float(params["chi"])
    a = float(params["a"])
    C = float(params["C"])
    n = float(params["n"])
    inner = chi * np.log(np.maximum(t + a, 1e-9)) + C
    return sigma_i + np.power(np.abs(inner), -n)

def _sigma_power_law_model_3(t, a, K_prime, n_star, params, sigma_i0):
    sigma_i0 = float(params["sigma_i0"])
    K_prime = float(params["K_prime"])
    a = float(params["a"])
    n_star = float(params["n_star"])
    return sigma_i0 + K_prime * np.power(t + a, -n_star)
    
def _sigma_log_model_4(t, E, eps_tot, s0, alpha, beta, params, sigma0):
    s0 = float(params.get("sigma0", sigma0 if sigma0 is not None else E * eps_tot))
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    
    return s0 - alpha * np.log(np.abs(1.0 + beta * t))

def _sigma_log_model_5(t, E, eps_tot, alpha_bar, beta_0, params, sigma0):
    s0 = float(params.get("sigma0", sigma0 if sigma0 is not None else E * eps_tot))
    alpha_bar = float(params["alpha_bar"])
    beta_0 = float(params["beta_0"])
    lam = float(params["lambda"])
    
    inner = 1.0 + beta_0 * np.exp(lam * t)
    return s0 - alpha_bar * np.log(np.abs(inner))

def _sigma_log_model_6(t, E, eps_tot, s0, alpha, beta_bar, params, sigma0):
    s0 = float(params.get("sigma0", sigma0 if sigma0 is not None else E * eps_tot))
    alpha = float(params["alpha"])
    beta_bar = float(params["beta_bar"])
    a = float(params["a"])
    lam = float(params["lambda"])
    
    time_ratio = (t + a) / a
    geom_term = np.power(np.abs(time_ratio), 1.0 - lam)
    log_content = 1.0 + beta_bar * (geom_term - 1.0)
    
    return s0 - alpha * np.log(np.abs(log_content))

# -----------------------------
# Build registry
# -----------------------------
_register(ModelDef("power_law_model_1", "explicit",
                   "1) Power law Model 1.",
                   ["sigma_i", "P_star", "m", "a", "n"],
                   sigma_func=_sigma_power_law_model_1, numeric_id=1))

_register(ModelDef("power_law_model_2", "explicit",
                   "2) Power law Model 2.",
                   ["sigma_i", "chi", "a", "C", "n"],
                   sigma_func=_sigma_power_law_model_2, numeric_id=2))

_register(ModelDef("power_law_model_3", "explicit",
                   "3) Power law Model 3.",
                   ["sigma_i0", "K_prime", "a", "n_star"],
                   sigma_func=_sigma_power_law_model_3, numeric_id=3))
_register(ModelDef("log_model_4", "explicit",
                   "4) Logarithmic Model 4.",
                   ["alpha", "beta", "sigma0?"],
                   sigma_func=_sigma_log_model_4, numeric_id=4))

_register(ModelDef("log_model_5", "explicit",
                   "5) Logarithmic Model 5.",
                   ["alpha_bar", "beta_0", "lambda", "sigma0?"],
                   sigma_func=_sigma_log_model_5, numeric_id=5))

_register(ModelDef("log_model_6", "explicit",
                   "6) Logarithmic Model 6.",
                   ["alpha", "beta_bar", "a", "lambda", "sigma0?"],
                   sigma_func=_sigma_log_model_6, numeric_id=6))

# -----------------------------
# Simulation driver
# -----------------------------
def simulate_relaxation(model: int | str,
                        t: np.ndarray,
                        E: float,
                        eps_tot: float,
                        *,
                        T: float = 298.15,
                        params: Optional[Dict[str, Any]] = None,
                        sigma0: Optional[float] = None) -> Dict[str, Any]:
    params = dict(params or {})
    key = _get_model_key(model)
    mdef = _REGISTRY[key]
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t must be a 1D vector with at least two time points")

    if sigma0 is None:
        sigma0 = E * eps_tot

    if mdef.kind == "explicit":
        sigma = mdef.sigma_func(t, E, eps_tot, T, params, sigma0)
        return {"sigma": sigma,
                "state": {},
                "meta": {"model": key, "id": mdef.numeric_id, "kind": mdef.kind}}
    else:
        raise ValueError(f"Model {key} is not supported in this simplified plugin.")

def describe(model: int | str) -> str:
    key = _get_model_key(model)
    m = _REGISTRY[key]
    pid = f"{m.numeric_id}) " if m.numeric_id is not None else ""
    ptxt = ", ".join(m.params)
    return f"{pid}{m.key}: {m.doc}  params=[{ptxt}]"