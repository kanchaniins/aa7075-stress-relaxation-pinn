"""Production stress-relaxation workflow for the six Manufacturing Letters models.

The module deliberately avoids pandas, scipy and matplotlib.  In this workspace
those packages are currently affected by a NumPy ABI mismatch, while numpy,
torch and openpyxl are usable.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, LBFGS


MODEL_TO_DATA_R2_GATE = 0.995
PINN_TO_MODEL_RMSE_GATE = 0.05
PINN_TO_MODEL_MAX_ABS_GATE = 0.25
PINN_RESIDUAL_RMS_GATE = 1.0e-4
MONOTONE_TOL_MPA = 1.0e-8

CONDITION_TO_INDEX = {"ST": 0, "UA": 1, "PA": 2, "OA": 3}
INDEX_TO_CONDITION = {v: k for k, v in CONDITION_TO_INDEX.items()}


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    default: float
    log_scale: bool = False


@dataclass(frozen=True)
class SixModel:
    key: str
    number: int
    label: str
    family: str
    source_note: str
    parameter_specs: Tuple[ParameterSpec, ...]
    equation_latex: str = ""
    known_limitation: str = ""


@dataclass
class RelaxationCurve:
    curve_id: str
    condition: str
    strain_level: float
    time_s: np.ndarray
    stress_mpa: np.ndarray
    source: str

    @property
    def sigma0(self) -> float:
        return float(self.stress_mpa[0])

    @property
    def duration(self) -> float:
        return float(self.time_s[-1] - self.time_s[0])

    @property
    def observed_drop(self) -> float:
        return float(max(self.stress_mpa[0] - np.nanmin(self.stress_mpa), 1.0e-6))


@dataclass
class FitResult:
    curve_id: str
    model_key: str
    accepted: bool
    admissible: bool
    gate_passed: bool
    reason: str
    params: Dict[str, float]
    expanded_params: Dict[str, float]
    rmse_mpa: float
    r2: float
    max_abs_mpa: float
    stress_drop_mpa: float
    prediction_mpa: np.ndarray = field(repr=False)
    residual_mpa: np.ndarray = field(repr=False)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PinnedPredictionMetrics:
    curve_id: str
    model_key: str
    evaluated: bool
    accepted: bool
    fit_accepted: bool
    joint_accepted: bool
    rmse_to_model_mpa: float
    max_abs_to_model_mpa: float
    residual_rms_norm: float
    reason: str
    fit_reason: str = ""


@dataclass
class PipelineConfig:
    workbook_path: Path = Path("FILES/1-s2.0-S0921509323009784-mmc1.xlsx")
    output_root: Path = Path("journal_runs")
    model_keys: Tuple[str, ...] = (
        "paper_model_1",
        "paper_model_2",
        "paper_model_3",
        "paper_model_4",
        "paper_model_5",
        "paper_model_6",
    )
    curve_ids: Optional[Tuple[str, ...]] = None
    seed: int = 42
    device: str = "auto"
    max_fit_points: int = 800
    fit_starts: int = 8
    fit_adam_steps: int = 450
    fit_lbfgs_iter: int = 80
    pinn_points_per_fit: int = 160
    pinn_adam_steps: int = 1200
    pinn_lbfgs_iter: int = 120
    pinn_residual_finetune_steps: int = 150
    skip_pinn: bool = False
    strict_optional_environment: bool = False
    run_notes: str = ""


@dataclass
class PipelineResult:
    run_dir: Path
    curves: List[RelaxationCurve]
    fit_results: List[FitResult]
    pinn_metrics: List[PinnedPredictionMetrics]
    environment: Dict[str, Any]


@dataclass
class PublicationFigureConfig:
    preset: str = "Elsevier MSEA"
    width_mm: float = 180.0
    height_mm: float = 120.0
    dpi: int = 1000
    font_family: str = "Arial, Helvetica, sans-serif"
    font_size_pt: float = 8.0
    title_size_pt: float = 10.0
    line_width_pt: float = 0.9
    marker_size_pt: float = 1.8
    palette: Tuple[str, ...] = (
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#000000",
    )
    show_grid: bool = True
    legend_position: str = "right"
    include_rejections: bool = True
    predictive_only: bool = False
    best_joint_only: bool = False
    output_formats: Tuple[str, ...] = ("svg", "pdf", "png", "tiff")
    title: str = ""
    x_label: str = "Time (s)"
    y_label: str = "Stress (MPa)"
    legend_title: str = "Model"
    caption_note: str = ""
    filename_prefix: str = "Fig"
    selected_curves: Optional[Tuple[str, ...]] = None
    selected_models: Optional[Tuple[str, ...]] = None


@dataclass
class PublicationFigureSpec:
    figure_type: str
    filename: str
    title: str = ""
    curve_ids: Optional[Tuple[str, ...]] = None
    model_keys: Optional[Tuple[str, ...]] = None


@dataclass
class PublicationFigureExportResult:
    output_dir: Path
    manifest_path: Path
    files: List[Path]
    warnings: List[str] = field(default_factory=list)

PARAMETER_NAMES: Tuple[str, ...] = (
    "drop_factor",
    "gamma",
    "n",
    "h_factor",
    "tau_i",
    "a",
    "alpha_factor",
    "beta",
    "beta0",
    "kappa",
    "lam",
    "m",
)
PARAMETER_INDEX = {name: idx for idx, name in enumerate(PARAMETER_NAMES)}

LITERATURE_REFERENCES: Tuple[Dict[str, str], ...] = (
    {
        "key": "six_model_review",
        "citation": "Krishnaswamy H, Jain J. Stress relaxation test: Issues in modelling and interpretation. Manufacturing Letters 26 (2020) 64-68.",
        "doi": "10.1016/j.mfglet.2020.10.003",
        "local_file": "Literature/1-s2.0-S2213846320301607-main.pdf",
        "role": "Primary source for the six stress-relaxation model forms and known limitations.",
    },
    {
        "key": "aa7075_dataset",
        "citation": "Prasad K, Ansari N, Krishnaswamy H, Jain J. Discrepancy in ductility improvement in repeated stress relaxation of AA7075. Materials Science and Engineering A 885 (2023) 145554.",
        "doi": "10.1016/j.msea.2023.145554",
        "local_file": "Literature/1-s2.0-S0921509323009784-main.pdf",
        "role": "Primary source for AA7075 conditions, single-step stress relaxation data, and advanced logarithmic model parameters.",
    },
    {
        "key": "stress_relaxation_guidelines",
        "citation": "Prasad K, Balaji V, Krishnaswamy H, Phani PS, Carlone P. Rigorous analysis and pragmatic guidelines in estimating strain rate sensitivity using stress relaxation test. Mechanics of Materials 168 (2022) 104279.",
        "doi": "10.1016/j.mechmat.2022.104279",
        "local_file": "Literature/1-s2.0-S016766362200062X-main.pdf",
        "role": "Source for caution around apparent strain-rate sensitivity and transient dislocation-density assumptions.",
    },
    {
        "key": "pinn_method",
        "citation": "Raissi M, Perdikaris P, Karniadakis GE. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics 378 (2019) 686-707.",
        "doi": "10.1016/j.jcp.2018.10.045",
        "local_file": "",
        "role": "Basis for automatic-differentiation residual enforcement in the PINN correction model.",
    },
    {
        "key": "information_criteria",
        "citation": "Shi P, Tsai CL. Regression model selection: a residual likelihood approach. Journal of the Royal Statistical Society Series B 64 (2002) 237-252.",
        "doi": "10.1111/1467-9868.00335",
        "local_file": "",
        "role": "Basis for exporting AIC/AICc/BIC-style model-selection diagnostics alongside fit metrics.",
    },
    {
        "key": "model_family_sources",
        "citation": "The six-model review traces the implemented forms to Johnston-Gilman dislocation-velocity power-law ideas, Dotsenko stress-relaxation analysis, Caillard-Martin thermally activated crystal-plasticity/logarithmic models, Okazaki mobile-dislocation modeling, and Varma advanced logarithmic evolution.",
        "doi": "",
        "local_file": "Literature/1-s2.0-S2213846320301607-main.pdf",
        "role": "Deeper provenance for treating model rejection and limitation discovery as successful benchmark outcomes rather than failed software outcomes.",
    },
)


SIX_MODELS: Dict[str, SixModel] = {
    "paper_model_1": SixModel(
        key="paper_model_1",
        number=1,
        label="Model 1: Okazaki-type power law with evolving internal stress",
        family="power_law",
        source_note=(
            "Table 1 of Krishnaswamy & Jain (2020): power-law relaxation with "
            "time-varying mobile dislocation density and internal stress."
        ),
        parameter_specs=(
            ParameterSpec("drop_factor", 0.05, 8.0, 1.4, log_scale=True),
            ParameterSpec("gamma", 1.0e-5, 1.0e3, 0.2, log_scale=True),
            ParameterSpec("n", 0.01, 5.0, 0.4, log_scale=True),
            ParameterSpec("h_factor", 0.0, 2.0, 0.05),
            ParameterSpec("tau_i", 1.0e-4, 1.0e3, 5.0, log_scale=True),
        ),
        equation_latex=(
            r"\sigma(t)=\sigma_0-d_f\Delta\sigma\left[1-\left(1+\gamma t\right)^{-n}\right]"
            r"+h\Delta\sigma\left[1-\exp\left(-t/\tau_i\right)\right]"
        ),
        known_limitation="Identification is non-unique because internal stress and mobile density effects are coupled.",
    ),
    "paper_model_2": SixModel(
        key="paper_model_2",
        number=2,
        label="Model 2: hyperbolic-density power/log law",
        family="power_law",
        source_note="Table 1 model 2: effective stress varies with a logarithmic time term raised to a power.",
        parameter_specs=(
            ParameterSpec("drop_factor", 0.05, 8.0, 1.3, log_scale=True),
            ParameterSpec("gamma", 1.0e-5, 1.0e3, 0.4, log_scale=True),
            ParameterSpec("a", 1.0e-5, 1.0e2, 0.05, log_scale=True),
            ParameterSpec("n", 0.01, 5.0, 0.5, log_scale=True),
        ),
        equation_latex=(
            r"\sigma(t)=\sigma_0-d_f\Delta\sigma"
            r"\left\{1-\left[1+\gamma\ln\left(1+t/a\right)\right]^{-n}\right\}"
        ),
        known_limitation="The source paper notes an integration issue in the original reference and non-unique parameterization.",
    ),
    "paper_model_3": SixModel(
        key="paper_model_3",
        number=3,
        label="Model 3: modified power law with strain-dependent internal stress",
        family="power_law",
        source_note="Table 1 model 3: sigma = sigma_i(0) + K0 (t+a)^(-n*) with internal-stress correction.",
        parameter_specs=(
            ParameterSpec("drop_factor", 0.05, 8.0, 1.3, log_scale=True),
            ParameterSpec("a", 1.0e-5, 1.0e2, 0.05, log_scale=True),
            ParameterSpec("n", 0.01, 5.0, 0.45, log_scale=True),
        ),
        equation_latex=(
            r"\sigma(t)=\sigma_0-d_f\Delta\sigma"
            r"\left[1-\left(\frac{t+a}{a}\right)^{-n}\right]"
        ),
        known_limitation="Power-law models are infeasible when the long-time slope magnitude is below one.",
    ),
    "paper_model_4": SixModel(
        key="paper_model_4",
        number=4,
        label="Model 4: classical logarithmic model",
        family="logarithmic",
        source_note="Eq. (4) / Table 1 model 4: sigma0 - sigma = alpha ln(1 + beta t).",
        parameter_specs=(
            ParameterSpec("alpha_factor", 0.001, 20.0, 0.5, log_scale=True),
            ParameterSpec("beta", 1.0e-6, 1.0e4, 0.5, log_scale=True),
        ),
        equation_latex=r"\sigma_0-\sigma(t)=\alpha\ln\left(1+\beta t\right)",
        known_limitation="Rigid coupling of mobile dislocation density and velocity gives |S| -> 1 at long time.",
    ),
    "paper_model_5": SixModel(
        key="paper_model_5",
        number=5,
        label="Model 5: modified logarithmic model with exponential density term",
        family="logarithmic",
        source_note="Table 1 model 5: sigma0 - sigma = alpha ln(1 + beta exp(k t) t).",
        parameter_specs=(
            ParameterSpec("alpha_factor", 0.001, 20.0, 0.5, log_scale=True),
            ParameterSpec("beta", 1.0e-6, 1.0e4, 0.5, log_scale=True),
            ParameterSpec("kappa", -0.25, 0.25, -0.005),
        ),
        equation_latex=r"\sigma_0-\sigma(t)=\bar{\alpha}\ln\left(1+\beta\exp(\kappa t)t\right)",
        known_limitation="The 2020 paper notes that negative k can reverse stress relaxation beyond t = -1/k.",
    ),
    "paper_model_6": SixModel(
        key="paper_model_6",
        number=6,
        label="Model 6: Varma advanced logarithmic model",
        family="logarithmic",
        source_note=(
            "Table 1 model 6 and the 2023 AA7075 paper Eq. (4): "
            "sigma0 - sigma = alpha ln[1 + beta(((t+a)/a)^(1-lambda)-1)]."
        ),
        parameter_specs=(
            ParameterSpec("alpha_factor", 0.001, 20.0, 0.5, log_scale=True),
            ParameterSpec("beta", 1.0e-6, 1.0e4, 0.5, log_scale=True),
            ParameterSpec("a", 1.0e-6, 1.0e2, 0.001, log_scale=True),
            ParameterSpec("lam", 0.0, 0.95, 0.1),
        ),
        equation_latex=(
            r"\sigma_0-\sigma(t)=\alpha\ln\left\{1+\beta"
            r"\left[\left(\frac{t+a}{a}\right)^{1-\lambda}-1\right]\right\}"
        ),
        known_limitation="Preferred modified logarithmic form in the supplied literature; lambda controls density evolution.",
    ),
}
MODEL_KEYS = tuple(SIX_MODELS.keys())
MODEL_INDEX = {key: idx for idx, key in enumerate(MODEL_KEYS)}
INDEX_MODEL = {idx: key for key, idx in MODEL_INDEX.items()}


def set_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    value = (requested or "auto").strip().lower()
    if value in {"", "auto", "gpu"}:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if value in {"cpu", "cpu:0"}:
        return torch.device("cpu")
    if value.startswith("cuda"):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        if ":" in value:
            try:
                idx = int(value.split(":", 1)[1])
            except ValueError:
                return torch.device("cpu")
            if idx < 0 or idx >= torch.cuda.device_count():
                return torch.device("cpu")
        return torch.device(value)
    return torch.device("cpu")


def device_report(device: torch.device, requested: str = "auto") -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "requested": requested,
        "resolved": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        payload["cuda_index"] = int(idx)
        payload["cuda_name"] = torch.cuda.get_device_name(idx)
    return payload


def environment_report(strict_optional: bool = False) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "packages": {},
        "warnings": [],
    }
    required = {"numpy", "torch"}
    optional = {"openpyxl", "pandas", "scipy", "matplotlib"}
    for name in ("numpy", "torch", "openpyxl", "pandas", "scipy", "matplotlib"):
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = ""
        if name in optional and not strict_optional:
            if importlib.util.find_spec(name) is None:
                report["packages"][name] = {"ok": False, "version": version, "error": "not installed"}
                report["warnings"].append(
                    f"Optional package {name} is unavailable; numerical pipeline will continue without it."
                )
            else:
                report["packages"][name] = {
                    "ok": None,
                    "version": version,
                    "note": "present but not imported during non-strict check",
                }
            continue
        try:
            mod = importlib.import_module(name)
            report["packages"][name] = {"ok": True, "version": getattr(mod, "__version__", version)}
        except Exception as exc:
            report["packages"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if name in optional:
                report["warnings"].append(
                    f"Optional package {name} is unavailable; numerical pipeline will continue without it."
                )
            if name in required:
                raise RuntimeError(f"Required package {name} is unavailable: {exc}") from exc
    if strict_optional:
        broken = [k for k, v in report["packages"].items() if v["ok"] is not True]
        if broken:
            raise RuntimeError(f"Environment check failed for: {', '.join(broken)}")
    return report


def _finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _curve_id(condition: str, strain_level: float) -> str:
    return f"{condition}_{int(round(strain_level * 100)):02d}"


def _resolve_workbook_path(workbook_path: Path) -> Path:
    path = Path(workbook_path)
    if path.exists():
        return path
    candidates = [
        Path("FILES") / path.name,
        Path.cwd() / "FILES" / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def _column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _xlsx_cell_text(cell: ET.Element, shared_strings: Sequence[str], ns: str) -> str:
    value = cell.find(f"{ns}v")
    if value is None or value.text is None:
        inline = cell.find(f"{ns}is")
        if inline is None:
            return ""
        return "".join(node.text or "" for node in inline.iter(f"{ns}t"))
    text = value.text
    if cell.attrib.get("t") == "s":
        try:
            return shared_strings[int(text)]
        except (ValueError, IndexError):
            return ""
    return text


def _load_xlsx_shared_strings(workbook_path: Path) -> List[str]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(workbook_path) as archive:
        try:
            payload = archive.read("xl/sharedStrings.xml")
        except KeyError:
            return []
    root = ET.fromstring(payload)
    strings: List[str] = []
    for item in root.iter(f"{ns}si"):
        strings.append("".join(node.text or "" for node in item.iter(f"{ns}t")))
    return strings


def _curves_from_sheet4_groups(
    workbook_path: Path,
    data_by_group: Dict[int, Tuple[str, str, float, List[float], List[float]]],
) -> List[RelaxationCurve]:
    curves: List[RelaxationCurve] = []
    for _start_col, (group, condition, strain_level, time_values, stress_values) in data_by_group.items():
        if not time_values:
            continue
        t = np.asarray(time_values, dtype=np.float64)
        s = np.asarray(stress_values, dtype=np.float64)
        order = np.argsort(t, kind="mergesort")
        t = t[order]
        s = s[order]
        keep = np.concatenate(([True], np.diff(t) > 1.0e-12))
        t = t[keep]
        s = s[keep]
        t = t - t[0]
        if t.size < 5:
            continue
        curves.append(
            RelaxationCurve(
                curve_id=_curve_id(condition, strain_level),
                condition=condition,
                strain_level=float(strain_level),
                time_s=t,
                stress_mpa=s,
                source=f"{workbook_path.name}:Sheet4:{group}",
            )
        )
    expected = {_curve_id(c, eps) for c in CONDITION_TO_INDEX for eps in (0.30, 0.75)}
    found = {curve.curve_id for curve in curves}
    missing = sorted(expected - found)
    if missing:
        raise ValueError(f"Workbook extraction missed expected curves: {missing}")
    return sorted(curves, key=lambda c: (CONDITION_TO_INDEX[c.condition], c.strain_level))


def _extract_sheet4_curves_with_stdlib(workbook_path: Path) -> List[RelaxationCurve]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    shared_strings = _load_xlsx_shared_strings(workbook_path)
    data_by_group: Dict[int, Tuple[str, str, float, List[float], List[float]]] = {}
    group_headers: Dict[int, str] = {}
    with ZipFile(workbook_path) as archive:
        with archive.open("xl/worksheets/sheet4.xml") as handle:
            for _event, elem in ET.iterparse(handle, events=("end",)):
                if elem.tag != f"{ns}row":
                    continue
                row_number = int(elem.attrib.get("r", "0") or 0)
                row_values: Dict[int, str] = {}
                for cell in elem.findall(f"{ns}c"):
                    ref = cell.attrib.get("r", "")
                    if not ref:
                        continue
                    row_values[_column_index(ref)] = _xlsx_cell_text(cell, shared_strings, ns)
                if row_number == 1:
                    group_headers = row_values
                elif row_number == 2:
                    column_headers = row_values
                    for start_col in range(0, max(group_headers.keys(), default=-1) + 1, 3):
                        group = group_headers.get(start_col, "")
                        if not group:
                            continue
                        parts = str(group).split("-Strain")
                        if len(parts) != 2:
                            continue
                        condition = parts[0].strip()
                        strain_level = _finite_float(parts[1].strip())
                        if condition not in CONDITION_TO_INDEX or strain_level is None:
                            continue
                        time_label = str(column_headers.get(start_col, "")).lower()
                        stress_label = str(column_headers.get(start_col + 1, "")).lower()
                        if "time" in time_label and "stress" in stress_label:
                            data_by_group[start_col] = (str(group), condition, float(strain_level), [], [])
                elif row_number >= 3:
                    for start_col, (_group, _condition, _strain, times, stresses) in data_by_group.items():
                        t_val = _finite_float(row_values.get(start_col))
                        s_val = _finite_float(row_values.get(start_col + 1))
                        if t_val is not None and s_val is not None:
                            times.append(t_val)
                            stresses.append(s_val)
                elem.clear()
    return _curves_from_sheet4_groups(workbook_path, data_by_group)


def extract_sheet4_curves(workbook_path: Path) -> List[RelaxationCurve]:
    workbook_path = _resolve_workbook_path(workbook_path)
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")
    try:
        import openpyxl
    except Exception:
        return _extract_sheet4_curves_with_stdlib(workbook_path)
    wb = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True)
    if "Sheet4" not in wb.sheetnames:
        raise ValueError("Expected Sheet4 with single-step stress relaxation curves.")
    ws = wb["Sheet4"]
    header_rows = list(ws.iter_rows(min_row=1, max_row=2, values_only=True))
    if len(header_rows) != 2:
        raise ValueError("Sheet4 must contain two header rows.")
    group_headers = list(header_rows[0])
    column_headers = list(header_rows[1])
    data_by_group: Dict[int, Tuple[str, str, float, List[float], List[float]]] = {}
    for start_col in range(0, len(group_headers), 3):
        group = group_headers[start_col]
        if not group:
            continue
        parts = str(group).split("-Strain")
        if len(parts) != 2:
            continue
        condition = parts[0].strip()
        strain_level = _finite_float(parts[1].strip())
        if condition not in CONDITION_TO_INDEX or strain_level is None:
            continue
        time_label = str(column_headers[start_col] or "").lower()
        stress_label = str(column_headers[start_col + 1] or "").lower()
        if "time" not in time_label or "stress" not in stress_label:
            continue
        data_by_group[start_col] = (str(group), condition, float(strain_level), [], [])
    for row in ws.iter_rows(min_row=3, values_only=True):
        for start_col, (_group, _condition, _strain, times, stresses) in data_by_group.items():
            if start_col + 1 >= len(row):
                continue
            t_val = _finite_float(row[start_col])
            s_val = _finite_float(row[start_col + 1])
            if t_val is not None and s_val is not None:
                times.append(t_val)
                stresses.append(s_val)
    return _curves_from_sheet4_groups(workbook_path, data_by_group)


def validate_curve(curve: RelaxationCurve) -> None:
    if curve.time_s.ndim != 1 or curve.stress_mpa.ndim != 1:
        raise ValueError(f"{curve.curve_id}: time and stress must be one-dimensional.")
    if curve.time_s.size != curve.stress_mpa.size or curve.time_s.size < 5:
        raise ValueError(f"{curve.curve_id}: invalid curve length.")
    if not np.all(np.isfinite(curve.time_s)) or not np.all(np.isfinite(curve.stress_mpa)):
        raise ValueError(f"{curve.curve_id}: non-finite values found.")
    if np.any(np.diff(curve.time_s) <= 0.0):
        raise ValueError(f"{curve.curve_id}: time must be strictly increasing.")
    if curve.time_s[0] != 0.0:
        raise ValueError(f"{curve.curve_id}: time must be shifted to start at zero.")
    if curve.observed_drop <= 0.0:
        raise ValueError(f"{curve.curve_id}: stress drop must be positive.")


def select_fit_points(curve: RelaxationCurve, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    if curve.time_s.size <= max_points:
        return curve.time_s, curve.stress_mpa
    idx = np.unique(np.linspace(0, curve.time_s.size - 1, max_points).round().astype(int))
    return curve.time_s[idx], curve.stress_mpa[idx]


def raw_to_parameters(raw: torch.Tensor, specs: Sequence[ParameterSpec]) -> Dict[str, torch.Tensor]:
    params: Dict[str, torch.Tensor] = {}
    for idx, spec in enumerate(specs):
        unit = torch.sigmoid(raw[idx])
        if spec.log_scale:
            lo = math.log(spec.lower)
            hi = math.log(spec.upper)
            params[spec.name] = torch.exp(torch.as_tensor(lo, dtype=raw.dtype, device=raw.device) + unit * (hi - lo))
        else:
            params[spec.name] = torch.as_tensor(spec.lower, dtype=raw.dtype, device=raw.device) + unit * (
                spec.upper - spec.lower
            )
    return params


def parameters_to_raw(values: Dict[str, float], specs: Sequence[ParameterSpec]) -> torch.Tensor:
    raw_values: List[float] = []
    for spec in specs:
        value = float(values.get(spec.name, spec.default))
        if spec.log_scale:
            lo = math.log(spec.lower)
            hi = math.log(spec.upper)
            unit = (math.log(max(min(value, spec.upper), spec.lower)) - lo) / max(hi - lo, 1.0e-12)
        else:
            unit = (max(min(value, spec.upper), spec.lower) - spec.lower) / max(spec.upper - spec.lower, 1.0e-12)
        unit = min(max(unit, 1.0e-6), 1.0 - 1.0e-6)
        raw_values.append(math.log(unit / (1.0 - unit)))
    return torch.tensor(raw_values, dtype=torch.float64)


def _safe_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(torch.clamp(x, min=-1.0 + 1.0e-12))


def evaluate_model_torch(
    model_key: str,
    t_s: torch.Tensor,
    params: Dict[str, torch.Tensor],
    sigma0_mpa: torch.Tensor | float,
    stress_scale_mpa: torch.Tensor | float,
) -> torch.Tensor:
    sigma0 = torch.as_tensor(sigma0_mpa, dtype=t_s.dtype, device=t_s.device)
    scale = torch.as_tensor(stress_scale_mpa, dtype=t_s.dtype, device=t_s.device).clamp_min(1.0e-9)
    t = torch.clamp(t_s, min=0.0)
    if model_key == "paper_model_1":
        drop = params["drop_factor"] * scale
        mobile_drop = drop * (1.0 - torch.pow(1.0 + params["gamma"] * t, -params["n"]))
        internal_recovery = params["h_factor"] * scale * (1.0 - torch.exp(-t / params["tau_i"].clamp_min(1.0e-12)))
        return sigma0 - mobile_drop + internal_recovery
    if model_key == "paper_model_2":
        drop = params["drop_factor"] * scale
        z = 1.0 + params["gamma"] * torch.log1p(t / params["a"].clamp_min(1.0e-12))
        return sigma0 - drop * (1.0 - torch.pow(z.clamp_min(1.0e-12), -params["n"]))
    if model_key == "paper_model_3":
        drop = params["drop_factor"] * scale
        z = torch.pow((t + params["a"]) / params["a"].clamp_min(1.0e-12), -params["n"])
        return sigma0 - drop * (1.0 - z)
    if model_key == "paper_model_4":
        alpha = params["alpha_factor"] * scale
        return sigma0 - alpha * _safe_log1p(params["beta"] * t)
    if model_key == "paper_model_5":
        alpha = params["alpha_factor"] * scale
        arg = params["beta"] * torch.exp(torch.clamp(params["kappa"] * t, -50.0, 50.0)) * t
        return sigma0 - alpha * _safe_log1p(arg)
    if model_key == "paper_model_6":
        alpha = params["alpha_factor"] * scale
        a = params["a"].clamp_min(1.0e-12)
        lam = params["lam"]
        base = torch.pow((t + a) / a, 1.0 - lam) - 1.0
        return sigma0 - alpha * _safe_log1p(params["beta"] * base)
    raise KeyError(model_key)


def evaluate_model_numpy(
    model_key: str,
    t_s: np.ndarray,
    params: Dict[str, float],
    sigma0_mpa: float,
    stress_scale_mpa: float,
) -> np.ndarray:
    t = torch.tensor(t_s, dtype=torch.float64)
    torch_params = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        out = evaluate_model_torch(model_key, t, torch_params, sigma0_mpa, stress_scale_mpa)
    return out.cpu().numpy()


def model_derivative_torch(
    model_key: str,
    t_s: torch.Tensor,
    param_vec: torch.Tensor,
    sigma0_mpa: torch.Tensor,
    stress_scale_mpa: torch.Tensor,
) -> torch.Tensor:
    # Vectorized by model group in the caller.  Here model_key is uniform.
    params = {name: param_vec[:, PARAMETER_INDEX[name]] for name in SIX_MODELS[model_key].parameter_specs_by_name}
    sigma = evaluate_model_torch(model_key, t_s, params, sigma0_mpa, stress_scale_mpa)
    return torch.autograd.grad(sigma.sum(), t_s, create_graph=True, retain_graph=True)[0]


def _model_derivative_numpy(model_key: str, t_s: np.ndarray, params: Dict[str, float], sigma0: float, scale: float) -> np.ndarray:
    t = torch.tensor(t_s, dtype=torch.float64, requires_grad=True)
    torch_params = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in params.items()}
    sigma = evaluate_model_torch(model_key, t, torch_params, sigma0, scale)
    grad = torch.autograd.grad(sigma.sum(), t)[0]
    return grad.detach().cpu().numpy()


# Add a fast lookup that cannot be stored on the frozen dataclass at definition time.
for _model in SIX_MODELS.values():
    object.__setattr__(_model, "parameter_specs_by_name", tuple(spec.name for spec in _model.parameter_specs))


def expanded_parameters(model_key: str, params: Dict[str, float], scale: float) -> Dict[str, float]:
    values = dict(params)
    if "alpha_factor" in values:
        values["alpha_mpa"] = values["alpha_factor"] * scale
    if "drop_factor" in values:
        values["asymptotic_drop_mpa"] = values["drop_factor"] * scale
    return values


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    residual = y_pred - y_true
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    max_abs = float(np.max(np.abs(residual)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(residual ** 2)) / denom if denom > 0.0 else float("nan")
    return rmse, r2, max_abs


def _information_criteria(residual: np.ndarray, parameter_count: int) -> Dict[str, float]:
    n = int(residual.size)
    k = int(max(parameter_count, 1))
    if n <= 0:
        return {"rss": float("nan"), "aic": float("nan"), "aicc": float("nan"), "bic": float("nan")}
    rss = float(np.sum(np.asarray(residual, dtype=np.float64) ** 2))
    sigma2 = max(rss / max(n, 1), np.finfo(float).tiny)
    aic = float(n * math.log(sigma2) + 2.0 * k)
    if n > k + 1:
        aicc = float(aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0))
    else:
        aicc = float("inf")
    bic = float(n * math.log(sigma2) + k * math.log(max(n, 1)))
    return {"rss": rss, "aic": aic, "aicc": aicc, "bic": bic}


def _lag1_autocorrelation(residual: np.ndarray) -> float:
    values = np.asarray(residual, dtype=np.float64)
    if values.size < 3:
        return float("nan")
    left = values[:-1] - float(np.mean(values[:-1]))
    right = values[1:] - float(np.mean(values[1:]))
    denom = float(np.sqrt(np.sum(left ** 2) * np.sum(right ** 2)))
    return float(np.sum(left * right) / denom) if denom > 0.0 else float("nan")


def _durbin_watson(residual: np.ndarray) -> float:
    values = np.asarray(residual, dtype=np.float64)
    rss = float(np.sum(values ** 2))
    if values.size < 2 or rss <= 0.0:
        return float("nan")
    return float(np.sum(np.diff(values) ** 2) / rss)


def _runs_test_z(residual: np.ndarray) -> float:
    values = np.asarray(residual, dtype=np.float64)
    signs = values[np.abs(values) > 1.0e-12] > 0.0
    n = int(signs.size)
    if n < 3:
        return float("nan")
    n_pos = int(np.sum(signs))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("inf")
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    expected = 1.0 + (2.0 * n_pos * n_neg) / n
    variance = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / (n ** 2 * (n - 1.0))
    return float((runs - expected) / math.sqrt(max(variance, np.finfo(float).tiny)))


def _parameter_bound_flags(model_key: str, params: Dict[str, float], tolerance: float = 0.02) -> Tuple[List[str], float]:
    flags: List[str] = []
    closest = 1.0
    for spec in SIX_MODELS[model_key].parameter_specs:
        value = float(params.get(spec.name, spec.default))
        if spec.log_scale:
            lo = math.log(spec.lower)
            hi = math.log(spec.upper)
            unit = (math.log(max(min(value, spec.upper), spec.lower)) - lo) / max(hi - lo, 1.0e-12)
        else:
            unit = (max(min(value, spec.upper), spec.lower) - spec.lower) / max(spec.upper - spec.lower, 1.0e-12)
        unit = min(max(unit, 0.0), 1.0)
        closest = min(closest, unit, 1.0 - unit)
        if unit <= tolerance:
            flags.append(f"{spec.name} near lower bound")
        elif 1.0 - unit <= tolerance:
            flags.append(f"{spec.name} near upper bound")
    return flags, float(closest)


def _long_time_rate_slope_abs(time_s: np.ndarray, prediction_mpa: np.ndarray) -> float:
    t = np.asarray(time_s, dtype=np.float64)
    y = np.asarray(prediction_mpa, dtype=np.float64)
    if t.size < 8:
        return float("nan")
    rate = -np.gradient(y, t)
    mask = (
        np.isfinite(t)
        & np.isfinite(rate)
        & (t > max(float(np.quantile(t, 0.50)), 1.0e-12))
        & (rate > 1.0e-12)
    )
    if int(np.sum(mask)) < 4:
        return float("nan")
    try:
        slope = float(np.polyfit(np.log(t[mask]), np.log(rate[mask]), 1)[0])
    except Exception:
        return float("nan")
    return abs(slope)


def fit_diagnostics(
    curve: RelaxationCurve,
    model_key: str,
    params: Dict[str, float],
    prediction_mpa: np.ndarray,
    residual_mpa: np.ndarray,
) -> Dict[str, Any]:
    model = SIX_MODELS[model_key]
    parameter_count = len(model.parameter_specs)
    info = _information_criteria(residual_mpa, parameter_count)
    bound_flags, bound_distance = _parameter_bound_flags(model_key, params)
    slope_abs = _long_time_rate_slope_abs(curve.time_s, prediction_mpa)
    derivative = np.gradient(np.asarray(prediction_mpa, dtype=np.float64), np.asarray(curve.time_s, dtype=np.float64))
    warnings: List[str] = []
    notes: List[str] = []
    if bound_flags:
        warnings.append("parameter bound pressure: " + "; ".join(bound_flags))
    if model.family == "power_law" and math.isfinite(slope_abs) and slope_abs < 1.0:
        warnings.append(
            f"power-law long-time |d ln(rate)/d ln(t)|={slope_abs:.4g} < 1; report as a known validity caveat"
        )
    lag1 = _lag1_autocorrelation(residual_mpa)
    runs_z = _runs_test_z(residual_mpa)
    if math.isfinite(lag1) and abs(lag1) > 0.95:
        notes.append(f"strong residual serial correlation: lag1={lag1:.4g}")
    if math.isfinite(runs_z) and abs(runs_z) > 4.0:
        notes.append(f"non-random residual signs: runs z={runs_z:.4g}")
    if np.any(derivative > MONOTONE_TOL_MPA):
        warnings.append("positive stress derivative detected within fitted interval")
    return {
        "n_points": int(curve.time_s.size),
        "parameter_count": parameter_count,
        "rss": info["rss"],
        "aic": info["aic"],
        "aicc": info["aicc"],
        "bic": info["bic"],
        "residual_mean_mpa": float(np.mean(residual_mpa)),
        "residual_std_mpa": float(np.std(residual_mpa, ddof=1)) if residual_mpa.size > 1 else float("nan"),
        "residual_lag1": lag1,
        "durbin_watson": _durbin_watson(residual_mpa),
        "runs_z": runs_z,
        "long_time_rate_slope_abs": slope_abs,
        "min_derivative_mpa_per_s": float(np.min(derivative)),
        "max_derivative_mpa_per_s": float(np.max(derivative)),
        "nearest_parameter_bound_fraction": bound_distance,
        "parameter_bound_flags": bound_flags,
        "publication_warnings": warnings,
        "diagnostic_notes": notes,
    }


def is_monotone_decreasing(values: np.ndarray, tol: float = MONOTONE_TOL_MPA) -> bool:
    return bool(np.all(np.diff(values) <= tol))


def model5_reversal_reason(curve: RelaxationCurve, params: Dict[str, float]) -> str:
    kappa = float(params.get("kappa", 0.0))
    if kappa < 0.0:
        turning = -1.0 / kappa
        if turning <= curve.duration * 1.05:
            return f"Model 5 stress reversal risk: kappa={kappa:.4g}, turning time {-1.0 / kappa:.3g}s."
    return ""


def fit_curve_model(curve: RelaxationCurve, model_key: str, config: PipelineConfig) -> FitResult:
    validate_curve(curve)
    model = SIX_MODELS[model_key]
    t_fit, s_fit = select_fit_points(curve, max(32, config.max_fit_points))
    device = resolve_device(config.device)
    t_t = torch.tensor(t_fit, dtype=torch.float64, device=device)
    s_t = torch.tensor(s_fit, dtype=torch.float64, device=device)
    scale = curve.observed_drop
    sigma0 = curve.sigma0
    stable_curve_seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(curve.curve_id))
    rng = np.random.default_rng(config.seed + model.number * 1009 + stable_curve_seed)
    best_loss = float("inf")
    best_params: Dict[str, float] = {}
    starts = max(1, config.fit_starts)
    for start_idx in range(starts):
        defaults = {spec.name: spec.default for spec in model.parameter_specs}
        raw = parameters_to_raw(defaults, model.parameter_specs)
        if start_idx:
            raw = raw + torch.tensor(rng.normal(0.0, 1.35, size=raw.numel()), dtype=torch.float64)
        raw = raw.to(device).requires_grad_(True)
        optim = Adam([raw], lr=0.035)
        for _ in range(max(0, config.fit_adam_steps)):
            optim.zero_grad(set_to_none=True)
            params_t = raw_to_parameters(raw, model.parameter_specs)
            pred = evaluate_model_torch(model_key, t_t, params_t, sigma0, scale)
            loss = torch.mean(((pred - s_t) / scale) ** 2)
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([raw], max_norm=10.0)
            optim.step()
        if config.fit_lbfgs_iter > 0:
            lbfgs = LBFGS([raw], max_iter=config.fit_lbfgs_iter, line_search_fn="strong_wolfe")

            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                params_t = raw_to_parameters(raw, model.parameter_specs)
                pred = evaluate_model_torch(model_key, t_t, params_t, sigma0, scale)
                loss_val = torch.mean(((pred - s_t) / scale) ** 2)
                if torch.isfinite(loss_val):
                    loss_val.backward()
                return loss_val

            try:
                lbfgs.step(closure)
            except RuntimeError:
                pass
        with torch.no_grad():
            params_t = raw_to_parameters(raw, model.parameter_specs)
            pred = evaluate_model_torch(model_key, t_t, params_t, sigma0, scale)
            loss_value = float(torch.mean(((pred - s_t) / scale) ** 2).detach().cpu())
            if math.isfinite(loss_value) and loss_value < best_loss:
                best_loss = loss_value
                best_params = {name: float(value.detach().cpu()) for name, value in params_t.items()}
    if not best_params:
        zeros = np.full_like(curve.stress_mpa, np.nan)
        return FitResult(curve.curve_id, model_key, False, False, False, "optimization failed", {}, {}, float("inf"), float("nan"), float("inf"), scale, zeros, zeros)
    prediction = evaluate_model_numpy(model_key, curve.time_s, best_params, sigma0, scale)
    residual = prediction - curve.stress_mpa
    rmse, r2, max_abs = metrics(curve.stress_mpa, prediction)
    diagnostics = fit_diagnostics(curve, model_key, best_params, prediction, residual)
    gate_rmse = max(0.25, 0.02 * scale)
    admissible = is_monotone_decreasing(prediction)
    reason_parts: List[str] = []
    if not admissible:
        reason_parts.append("non-monotone stress prediction")
    if model_key == "paper_model_5":
        reversal = model5_reversal_reason(curve, best_params)
        if reversal:
            reason_parts.append(reversal)
            admissible = False
    gate_passed = bool(math.isfinite(r2) and r2 >= MODEL_TO_DATA_R2_GATE and rmse <= gate_rmse)
    if not gate_passed:
        reason_parts.append(f"model-data gate failed: R2={r2:.6f}, RMSE={rmse:.4g} MPa, threshold={gate_rmse:.4g} MPa")
    accepted = admissible and gate_passed
    if accepted:
        reason = "accepted"
    else:
        reason = "; ".join(reason_parts) if reason_parts else "rejected"
    return FitResult(
        curve_id=curve.curve_id,
        model_key=model_key,
        accepted=accepted,
        admissible=admissible,
        gate_passed=gate_passed,
        reason=reason,
        params=best_params,
        expanded_params=expanded_parameters(model_key, best_params, scale),
        rmse_mpa=rmse,
        r2=r2,
        max_abs_mpa=max_abs,
        stress_drop_mpa=scale,
        prediction_mpa=prediction,
        residual_mpa=residual,
        diagnostics=diagnostics,
    )


class UniversalHybridPINN(nn.Module):
    """Universal conditional PINN that learns only a hard-IC residual correction."""

    def __init__(self, param_count: int, hidden: int = 96, layers: int = 3):
        super().__init__()
        self.model_embedding = nn.Embedding(len(MODEL_KEYS), 5)
        self.condition_embedding = nn.Embedding(len(CONDITION_TO_INDEX), 3)
        in_dim = 2 + param_count + 2 + 5 + 3
        blocks: List[nn.Module] = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        blocks.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*blocks)
        final = self.net[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def correction(
        self,
        t_norm: torch.Tensor,
        model_idx: torch.Tensor,
        condition_idx: torch.Tensor,
        strain_level: torch.Tensor,
        param_features: torch.Tensor,
        sigma0_norm: torch.Tensor,
        scale_norm: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            [
                t_norm.unsqueeze(1),
                strain_level.unsqueeze(1),
                param_features,
                sigma0_norm.unsqueeze(1),
                scale_norm.unsqueeze(1),
                self.model_embedding(model_idx),
                self.condition_embedding(condition_idx),
            ],
            dim=1,
        )
        return t_norm * self.net(features).squeeze(1)


def params_to_feature_vector(model_key: str, params: Dict[str, float]) -> np.ndarray:
    vec = np.zeros(len(PARAMETER_NAMES), dtype=np.float64)
    specs = {spec.name: spec for spec in SIX_MODELS[model_key].parameter_specs}
    for name, spec in specs.items():
        value = float(params.get(name, spec.default))
        if spec.log_scale:
            lo = math.log(spec.lower)
            hi = math.log(spec.upper)
            val = (math.log(max(min(value, spec.upper), spec.lower)) - lo) / max(hi - lo, 1.0e-12)
        else:
            val = (max(min(value, spec.upper), spec.lower) - spec.lower) / max(spec.upper - spec.lower, 1.0e-12)
        vec[PARAMETER_INDEX[name]] = 2.0 * val - 1.0
    return vec


def _batch_analytic(
    t_s: torch.Tensor,
    model_idx: torch.Tensor,
    param_values: torch.Tensor,
    sigma0: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    out = torch.zeros_like(t_s)
    for key, idx in MODEL_INDEX.items():
        mask = model_idx == idx
        if not torch.any(mask):
            continue
        specs = SIX_MODELS[key].parameter_specs
        params = {spec.name: param_values[mask, PARAMETER_INDEX[spec.name]] for spec in specs}
        out[mask] = evaluate_model_torch(key, t_s[mask], params, sigma0[mask], scale[mask])
    return out


def _batch_analytic_derivative(
    t_s: torch.Tensor,
    model_idx: torch.Tensor,
    param_values: torch.Tensor,
    sigma0: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    sigma = _batch_analytic(t_s, model_idx, param_values, sigma0, scale)
    return torch.autograd.grad(sigma.sum(), t_s, create_graph=True, retain_graph=True)[0]


def build_training_arrays(
    curves_by_id: Dict[str, RelaxationCurve],
    fit_results: Sequence[FitResult],
    points_per_fit: int,
) -> Dict[str, np.ndarray]:
    rows: Dict[str, List[Any]] = {
        "t_s": [],
        "t_norm": [],
        "sigma_data": [],
        "sigma_fit": [],
        "sigma0": [],
        "scale": [],
        "model_idx": [],
        "condition_idx": [],
        "strain": [],
        "param_features": [],
        "param_values": [],
        "curve_id": [],
        "model_key": [],
    }
    valid = [
        res
        for res in fit_results
        if res.accepted and res.admissible and np.all(np.isfinite(res.prediction_mpa))
    ]
    for res in valid:
        curve = curves_by_id[res.curve_id]
        n = min(points_per_fit, curve.time_s.size)
        idx = np.unique(np.linspace(0, curve.time_s.size - 1, n).round().astype(int))
        features = params_to_feature_vector(res.model_key, res.params)
        values = np.zeros(len(PARAMETER_NAMES), dtype=np.float64)
        for name, value in res.params.items():
            values[PARAMETER_INDEX[name]] = value
        fit_pred = evaluate_model_numpy(res.model_key, curve.time_s[idx], res.params, curve.sigma0, curve.observed_drop)
        for j, source_idx in enumerate(idx):
            rows["t_s"].append(float(curve.time_s[source_idx]))
            rows["t_norm"].append(float(curve.time_s[source_idx] / max(curve.duration, 1.0e-12)))
            rows["sigma_data"].append(float(curve.stress_mpa[source_idx]))
            rows["sigma_fit"].append(float(fit_pred[j]))
            rows["sigma0"].append(curve.sigma0)
            rows["scale"].append(curve.observed_drop)
            rows["model_idx"].append(MODEL_INDEX[res.model_key])
            rows["condition_idx"].append(CONDITION_TO_INDEX[curve.condition])
            rows["strain"].append(curve.strain_level)
            rows["param_features"].append(features)
            rows["param_values"].append(values)
            rows["curve_id"].append(res.curve_id)
            rows["model_key"].append(res.model_key)
    arrays: Dict[str, np.ndarray] = {}
    for key, values in rows.items():
        if key in {"curve_id", "model_key"}:
            arrays[key] = np.asarray(values, dtype=object)
        elif key in {"param_features", "param_values"}:
            arrays[key] = np.vstack(values).astype(np.float64) if values else np.zeros((0, len(PARAMETER_NAMES)))
        else:
            arrays[key] = np.asarray(values)
    return arrays


def train_universal_pinn(
    curves_by_id: Dict[str, RelaxationCurve],
    fit_results: Sequence[FitResult],
    config: PipelineConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[UniversalHybridPINN, List[Dict[str, Any]]]:
    arrays = build_training_arrays(curves_by_id, fit_results, config.pinn_points_per_fit)
    if arrays["t_s"].size == 0:
        raise RuntimeError("No fitted curves available for PINN training.")
    device = resolve_device(config.device)
    model = UniversalHybridPINN(len(PARAMETER_NAMES)).to(device=device, dtype=torch.float64)
    t_s_np = arrays["t_s"].astype(np.float64)
    duration = np.array([curves_by_id[cid].duration for cid in arrays["curve_id"]], dtype=np.float64)
    t_norm_np = arrays["t_norm"].astype(np.float64)
    sigma_data_np = arrays["sigma_data"].astype(np.float64)
    sigma_fit_np = arrays["sigma_fit"].astype(np.float64)
    sigma0_np = arrays["sigma0"].astype(np.float64)
    scale_np = arrays["scale"].astype(np.float64)
    scale_ref = max(float(np.median(scale_np)), 1.0e-6)
    sigma_ref = max(float(np.median(np.abs(sigma0_np))), 1.0e-6)
    tensors = {
        "t_s": torch.tensor(t_s_np, dtype=torch.float64, device=device),
        "t_norm": torch.tensor(t_norm_np, dtype=torch.float64, device=device),
        "duration": torch.tensor(duration, dtype=torch.float64, device=device),
        "sigma_data": torch.tensor(sigma_data_np, dtype=torch.float64, device=device),
        "sigma_fit": torch.tensor(sigma_fit_np, dtype=torch.float64, device=device),
        "sigma0": torch.tensor(sigma0_np, dtype=torch.float64, device=device),
        "scale": torch.tensor(scale_np, dtype=torch.float64, device=device),
        "model_idx": torch.tensor(arrays["model_idx"].astype(np.int64), dtype=torch.long, device=device),
        "condition_idx": torch.tensor(arrays["condition_idx"].astype(np.int64), dtype=torch.long, device=device),
        "strain": torch.tensor(arrays["strain"].astype(np.float64), dtype=torch.float64, device=device),
        "param_features": torch.tensor(arrays["param_features"], dtype=torch.float64, device=device),
        "param_values": torch.tensor(arrays["param_values"], dtype=torch.float64, device=device),
    }
    sigma0_norm = tensors["sigma0"] / sigma_ref
    scale_norm = tensors["scale"] / scale_ref
    object.__setattr__(model, "sigma_ref", sigma_ref)
    object.__setattr__(model, "scale_ref", scale_ref)

    def loss_components() -> Dict[str, torch.Tensor]:
        t_s = tensors["t_s"].detach().clone().requires_grad_(True)
        t_norm = (t_s / tensors["duration"].clamp_min(1.0e-12)).clamp(0.0, 1.0)
        analytic = _batch_analytic(t_s, tensors["model_idx"], tensors["param_values"], tensors["sigma0"], tensors["scale"])
        corr = model.correction(
            t_norm,
            tensors["model_idx"],
            tensors["condition_idx"],
            tensors["strain"],
            tensors["param_features"],
            sigma0_norm,
            scale_norm,
        )
        pred = analytic + tensors["scale"] * corr
        dpred = torch.autograd.grad(pred.sum(), t_s, create_graph=True)[0]
        danalytic = torch.autograd.grad(analytic.sum(), t_s, create_graph=True, retain_graph=True)[0]
        data_loss = torch.mean(((pred - tensors["sigma_data"]) / tensors["scale"].clamp_min(1.0e-9)) ** 2)
        fit_loss = torch.mean(((pred - tensors["sigma_fit"]) / tensors["scale"].clamp_min(1.0e-9)) ** 2)
        physics_loss = torch.mean((((dpred - danalytic) * tensors["duration"]) / tensors["scale"].clamp_min(1.0e-9)) ** 2)
        corr_loss = torch.mean(corr ** 2)
        total_loss = 0.20 * data_loss + 1.0 * fit_loss + 6.0 * physics_loss + 0.05 * corr_loss
        return {
            "total_loss": total_loss,
            "data_loss": data_loss,
            "fit_loss": fit_loss,
            "physics_loss": physics_loss,
            "correction_loss": corr_loss,
        }

    def history_row(step: int, phase: str, values: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        row: Dict[str, Any] = {"step": step, "phase": phase}
        for key, value in values.items():
            row[key] = float(value.detach().cpu())
        return row

    history: List[Dict[str, Any]] = []
    optim = Adam(model.parameters(), lr=2.0e-3, weight_decay=1.0e-7)
    for step in range(max(0, config.pinn_adam_steps)):
        optim.zero_grad(set_to_none=True)
        components = loss_components()
        loss = components["total_loss"]
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optim.step()
        value = float(loss.detach().cpu())
        history.append(history_row(step + 1, "adam", components))
        if progress and (step == 0 or (step + 1) % max(1, config.pinn_adam_steps // 10) == 0):
            progress(
                f"PINN Adam {step + 1}/{config.pinn_adam_steps}: "
                f"loss={value:.3e}, physics={float(components['physics_loss'].detach().cpu()):.3e}"
            )
    if config.pinn_lbfgs_iter > 0:
        lbfgs = LBFGS(model.parameters(), max_iter=config.pinn_lbfgs_iter, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss_val = loss_components()["total_loss"]
            if torch.isfinite(loss_val):
                loss_val.backward()
            return loss_val

        try:
            lbfgs.step(closure)
            final_components = loss_components()
            final = float(final_components["total_loss"].detach().cpu())
            history.append(history_row(len(history) + 1, "lbfgs", final_components))
            if progress:
                progress(
                    f"PINN L-BFGS complete: loss={final:.3e}, "
                    f"physics={float(final_components['physics_loss'].detach().cpu()):.3e}"
                )
        except RuntimeError as exc:
            if progress:
                progress(f"PINN L-BFGS skipped after optimizer warning: {exc}")
    if config.pinn_residual_finetune_steps > 0:
        best_components = loss_components()
        best_score = float(best_components["physics_loss"].detach().cpu())
        best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        fine_optim = Adam(model.parameters(), lr=1.0e-4, weight_decay=1.0e-8)
        for step in range(config.pinn_residual_finetune_steps):
            fine_optim.zero_grad(set_to_none=True)
            components = loss_components()
            residual_loss = components["physics_loss"] + 0.25 * components["fit_loss"] + 0.02 * components["correction_loss"]
            if not torch.isfinite(residual_loss):
                break
            residual_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            fine_optim.step()
            current = loss_components()
            score = float(current["physics_loss"].detach().cpu())
            if score < best_score:
                best_score = score
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            if step == config.pinn_residual_finetune_steps - 1 or step % max(1, config.pinn_residual_finetune_steps // 5) == 0:
                history.append(history_row(len(history) + 1, "residual_finetune", current))
                if progress:
                    progress(
                        f"PINN residual fine-tune {step + 1}/{config.pinn_residual_finetune_steps}: "
                        f"physics={float(current['physics_loss'].detach().cpu()):.3e}, "
                        f"loss={float(current['total_loss'].detach().cpu()):.3e}"
                    )
        model.load_state_dict(best_state)
        final_components = loss_components()
        history.append(history_row(len(history) + 1, "residual_finetune_best", final_components))
        if progress:
            progress(
                f"PINN residual fine-tune best restored: "
                f"physics={float(final_components['physics_loss'].detach().cpu()):.3e}, "
                f"loss={float(final_components['total_loss'].detach().cpu()):.3e}"
            )
    return model, history


def evaluate_pinn_metrics(
    model: UniversalHybridPINN,
    curves_by_id: Dict[str, RelaxationCurve],
    fit_results: Sequence[FitResult],
    device: torch.device,
) -> List[PinnedPredictionMetrics]:
    model.eval()
    metrics_out: List[PinnedPredictionMetrics] = []
    with torch.enable_grad():
        for res in fit_results:
            if not res.accepted:
                metrics_out.append(
                    PinnedPredictionMetrics(
                        curve_id=res.curve_id,
                        model_key=res.model_key,
                        evaluated=False,
                        accepted=False,
                        fit_accepted=False,
                        joint_accepted=False,
                        rmse_to_model_mpa=float("nan"),
                        max_abs_to_model_mpa=float("nan"),
                        residual_rms_norm=float("nan"),
                        reason="skipped: analytical model fit rejected",
                        fit_reason=res.reason,
                    )
                )
                continue
            if not res.params or not np.all(np.isfinite(res.prediction_mpa)):
                metrics_out.append(
                    PinnedPredictionMetrics(
                        curve_id=res.curve_id,
                        model_key=res.model_key,
                        evaluated=False,
                        accepted=False,
                        fit_accepted=res.accepted,
                        joint_accepted=False,
                        rmse_to_model_mpa=float("inf"),
                        max_abs_to_model_mpa=float("inf"),
                        residual_rms_norm=float("inf"),
                        reason="no valid fitted model",
                        fit_reason=res.reason,
                    )
                )
                continue
            curve = curves_by_id[res.curve_id]
            t_s = torch.tensor(curve.time_s, dtype=torch.float64, device=device, requires_grad=True)
            duration = max(curve.duration, 1.0e-12)
            t_norm = (t_s / duration).clamp(0.0, 1.0)
            param_features = torch.tensor(params_to_feature_vector(res.model_key, res.params), dtype=torch.float64, device=device).repeat(t_s.numel(), 1)
            param_values_np = np.zeros(len(PARAMETER_NAMES), dtype=np.float64)
            for name, value in res.params.items():
                param_values_np[PARAMETER_INDEX[name]] = value
            param_values = torch.tensor(param_values_np, dtype=torch.float64, device=device).repeat(t_s.numel(), 1)
            model_idx = torch.full((t_s.numel(),), MODEL_INDEX[res.model_key], dtype=torch.long, device=device)
            condition_idx = torch.full((t_s.numel(),), CONDITION_TO_INDEX[curve.condition], dtype=torch.long, device=device)
            strain = torch.full((t_s.numel(),), curve.strain_level, dtype=torch.float64, device=device)
            sigma0 = torch.full((t_s.numel(),), curve.sigma0, dtype=torch.float64, device=device)
            scale = torch.full((t_s.numel(),), curve.observed_drop, dtype=torch.float64, device=device)
            sigma_ref = float(getattr(model, "sigma_ref", max(curve.sigma0, 1e-9)))
            scale_ref = float(getattr(model, "scale_ref", max(curve.observed_drop, 1e-9)))
            analytic = _batch_analytic(t_s, model_idx, param_values, sigma0, scale)
            correction = model.correction(t_norm, model_idx, condition_idx, strain, param_features, sigma0 / max(sigma_ref, 1e-9), scale / max(scale_ref, 1e-9))
            pred = analytic + scale * correction
            dpred = torch.autograd.grad(pred.sum(), t_s, create_graph=False, retain_graph=True)[0]
            danalytic = torch.autograd.grad(analytic.sum(), t_s, create_graph=False, retain_graph=True)[0]
            pred_np = pred.detach().cpu().numpy()
            rmse, _, max_abs = metrics(res.prediction_mpa, pred_np)
            residual_rms = float(torch.sqrt(torch.mean((((dpred - danalytic) * duration) / scale.clamp_min(1e-9)) ** 2)).detach().cpu())
            accepted = (
                rmse <= PINN_TO_MODEL_RMSE_GATE
                and max_abs <= PINN_TO_MODEL_MAX_ABS_GATE
                and residual_rms <= PINN_RESIDUAL_RMS_GATE
            )
            reason = "accepted" if accepted else (
                f"PINN gate failed: RMSE={rmse:.4g}, max={max_abs:.4g}, residual={residual_rms:.4g}"
            )
            metrics_out.append(
                PinnedPredictionMetrics(
                    curve_id=res.curve_id,
                    model_key=res.model_key,
                    evaluated=True,
                    accepted=accepted,
                    fit_accepted=res.accepted,
                    joint_accepted=bool(res.accepted and accepted),
                    rmse_to_model_mpa=rmse,
                    max_abs_to_model_mpa=max_abs,
                    residual_rms_norm=residual_rms,
                    reason=reason,
                    fit_reason=res.reason,
                )
            )
    return metrics_out


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv_dicts_core(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: "" if value is None else value for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def _read_json_core(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {} if path.suffix.lower() == ".json" else None


def _as_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "accepted"}


def _svg_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _curve_sort_key(curve_id: str) -> Tuple[int, int, str]:
    parts = curve_id.split("_", 1)
    condition = parts[0]
    strain = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 999
    return CONDITION_TO_INDEX.get(condition, 99), strain, curve_id


def _publication_svg_header(config: PublicationFigureConfig) -> Tuple[List[str], float, float]:
    width = float(config.width_mm) * 72.0 / 25.4
    height = float(config.height_mm) * 72.0 / 25.4
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{config.width_mm:.3g}mm" '
            f'height="{config.height_mm:.3g}mm" viewBox="0 0 {width:.3f} {height:.3f}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<style>text{{font-family:{_svg_escape(config.font_family)};font-size:{config.font_size_pt:.3g}pt;'
            'fill:#111111}.axis{stroke:#222;stroke-width:0.55}.grid{stroke:#d9dde2;stroke-width:0.3}'
            '.panel-title{font-weight:bold}.caption{fill:#555555}</style>'
        ),
    ]
    return lines, width, height


def _publication_path(xs: np.ndarray, ys: np.ndarray, px: Callable[[float], float], py: Callable[[float], float], max_points: int = 650) -> str:
    if xs.size == 0:
        return ""
    step = max(1, int(math.ceil(xs.size / max(1, max_points))))
    pts = [f"{px(float(xs[i])):.3f},{py(float(ys[i])):.3f}" for i in range(0, xs.size, step)]
    return "M " + " L ".join(pts)


def load_publication_figure_data(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    curves: Dict[str, Dict[str, Any]] = {}
    for path in sorted((run_dir / "cleaned_data").glob("*.csv")):
        rows = _read_csv_dicts_core(path)
        if not rows:
            continue
        curve_id = path.stem
        curves[curve_id] = {
            "curve_id": curve_id,
            "time": np.asarray([_as_float(row.get("time_s")) for row in rows], dtype=np.float64),
            "stress": np.asarray([_as_float(row.get("stress_MPa")) for row in rows], dtype=np.float64),
            "condition": rows[0].get("condition", curve_id.split("_", 1)[0]),
            "strain_level": _as_float(rows[0].get("strain_level"), float("nan")),
        }
    predictions: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for path in sorted((run_dir / "predictions").glob("*.csv")):
        stem = path.stem
        if "_paper_model_" not in stem:
            continue
        curve_part, model_num = stem.split("_paper_model_", 1)
        model_key = "paper_model_" + model_num
        rows = _read_csv_dicts_core(path)
        if not rows:
            continue
        predictions[(curve_part, model_key)] = {
            "time": np.asarray([_as_float(row.get("time_s")) for row in rows], dtype=np.float64),
            "data": np.asarray([_as_float(row.get("stress_data_MPa")) for row in rows], dtype=np.float64),
            "model": np.asarray([_as_float(row.get("stress_model_MPa")) for row in rows], dtype=np.float64),
            "residual": np.asarray([_as_float(row.get("residual_MPa")) for row in rows], dtype=np.float64),
            "accepted": _as_bool(rows[0].get("accepted", "")),
            "reason": rows[0].get("reason", ""),
        }
    fits = {
        (row.get("curve_id", ""), row.get("model_key", "")): row
        for row in _read_csv_dicts_core(run_dir / "fit_parameters.csv")
    }
    diagnostics = {
        (row.get("curve_id", ""), row.get("model_key", "")): row
        for row in _read_csv_dicts_core(run_dir / "fit_diagnostics.csv")
    }
    success = {
        (row.get("curve_id", ""), row.get("model_key", "")): row
        for row in _read_csv_dicts_core(run_dir / "publication_success.csv")
    }
    if not success:
        for key, fit in fits.items():
            predictive = _as_bool(fit.get("accepted", ""))
            success[key] = {
                "curve_id": key[0],
                "model_key": key[1],
                "predictive_success": str(predictive),
                "rejection_success": str(not predictive),
                "success_class": "predictive_success" if predictive else "successful_rejection_finding",
            }
    loss_components = _read_csv_dicts_core(run_dir / "loss_components.csv")
    return {
        "run_dir": str(run_dir),
        "curves": curves,
        "predictions": predictions,
        "fits": fits,
        "diagnostics": diagnostics,
        "success": success,
        "loss_components": loss_components,
        "summary": _read_json_core(run_dir / "run_summary.json"),
    }


def _publication_selected_curves(data: Dict[str, Any], spec: PublicationFigureSpec, config: PublicationFigureConfig) -> List[str]:
    selected = spec.curve_ids or config.selected_curves
    curve_ids = list(selected) if selected else list(data.get("curves", {}).keys())
    return [curve for curve in sorted(curve_ids, key=_curve_sort_key) if curve in data.get("curves", {})]


def _publication_selected_models(data: Dict[str, Any], curve_id: str, spec: PublicationFigureSpec, config: PublicationFigureConfig) -> List[str]:
    selected = spec.model_keys or config.selected_models
    models = list(selected) if selected else list(MODEL_KEYS)
    available = [model for model in models if (curve_id, model) in data.get("predictions", {})]
    if config.predictive_only:
        available = [
            model for model in available
            if _as_bool(data.get("success", {}).get((curve_id, model), {}).get("predictive_success", ""))
        ]
    elif not config.include_rejections:
        available = [
            model for model in available
            if data.get("success", {}).get((curve_id, model), {}).get("success_class", "") != "successful_rejection_finding"
        ]
    if config.best_joint_only and available:
        predictive = [
            model for model in available
            if _as_bool(data.get("success", {}).get((curve_id, model), {}).get("predictive_success", ""))
        ]
        candidates = predictive or available
        available = [
            min(
                candidates,
                key=lambda model: _as_float(data.get("fits", {}).get((curve_id, model), {}).get("rmse_mpa"), float("inf")),
            )
        ]
    return available


def _draw_panel_axes(
    lines: List[str],
    rect: Tuple[float, float, float, float],
    x_values: Sequence[np.ndarray],
    y_values: Sequence[np.ndarray],
    config: PublicationFigureConfig,
    x_label: str = "",
    y_label: str = "",
) -> Tuple[Callable[[float], float], Callable[[float], float]]:
    left, top, width, height = rect
    xs = np.concatenate([np.asarray(x, dtype=np.float64) for x in x_values if np.asarray(x).size]) if x_values else np.asarray([0.0, 1.0])
    ys = np.concatenate([np.asarray(y, dtype=np.float64) for y in y_values if np.asarray(y).size]) if y_values else np.asarray([0.0, 1.0])
    xs = xs[np.isfinite(xs)]
    ys = ys[np.isfinite(ys)]
    x_min, x_max = (float(np.min(xs)), float(np.max(xs))) if xs.size else (0.0, 1.0)
    y_min, y_max = (float(np.min(ys)), float(np.max(ys))) if ys.size else (0.0, 1.0)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        pad = max(abs(y_min) * 0.05, 1.0)
        y_min -= pad
        y_max += pad
    y_pad = max((y_max - y_min) * 0.06, 1.0e-9)
    y_min -= y_pad
    y_max += y_pad

    def px(value: float) -> float:
        return left + (value - x_min) / max(x_max - x_min, 1.0e-12) * width

    def py(value: float) -> float:
        return top + height - (value - y_min) / max(y_max - y_min, 1.0e-12) * height

    if config.show_grid:
        for tick in np.linspace(x_min, x_max, 4):
            x = px(float(tick))
            lines.append(f'<line class="grid" x1="{x:.3f}" y1="{top:.3f}" x2="{x:.3f}" y2="{top+height:.3f}"/>')
        for tick in np.linspace(y_min, y_max, 4):
            y = py(float(tick))
            lines.append(f'<line class="grid" x1="{left:.3f}" y1="{y:.3f}" x2="{left+width:.3f}" y2="{y:.3f}"/>')
    lines.append(f'<rect class="axis" x="{left:.3f}" y="{top:.3f}" width="{width:.3f}" height="{height:.3f}" fill="none"/>')
    for tick in np.linspace(x_min, x_max, 4):
        x = px(float(tick))
        lines.append(f'<text x="{x:.3f}" y="{top+height+10:.3f}" text-anchor="middle">{_svg_escape(f"{tick:.3g}")}</text>')
    for tick in np.linspace(y_min, y_max, 4):
        y = py(float(tick))
        lines.append(f'<text x="{left-4:.3f}" y="{y+3:.3f}" text-anchor="end">{_svg_escape(f"{tick:.3g}")}</text>')
    if x_label:
        lines.append(f'<text x="{left+width/2:.3f}" y="{top+height+23:.3f}" text-anchor="middle">{_svg_escape(x_label)}</text>')
    if y_label:
        lines.append(
            f'<text x="{left-32:.3f}" y="{top+height/2:.3f}" text-anchor="middle" '
            f'transform="rotate(-90 {left-32:.3f} {top+height/2:.3f})">{_svg_escape(y_label)}</text>'
        )
    return px, py


def _render_stress_or_residual_svg(data: Dict[str, Any], spec: PublicationFigureSpec, config: PublicationFigureConfig, residual: bool) -> str:
    lines, width, height = _publication_svg_header(config)
    title = spec.title or config.title or ("Residuals" if residual else "Stress relaxation fits")
    lines.append(f'<text x="{width/2:.3f}" y="16" text-anchor="middle" class="panel-title" style="font-size:{config.title_size_pt:.3g}pt">{_svg_escape(title)}</text>')
    curves = _publication_selected_curves(data, spec, config)
    if not curves:
        lines.append(f'<text x="{width/2:.3f}" y="{height/2:.3f}" text-anchor="middle">No curve data available</text></svg>')
        return "\n".join(lines)
    columns = 4 if len(curves) > 4 else min(2, len(curves))
    rows = int(math.ceil(len(curves) / max(columns, 1)))
    outer_left, outer_top, outer_right, outer_bottom = 46.0, 28.0, 70.0, 28.0
    gap_x, gap_y = 24.0, 24.0
    panel_w = (width - outer_left - outer_right - gap_x * (columns - 1)) / columns
    panel_h = (height - outer_top - outer_bottom - gap_y * (rows - 1)) / max(rows, 1)
    legend_items: Dict[str, str] = {}
    for idx, curve_id in enumerate(curves):
        row = idx // columns
        col = idx % columns
        left = outer_left + col * (panel_w + gap_x)
        top = outer_top + row * (panel_h + gap_y)
        models = _publication_selected_models(data, curve_id, spec, config)
        curve = data["curves"][curve_id]
        x_arrays = [curve["time"]]
        y_arrays = [np.zeros_like(curve["time"]) if residual else curve["stress"]]
        for model_key in models:
            pred = data["predictions"].get((curve_id, model_key))
            if pred:
                x_arrays.append(pred["time"])
                y_arrays.append(pred["residual"] if residual else pred["model"])
        px, py = _draw_panel_axes(
            lines,
            (left, top + 10.0, panel_w, panel_h - 10.0),
            x_arrays,
            y_arrays,
            config,
            config.x_label if row == rows - 1 else "",
            "Residual (MPa)" if residual and col == 0 else (config.y_label if not residual and col == 0 else ""),
        )
        lines.append(f'<text x="{left:.3f}" y="{top+3:.3f}" class="panel-title">{_svg_escape(curve_id)}</text>')
        if not residual:
            data_path = _publication_path(curve["time"], curve["stress"], px, py)
            lines.append(f'<path d="{data_path}" fill="none" stroke="#000000" stroke-width="{config.line_width_pt*1.2:.3f}"/>')
            legend_items.setdefault("data", "#000000")
        else:
            zero_path = _publication_path(np.asarray([float(np.min(curve["time"])), float(np.max(curve["time"]))]), np.asarray([0.0, 0.0]), px, py)
            lines.append(f'<path d="{zero_path}" fill="none" stroke="#777777" stroke-width="0.45" stroke-dasharray="2 2"/>')
        for model_idx, model_key in enumerate(models):
            pred = data["predictions"].get((curve_id, model_key))
            if not pred:
                continue
            success = data.get("success", {}).get((curve_id, model_key), {})
            success_class = success.get("success_class", "")
            color = config.palette[MODEL_INDEX.get(model_key, model_idx) % len(config.palette)]
            dash = ""
            opacity = "1"
            if success_class == "successful_rejection_finding":
                color = "#777777"
                dash = ' stroke-dasharray="4 3"'
                opacity = "0.75"
            elif success_class == "predictive_success_with_caveats":
                dash = ' stroke-dasharray="5 2"'
            y = pred["residual"] if residual else pred["model"]
            path_data = _publication_path(pred["time"], y, px, py)
            label = f"M{SIX_MODELS.get(model_key, SIX_MODELS['paper_model_1']).number}"
            lines.append(
                f'<path d="{path_data}" fill="none" stroke="{color}" stroke-width="{config.line_width_pt:.3f}" '
                f'opacity="{opacity}"{dash}/>'
            )
            legend_items.setdefault(label, color)
    legend_x = width - 58.0
    legend_y = outer_top + 8.0
    lines.append(f'<text x="{legend_x:.3f}" y="{legend_y:.3f}" class="panel-title">{_svg_escape(config.legend_title)}</text>')
    for idx, (label, color) in enumerate(legend_items.items()):
        y = legend_y + 13.0 + idx * 10.0
        lines.append(f'<line x1="{legend_x:.3f}" y1="{y-3:.3f}" x2="{legend_x+14:.3f}" y2="{y-3:.3f}" stroke="{color}" stroke-width="{config.line_width_pt:.3f}"/>')
        lines.append(f'<text x="{legend_x+18:.3f}" y="{y:.3f}">{_svg_escape(label)}</text>')
    if config.caption_note:
        lines.append(f'<text x="8" y="{height-6:.3f}" class="caption">{_svg_escape(config.caption_note)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _render_acceptance_heatmap_svg(data: Dict[str, Any], spec: PublicationFigureSpec, config: PublicationFigureConfig) -> str:
    lines, width, height = _publication_svg_header(config)
    title = spec.title or config.title or "Publication success classification"
    curves = _publication_selected_curves(data, spec, config)
    models = list(spec.model_keys or config.selected_models or MODEL_KEYS)
    lines.append(f'<text x="{width/2:.3f}" y="16" text-anchor="middle" class="panel-title" style="font-size:{config.title_size_pt:.3g}pt">{_svg_escape(title)}</text>')
    left, top = 58.0, 34.0
    cell_w = max(16.0, (width - left - 20.0) / max(len(models), 1))
    cell_h = max(14.0, (height - top - 28.0) / max(len(curves), 1))
    color_map = {
        "predictive_success": "#2E7D32",
        "predictive_success_with_caveats": "#F9A825",
        "successful_rejection_finding": "#9E9E9E",
        "pinn_reproduction_failure": "#C62828",
        "incomplete_benchmark": "#FFFFFF",
    }
    for col, model_key in enumerate(models):
        x = left + col * cell_w + cell_w / 2.0
        lines.append(f'<text x="{x:.3f}" y="{top-7:.3f}" text-anchor="middle">M{SIX_MODELS[model_key].number}</text>')
    for row, curve_id in enumerate(curves):
        y = top + row * cell_h
        lines.append(f'<text x="{left-6:.3f}" y="{y+cell_h/2+3:.3f}" text-anchor="end">{_svg_escape(curve_id)}</text>')
        for col, model_key in enumerate(models):
            x = left + col * cell_w
            success_class = data.get("success", {}).get((curve_id, model_key), {}).get("success_class", "incomplete_benchmark")
            color = color_map.get(success_class, "#FFFFFF")
            lines.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{cell_w-1:.3f}" height="{cell_h-1:.3f}" fill="{color}" stroke="#ffffff" stroke-width="0.6"/>')
            symbol = "P" if success_class.startswith("predictive_success") else ("R" if success_class == "successful_rejection_finding" else "!")
            lines.append(f'<text x="{x+cell_w/2:.3f}" y="{y+cell_h/2+3:.3f}" text-anchor="middle" fill="#111111">{symbol}</text>')
    legend = [("Predictive", "#2E7D32"), ("Caveat", "#F9A825"), ("Rejected finding", "#9E9E9E")]
    legend_y = height - 12.0
    legend_x = left
    for idx, (label, color) in enumerate(legend):
        x = legend_x + idx * 64.0
        lines.append(f'<rect x="{x:.3f}" y="{legend_y-7:.3f}" width="8" height="8" fill="{color}"/>')
        lines.append(f'<text x="{x+12:.3f}" y="{legend_y:.3f}">{_svg_escape(label)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _render_metric_heatmap_svg(data: Dict[str, Any], spec: PublicationFigureSpec, config: PublicationFigureConfig) -> str:
    lines, width, height = _publication_svg_header(config)
    title = spec.title or config.title or "Model metric comparison: RMSE and AICc"
    curves = _publication_selected_curves(data, spec, config)
    models = list(spec.model_keys or config.selected_models or MODEL_KEYS)
    lines.append(f'<text x="{width/2:.3f}" y="16" text-anchor="middle" class="panel-title" style="font-size:{config.title_size_pt:.3g}pt">{_svg_escape(title)}</text>')
    values: List[float] = []
    for curve_id in curves:
        for model_key in models:
            val = _as_float(data.get("fits", {}).get((curve_id, model_key), {}).get("rmse_mpa"))
            if math.isfinite(val):
                values.append(val)
    v_min, v_max = (min(values), max(values)) if values else (0.0, 1.0)
    left, top = 58.0, 34.0
    cell_w = max(17.0, (width - left - 20.0) / max(len(models), 1))
    cell_h = max(14.0, (height - top - 28.0) / max(len(curves), 1))
    for col, model_key in enumerate(models):
        lines.append(f'<text x="{left+col*cell_w+cell_w/2:.3f}" y="{top-7:.3f}" text-anchor="middle">M{SIX_MODELS[model_key].number}</text>')
    for row, curve_id in enumerate(curves):
        row_fits = {
            model: _as_float(data.get("fits", {}).get((curve_id, model), {}).get("rmse_mpa"), float("inf"))
            for model in models
        }
        best_model = min(row_fits, key=row_fits.get) if row_fits else ""
        y = top + row * cell_h
        lines.append(f'<text x="{left-6:.3f}" y="{y+cell_h/2+3:.3f}" text-anchor="end">{_svg_escape(curve_id)}</text>')
        for col, model_key in enumerate(models):
            x = left + col * cell_w
            rmse = _as_float(data.get("fits", {}).get((curve_id, model_key), {}).get("rmse_mpa"))
            unit = 0.0 if not math.isfinite(rmse) or v_max <= v_min else (rmse - v_min) / max(v_max - v_min, 1.0e-12)
            shade = int(245 - 150 * (1.0 - unit))
            fill = f"rgb({shade},{shade},{255})"
            lines.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{cell_w-1:.3f}" height="{cell_h-1:.3f}" fill="{fill}" stroke="#ffffff" stroke-width="0.6"/>')
            text = "-" if not math.isfinite(rmse) else f"{rmse:.2g}"
            if model_key == best_model:
                text = "*" + text
            lines.append(f'<text x="{x+cell_w/2:.3f}" y="{y+cell_h/2+3:.3f}" text-anchor="middle">{_svg_escape(text)}</text>')
    lines.append(f'<text x="{left:.3f}" y="{height-8:.3f}" class="caption">Cell text is RMSE (MPa); * marks lowest RMSE per curve. AICc values remain in fit_diagnostics.csv.</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _render_loss_components_svg(data: Dict[str, Any], spec: PublicationFigureSpec, config: PublicationFigureConfig) -> str:
    lines, width, height = _publication_svg_header(config)
    title = spec.title or config.title or "Universal PINN loss components"
    lines.append(f'<text x="{width/2:.3f}" y="16" text-anchor="middle" class="panel-title" style="font-size:{config.title_size_pt:.3g}pt">{_svg_escape(title)}</text>')
    rows = data.get("loss_components", [])
    if not rows:
        lines.append(f'<text x="{width/2:.3f}" y="{height/2:.3f}" text-anchor="middle">No loss_components.csv available</text></svg>')
        return "\n".join(lines)
    keys = ["total_loss", "fit_loss", "data_loss", "physics_loss", "correction_loss"]
    x = np.asarray([_as_float(row.get("step"), idx + 1.0) for idx, row in enumerate(rows)], dtype=np.float64)
    y_arrays: List[np.ndarray] = []
    for key in keys:
        vals = np.asarray([_as_float(row.get(key)) for row in rows], dtype=np.float64)
        log_vals = np.full_like(vals, np.nan, dtype=np.float64)
        mask = vals > 0.0
        log_vals[mask] = np.log10(vals[mask])
        vals = log_vals
        y_arrays.append(vals)
    px, py = _draw_panel_axes(lines, (54.0, 32.0, width - 112.0, height - 70.0), [x], y_arrays, config, "Step", "log10(loss)")
    for idx, (key, y) in enumerate(zip(keys, y_arrays)):
        color = config.palette[idx % len(config.palette)]
        mask = np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            lines.append(f'<path d="{_publication_path(x[mask], y[mask], px, py, 1000)}" fill="none" stroke="{color}" stroke-width="{config.line_width_pt:.3f}"/>')
            legend_x = width - 54.0
            legend_y = 40.0 + idx * 11.0
            lines.append(f'<line x1="{legend_x:.3f}" y1="{legend_y-3:.3f}" x2="{legend_x+12:.3f}" y2="{legend_y-3:.3f}" stroke="{color}" stroke-width="{config.line_width_pt:.3f}"/>')
            lines.append(f'<text x="{legend_x+16:.3f}" y="{legend_y:.3f}">{_svg_escape(key)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_publication_figure_svg(
    data: Dict[str, Any],
    spec: PublicationFigureSpec,
    config: PublicationFigureConfig,
) -> str:
    figure_type = spec.figure_type.strip().lower()
    if figure_type in {"stress_fit", "stress_fit_all_curves", "curve_stress_fit"}:
        return _render_stress_or_residual_svg(data, spec, config, residual=False)
    if figure_type in {"residuals", "residuals_all_curves", "curve_residuals"}:
        return _render_stress_or_residual_svg(data, spec, config, residual=True)
    if figure_type == "acceptance_heatmap":
        return _render_acceptance_heatmap_svg(data, spec, config)
    if figure_type == "model_metric_heatmap":
        return _render_metric_heatmap_svg(data, spec, config)
    if figure_type == "pinn_loss_components":
        return _render_loss_components_svg(data, spec, config)
    raise ValueError(f"Unknown publication figure type: {spec.figure_type}")


def publication_figure_specs_for_bundle(
    data: Dict[str, Any],
    config: PublicationFigureConfig,
) -> List[PublicationFigureSpec]:
    prefix = config.filename_prefix.strip() or "Fig"
    curves = tuple(_publication_selected_curves(data, PublicationFigureSpec("stress_fit", ""), config))
    return [
        PublicationFigureSpec("stress_fit_all_curves", f"{prefix}_stress_fit_all_curves", "Stress relaxation fits", curves),
        PublicationFigureSpec("residuals_all_curves", f"{prefix}_residuals_all_curves", "Model residuals", curves),
        PublicationFigureSpec("acceptance_heatmap", f"{prefix}_acceptance_heatmap", "Publication success classification", curves),
        PublicationFigureSpec("model_metric_heatmap", f"{prefix}_model_metric_heatmap", "Model metric comparison", curves),
        PublicationFigureSpec("pinn_loss_components", f"{prefix}_pinn_loss_components", "PINN loss components", curves),
    ]


def export_publication_figure_bundle(
    run_dir: Path,
    specs: Sequence[PublicationFigureSpec],
    config: PublicationFigureConfig,
) -> PublicationFigureExportResult:
    run_dir = Path(run_dir)
    data = load_publication_figure_data(run_dir)
    selected_specs = list(specs) if specs else publication_figure_specs_for_bundle(data, config)
    output_dir = run_dir / "publication_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []
    warnings: List[str] = []
    manifest_rows: List[List[Any]] = []
    for spec in selected_specs:
        filename = spec.filename.strip() or spec.figure_type
        if not filename.lower().endswith(".svg"):
            filename += ".svg"
        target = output_dir / filename
        try:
            svg_text = render_publication_figure_svg(data, spec, config)
        except Exception as exc:
            warnings.append(f"{spec.figure_type}: {type(exc).__name__}: {exc}")
            continue
        target.write_text(svg_text, encoding="utf-8")
        files.append(target)
        manifest_rows.append([target.stem, spec.figure_type, "svg", str(target), config.width_mm, config.height_mm, config.dpi])
    manifest_path = output_dir / "figure_manifest.csv"
    write_csv(
        manifest_path,
        ["figure_id", "figure_type", "format", "path", "width_mm", "height_mm", "dpi"],
        manifest_rows,
    )
    write_json(output_dir / "figure_config.json", {**config.__dict__, "output_formats": list(config.output_formats), "palette": list(config.palette), "selected_curves": list(config.selected_curves) if config.selected_curves else None, "selected_models": list(config.selected_models) if config.selected_models else None})
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# Publication Figures",
                "",
                f"- Source run: {run_dir}",
                f"- Preset: {config.preset}",
                f"- Final size: {config.width_mm} mm x {config.height_mm} mm",
                f"- Raster DPI target: {config.dpi}",
                "- SVG files are the editable vector masters.",
                "- PDF/PNG/TIFF conversion is performed by the Qt GUI when requested and supported.",
                "- Source data are the run bundle cleaned_data, predictions, fit metrics, diagnostics, and publication success tables.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return PublicationFigureExportResult(output_dir=output_dir, manifest_path=manifest_path, files=files, warnings=warnings)


def svg_plot(path: Path, curve: RelaxationCurve, fit_results: Sequence[FitResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 920, 560
    margin = 64
    x = curve.time_s
    series = [curve.stress_mpa] + [r.prediction_mpa for r in fit_results if r.curve_id == curve.curve_id and np.all(np.isfinite(r.prediction_mpa))]
    y_min = min(float(np.min(s)) for s in series)
    y_max = max(float(np.max(s)) for s in series)
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0
    x_min, x_max = float(x[0]), float(x[-1])
    colors = ["#111111", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    def px(xv: float) -> float:
        return margin + (xv - x_min) / max(x_max - x_min, 1.0e-12) * (width - 2 * margin)

    def py(yv: float) -> float:
        return height - margin - (yv - y_min) / max(y_max - y_min, 1.0e-12) * (height - 2 * margin)

    def path_for(xs: np.ndarray, ys: np.ndarray) -> str:
        step = max(1, xs.size // 500)
        pts = [f"{px(float(xs[i])):.2f},{py(float(ys[i])):.2f}" for i in range(0, xs.size, step)]
        return "M " + " L ".join(pts)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.0f}" y="32" text-anchor="middle" font-family="Arial" font-size="18">{curve.curve_id} stress relaxation</text>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>',
        f'<text x="{width/2:.0f}" y="{height-16}" text-anchor="middle" font-family="Arial" font-size="13">Time (s)</text>',
        f'<text x="18" y="{height/2:.0f}" transform="rotate(-90 18 {height/2:.0f})" text-anchor="middle" font-family="Arial" font-size="13">Stress (MPa)</text>',
        f'<path d="{path_for(curve.time_s, curve.stress_mpa)}" fill="none" stroke="{colors[0]}" stroke-width="2.6"/>',
        f'<text x="{width-margin+8}" y="{margin+18}" font-family="Arial" font-size="12" fill="{colors[0]}">data</text>',
    ]
    for idx, res in enumerate([r for r in fit_results if r.curve_id == curve.curve_id and np.all(np.isfinite(r.prediction_mpa))], start=1):
        color = colors[idx % len(colors)]
        dash = "" if res.accepted else ' stroke-dasharray="6 5"'
        label = f"M{SIX_MODELS[res.model_key].number} {'ok' if res.accepted else 'fail'}"
        lines.append(f'<path d="{path_for(curve.time_s, res.prediction_mpa)}" fill="none" stroke="{color}" stroke-width="1.8"{dash}/>')
        lines.append(f'<text x="{width-margin+8}" y="{margin+18+idx*18}" font-family="Arial" font-size="12" fill="{color}">{label}</text>')
    for tick in np.linspace(x_min, x_max, 6):
        lines.append(f'<text x="{px(float(tick)):.1f}" y="{height-margin+18}" text-anchor="middle" font-family="Arial" font-size="10">{tick:.0f}</text>')
    for tick in np.linspace(y_min, y_max, 6):
        lines.append(f'<text x="{margin-8}" y="{py(float(tick))+4:.1f}" text-anchor="end" font-family="Arial" font-size="10">{tick:.1f}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def pinn_metric_lookup(pinn_metrics: Sequence[PinnedPredictionMetrics]) -> Dict[Tuple[str, str], PinnedPredictionMetrics]:
    return {(item.curve_id, item.model_key): item for item in pinn_metrics}


def joint_acceptance_rows(
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
) -> List[List[Any]]:
    pinn_by_key = pinn_metric_lookup(pinn_metrics)
    rows: List[List[Any]] = []
    for fit in fit_results:
        pinn = pinn_by_key.get((fit.curve_id, fit.model_key))
        evaluated = bool(pinn.evaluated) if pinn else False
        pinn_accepted = bool(pinn.accepted) if pinn else False
        joint_accepted = bool(fit.accepted and pinn_accepted)
        reason = "accepted" if joint_accepted else fit.reason
        if fit.accepted and pinn and not pinn_accepted:
            reason = pinn.reason
        elif fit.accepted and pinn is None:
            reason = "PINN metric missing"
        rows.append(
            [
                fit.curve_id,
                fit.model_key,
                SIX_MODELS[fit.model_key].number,
                fit.accepted,
                evaluated,
                pinn_accepted,
                joint_accepted,
                reason,
                fit.reason,
                "" if pinn is None else pinn.reason,
            ]
        )
    return rows


def fit_diagnostics_rows(fit_results: Sequence[FitResult]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for fit in fit_results:
        diag = fit.diagnostics or {}
        rows.append(
            [
                fit.curve_id,
                fit.model_key,
                SIX_MODELS[fit.model_key].number,
                diag.get("n_points", ""),
                diag.get("parameter_count", ""),
                diag.get("rss", ""),
                diag.get("aic", ""),
                diag.get("aicc", ""),
                diag.get("bic", ""),
                diag.get("residual_mean_mpa", ""),
                diag.get("residual_std_mpa", ""),
                diag.get("residual_lag1", ""),
                diag.get("durbin_watson", ""),
                diag.get("runs_z", ""),
                diag.get("long_time_rate_slope_abs", ""),
                diag.get("min_derivative_mpa_per_s", ""),
                diag.get("max_derivative_mpa_per_s", ""),
                diag.get("nearest_parameter_bound_fraction", ""),
                "; ".join(diag.get("parameter_bound_flags") or []),
                "; ".join(diag.get("publication_warnings") or []),
                "; ".join(diag.get("diagnostic_notes") or []),
            ]
        )
    return rows


def publication_readiness_rows(
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
) -> List[List[Any]]:
    pinn_by_key = pinn_metric_lookup(pinn_metrics)
    rows: List[List[Any]] = []
    for fit in fit_results:
        pinn = pinn_by_key.get((fit.curve_id, fit.model_key))
        warnings = list((fit.diagnostics or {}).get("publication_warnings") or [])
        diagnostic_notes = list((fit.diagnostics or {}).get("diagnostic_notes") or [])
        predictive_use = False
        publication_ready = False
        if not fit.accepted:
            predictive_use = False
            publication_ready = bool(fit.reason and fit.reason != "rejected")
            status = "rejected_model_ready_for_publication" if publication_ready else "diagnostic_only_incomplete"
            reason = (
                "publish as rejected/not predictive: " + fit.reason
                if publication_ready
                else "rejected model lacks a complete rejection reason"
            )
        elif pinn is None:
            status = "pinn_not_ready"
            reason = "PINN metric missing"
        elif not pinn.evaluated:
            status = "pinn_not_ready"
            reason = pinn.reason
        elif not pinn.accepted:
            status = "pinn_not_ready"
            reason = pinn.reason
        elif warnings:
            predictive_use = True
            publication_ready = True
            status = "predictive_model_ready_with_caveats"
            reason = "; ".join(warnings)
        else:
            predictive_use = True
            publication_ready = True
            status = "predictive_model_ready"
            reason = "accepted by model-data, physics, and PINN reproduction gates"
        rows.append(
            [
                fit.curve_id,
                fit.model_key,
                SIX_MODELS[fit.model_key].number,
                publication_ready,
                predictive_use,
                fit.accepted,
                bool(pinn.evaluated) if pinn else False,
                bool(pinn.accepted) if pinn else False,
                bool(pinn.joint_accepted) if pinn else False,
                status,
                reason,
                "; ".join(warnings),
                "; ".join(diagnostic_notes),
            ]
        )
    return rows


def publication_success_rows(
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
) -> List[List[Any]]:
    pinn_by_key = pinn_metric_lookup(pinn_metrics)
    rows: List[List[Any]] = []
    for fit in fit_results:
        pinn = pinn_by_key.get((fit.curve_id, fit.model_key))
        warnings = list((fit.diagnostics or {}).get("publication_warnings") or [])
        notes = list((fit.diagnostics or {}).get("diagnostic_notes") or [])
        benchmark_success = bool(fit.reason and np.all(np.isfinite(fit.prediction_mpa)))
        predictive_success = bool(
            fit.accepted
            and pinn is not None
            and pinn.evaluated
            and pinn.accepted
            and pinn.joint_accepted
        )
        rejection_success = bool(not fit.accepted and benchmark_success)
        if predictive_success and warnings:
            success_class = "predictive_success_with_caveats"
            success_claim = "successful predictive reproduction with literature/diagnostic caveats"
        elif predictive_success:
            success_class = "predictive_success"
            success_claim = "successful predictive reproduction under strict model-data, physics, and PINN gates"
        elif rejection_success:
            success_class = "successful_rejection_finding"
            success_claim = "successful benchmark classification: model is not predictive for this curve under strict gates"
        elif fit.accepted and pinn is not None and pinn.evaluated and not pinn.accepted:
            success_class = "pinn_reproduction_failure"
            success_claim = "analytical fit passed, but PINN reproduction failed strict gates"
        else:
            success_class = "incomplete_benchmark"
            success_claim = "benchmark classification incomplete"
        rows.append(
            [
                fit.curve_id,
                fit.model_key,
                SIX_MODELS[fit.model_key].number,
                benchmark_success,
                predictive_success,
                rejection_success,
                success_class,
                success_claim,
                fit.accepted,
                bool(pinn.evaluated) if pinn else False,
                bool(pinn.accepted) if pinn else False,
                bool(pinn.joint_accepted) if pinn else False,
                fit.reason,
                "" if pinn is None else pinn.reason,
                "; ".join(warnings),
                "; ".join(notes),
            ]
        )
    return rows


def run_summary_payload(
    curves: Sequence[RelaxationCurve],
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
) -> Dict[str, Any]:
    pinn_by_key = pinn_metric_lookup(pinn_metrics)
    total = len(fit_results)
    fit_accepted = sum(1 for item in fit_results if item.accepted)
    evaluated = sum(1 for item in pinn_metrics if item.evaluated)
    pinn_accepted = sum(1 for item in pinn_metrics if item.evaluated and item.accepted)
    skipped = sum(1 for item in pinn_metrics if not item.evaluated)
    joint_accepted = sum(
        1 for item in fit_results
        if item.accepted and pinn_by_key.get((item.curve_id, item.model_key)) and pinn_by_key[(item.curve_id, item.model_key)].accepted
    )
    by_model: Dict[str, Dict[str, Any]] = {}
    for key in MODEL_KEYS:
        model_fits = [item for item in fit_results if item.model_key == key]
        model_pinn = [item for item in pinn_metrics if item.model_key == key]
        by_model[key] = {
            "model_number": SIX_MODELS[key].number,
            "fit_accepted": sum(1 for item in model_fits if item.accepted),
            "fit_total": len(model_fits),
            "pinn_evaluated": sum(1 for item in model_pinn if item.evaluated),
            "pinn_accepted": sum(1 for item in model_pinn if item.evaluated and item.accepted),
            "joint_accepted": sum(
                1 for fit in model_fits
                if fit.accepted and pinn_by_key.get((fit.curve_id, fit.model_key)) and pinn_by_key[(fit.curve_id, fit.model_key)].accepted
            ),
        }
    by_curve: Dict[str, Dict[str, Any]] = {}
    for curve in curves:
        curve_fits = [item for item in fit_results if item.curve_id == curve.curve_id]
        curve_pinn = [item for item in pinn_metrics if item.curve_id == curve.curve_id]
        by_curve[curve.curve_id] = {
            "fit_accepted": sum(1 for item in curve_fits if item.accepted),
            "fit_total": len(curve_fits),
            "pinn_evaluated": sum(1 for item in curve_pinn if item.evaluated),
            "pinn_accepted": sum(1 for item in curve_pinn if item.evaluated and item.accepted),
            "joint_accepted": sum(
                1 for fit in curve_fits
                if fit.accepted and pinn_by_key.get((fit.curve_id, fit.model_key)) and pinn_by_key[(fit.curve_id, fit.model_key)].accepted
            ),
        }
    readiness_rows = publication_readiness_rows(fit_results, pinn_metrics)
    success_rows = publication_success_rows(fit_results, pinn_metrics)
    readiness_counts: Dict[str, int] = {}
    success_counts: Dict[str, int] = {}
    publication_ready_total = 0
    predictive_ready_total = 0
    rejected_ready_total = 0
    for row in readiness_rows:
        status = str(row[9])
        readiness_counts[status] = readiness_counts.get(status, 0) + 1
        publication_ready_total += int(bool(row[3]))
        predictive_ready_total += int(bool(row[4]))
        rejected_ready_total += int(status == "rejected_model_ready_for_publication")
    benchmark_success_total = 0
    predictive_success_total = 0
    rejection_success_total = 0
    for row in success_rows:
        success_class = str(row[6])
        success_counts[success_class] = success_counts.get(success_class, 0) + 1
        benchmark_success_total += int(bool(row[3]))
        predictive_success_total += int(bool(row[4]))
        rejection_success_total += int(bool(row[5]))
    return {
        "curves": len(curves),
        "curve_ids": [curve.curve_id for curve in curves],
        "model_fit_total": total,
        "model_fit_accepted": fit_accepted,
        "pinn_total": len(pinn_metrics),
        "pinn_evaluated": evaluated,
        "pinn_accepted": pinn_accepted,
        "pinn_skipped_invalid_fit": skipped,
        "joint_accepted": joint_accepted,
        "publication_readiness": readiness_counts,
        "publication_ready_total": publication_ready_total,
        "predictive_ready_total": predictive_ready_total,
        "rejected_model_ready_total": rejected_ready_total,
        "publication_success": success_counts,
        "benchmark_success_total": benchmark_success_total,
        "predictive_success_total": predictive_success_total,
        "rejection_success_total": rejection_success_total,
        "by_model": by_model,
        "by_curve": by_curve,
    }


def publication_summary_markdown(
    curves: Sequence[RelaxationCurve],
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
) -> str:
    summary = run_summary_payload(curves, fit_results, pinn_metrics)
    pinn_by_key = pinn_metric_lookup(pinn_metrics)
    readiness = publication_readiness_rows(fit_results, pinn_metrics)
    readiness_counts = summary.get("publication_readiness", {})
    success_counts = summary.get("publication_success", {})
    lines = [
        "# Stress-Relaxation PINN Run Summary",
        "",
        f"- Curves: {summary['curves']}",
        f"- Successful benchmark classifications: {summary.get('benchmark_success_total', 0)}/{summary['model_fit_total']}",
        f"- Predictive successes: {summary.get('predictive_success_total', 0)}/{summary['model_fit_total']}",
        f"- Successful rejection findings: {summary.get('rejection_success_total', 0)}/{summary['model_fit_total']}",
        f"- Analytical model fits accepted: {summary['model_fit_accepted']}/{summary['model_fit_total']}",
        f"- PINN reproductions accepted among evaluated fits: {summary['pinn_accepted']}/{summary['pinn_evaluated']}",
        f"- Joint accepted fits: {summary['joint_accepted']}/{summary['model_fit_total']}",
        f"- PINN skipped because analytical fit was rejected: {summary['pinn_skipped_invalid_fit']}",
        f"- Publication-ready cases, including accepted and explicitly rejected models: {summary.get('publication_ready_total', 0)}/{summary['model_fit_total']}",
        f"- Predictive-model ready cases: {summary.get('predictive_ready_total', 0)}/{summary['model_fit_total']}",
        f"- Predictive-model ready with caveats: {readiness_counts.get('predictive_model_ready_with_caveats', 0)}",
        f"- Rejected-model cases ready for publication as rejections: {summary.get('rejected_model_ready_total', 0)}",
        f"- Success classes: {', '.join(f'{key}={value}' for key, value in sorted(success_counts.items()))}",
        "",
        "Claim discipline: all cases may be reported as successful benchmark classifications; only joint-accepted cases may be reported as predictive successes.",
        "",
        "## Best Model By Curve",
        "",
        "| Curve | Best analytical fit | RMSE (MPa) | R2 | Best AICc fit | Best joint-accepted fit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for curve in curves:
        curve_fits = [item for item in fit_results if item.curve_id == curve.curve_id and item.accepted]
        best_fit = min(curve_fits, key=lambda item: item.rmse_mpa) if curve_fits else None
        finite_aicc = [
            item for item in curve_fits
            if math.isfinite(float((item.diagnostics or {}).get("aicc", float("nan"))))
        ]
        best_aicc = min(finite_aicc, key=lambda item: float(item.diagnostics["aicc"])) if finite_aicc else None
        joint_fits = [
            item for item in curve_fits
            if pinn_by_key.get((item.curve_id, item.model_key)) and pinn_by_key[(item.curve_id, item.model_key)].accepted
        ]
        best_joint = min(joint_fits, key=lambda item: item.rmse_mpa) if joint_fits else None
        lines.append(
            "| {curve} | {best_fit} | {rmse} | {r2} | {best_aicc} | {best_joint} |".format(
                curve=curve.curve_id,
                best_fit="-" if best_fit is None else f"M{SIX_MODELS[best_fit.model_key].number}",
                rmse="-" if best_fit is None else f"{best_fit.rmse_mpa:.5g}",
                r2="-" if best_fit is None else f"{best_fit.r2:.6f}",
                best_aicc="-" if best_aicc is None else f"M{SIX_MODELS[best_aicc.model_key].number}",
                best_joint="-" if best_joint is None else f"M{SIX_MODELS[best_joint.model_key].number}",
            )
        )
    caveats = [row for row in readiness if row[9] == "predictive_model_ready_with_caveats"]
    lines.extend(["", "## Publication Caveats", ""])
    if caveats:
        for row in caveats[:18]:
            lines.append(f"- {row[0]} M{row[2]}: {row[10]}")
    else:
        lines.append("- None")
    rejected = [item for item in fit_results if not item.accepted]
    lines.extend(["", "## Rejected Analytical Fits", ""])
    if rejected:
        for item in rejected:
            lines.append(f"- {item.curve_id} M{SIX_MODELS[item.model_key].number}: {item.reason}")
    else:
        lines.append("- None")
    near_miss = [
        item for item in pinn_metrics
        if item.evaluated and not item.accepted and math.isfinite(item.residual_rms_norm)
    ]
    near_miss.sort(key=lambda item: item.residual_rms_norm)
    lines.extend(["", "## PINN Residual Near Misses", ""])
    if near_miss:
        for item in near_miss[:12]:
            over = (item.residual_rms_norm / PINN_RESIDUAL_RMS_GATE - 1.0) * 100.0
            lines.append(
                f"- {item.curve_id} M{SIX_MODELS[item.model_key].number}: "
                f"residual={item.residual_rms_norm:.6g} ({over:.1f}% over gate)"
            )
    else:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def literature_review_markdown() -> str:
    lines = [
        "# Literature And Model Audit Notes",
        "",
        "This run treats the six constitutive equations as source-defined analytical models and uses the PINN only as a hard-initial-condition residual-correction reproducer for analytically accepted fits.",
        "",
        "## References Used By The Workflow",
        "",
    ]
    for ref in LITERATURE_REFERENCES:
        doi = ref.get("doi", "")
        local_file = ref.get("local_file", "")
        lines.extend(
            [
                f"### {ref['key']}",
                f"- Citation: {ref['citation']}",
                f"- DOI: {doi if doi else '-'}",
                f"- Local file: {local_file if local_file else '-'}",
                f"- Workflow role: {ref['role']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Implementation Consequences",
            "",
            "- Model-data gates remain strict and are not relaxed to force agreement.",
            "- Rejected analytical fits are excluded from PINN training and marked diagnostic-only.",
            "- Model 5 is checked for the negative-kappa stress reversal described in the six-model review.",
            "- Power-law models export a long-time log-rate slope diagnostic because the review warns that power-law forms become questionable when the absolute slope is below one.",
            "- AIC, AICc, BIC, residual autocorrelation, Durbin-Watson, runs-test, monotonicity, and parameter-bound diagnostics are exported for publication review.",
            "- Publication readiness is separate from numerical fit acceptance: a joint-accepted model can still be marked publishable with caveats when diagnostics expose known interpretive limitations.",
            "- Publication success is reported at two levels: benchmark success means the case was reproducibly evaluated and classified; predictive success means the analytical fit and PINN reproduction both passed strict gates.",
            "- Rejected analytical fits are successful benchmark findings when the rejection reason is explicit, traceable to exported metrics, and aligned with the model-limitations literature.",
            "",
        ]
    )
    return "\n".join(lines)


def export_artifacts(
    run_dir: Path,
    config: PipelineConfig,
    curves: Sequence[RelaxationCurve],
    fit_results: Sequence[FitResult],
    pinn_metrics: Sequence[PinnedPredictionMetrics],
    environment: Dict[str, Any],
    pinn_model: Optional[UniversalHybridPINN] = None,
    pinn_history: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", {**config.__dict__, "workbook_path": str(config.workbook_path), "output_root": str(config.output_root), "curve_ids": list(config.curve_ids) if config.curve_ids else None, "model_keys": list(config.model_keys)})
    write_json(run_dir / "environment.json", environment)
    write_json(run_dir / "literature_references.json", list(LITERATURE_REFERENCES))
    (run_dir / "literature_review.md").write_text(literature_review_markdown(), encoding="utf-8")
    write_json(
        run_dir / "equations_metadata.json",
        {
            key: {
                "number": model.number,
                "label": model.label,
                "family": model.family,
                "source_note": model.source_note,
                "equation_latex": model.equation_latex,
                "known_limitation": model.known_limitation,
                "parameters": [spec.__dict__ for spec in model.parameter_specs],
            }
            for key, model in SIX_MODELS.items()
        },
    )
    if config.workbook_path.exists():
        write_json(run_dir / "input_hashes.json", {str(config.workbook_path): file_sha256(config.workbook_path)})
    if config.run_notes.strip():
        (run_dir / "run_notes.txt").write_text(config.run_notes.strip() + "\n", encoding="utf-8")
    for curve in curves:
        write_csv(
            run_dir / "cleaned_data" / f"{curve.curve_id}.csv",
            ["time_s", "stress_MPa", "sigma_minus_sigma0_MPa", "condition", "strain_level", "source"],
            (
                [float(t), float(s), float(s - curve.sigma0), curve.condition, curve.strain_level, curve.source]
                for t, s in zip(curve.time_s, curve.stress_mpa)
            ),
        )
    write_csv(
        run_dir / "fit_parameters.csv",
        ["curve_id", "model_key", "model_number", "accepted", "admissible", "r2", "rmse_mpa", "max_abs_mpa", "stress_drop_mpa", "reason", "params_json"],
        (
            [
                res.curve_id,
                res.model_key,
                SIX_MODELS[res.model_key].number,
                res.accepted,
                res.admissible,
                res.r2,
                res.rmse_mpa,
                res.max_abs_mpa,
                res.stress_drop_mpa,
                res.reason,
                json.dumps(res.expanded_params, sort_keys=True),
            ]
            for res in fit_results
        ),
    )
    write_json(
        run_dir / "fit_parameters.json",
        [
            {
                "curve_id": res.curve_id,
                "model_key": res.model_key,
                "model_number": SIX_MODELS[res.model_key].number,
                "accepted": res.accepted,
                "admissible": res.admissible,
                "gate_passed": res.gate_passed,
                "reason": res.reason,
                "params": res.params,
                "expanded_params": res.expanded_params,
                "r2": res.r2,
                "rmse_mpa": res.rmse_mpa,
                "max_abs_mpa": res.max_abs_mpa,
                "stress_drop_mpa": res.stress_drop_mpa,
                "diagnostics": res.diagnostics,
            }
            for res in fit_results
        ],
    )
    write_csv(
        run_dir / "fit_diagnostics.csv",
        [
            "curve_id",
            "model_key",
            "model_number",
            "n_points",
            "parameter_count",
            "rss",
            "aic",
            "aicc",
            "bic",
            "residual_mean_mpa",
            "residual_std_mpa",
            "residual_lag1",
            "durbin_watson",
            "runs_z",
            "long_time_rate_slope_abs",
            "min_derivative_mpa_per_s",
            "max_derivative_mpa_per_s",
            "nearest_parameter_bound_fraction",
            "parameter_bound_flags",
            "publication_warnings",
            "diagnostic_notes",
        ],
        fit_diagnostics_rows(fit_results),
    )
    write_json(
        run_dir / "fit_diagnostics.json",
        [
            {
                "curve_id": res.curve_id,
                "model_key": res.model_key,
                "model_number": SIX_MODELS[res.model_key].number,
                **(res.diagnostics or {}),
            }
            for res in fit_results
        ],
    )
    curves_by_id = {curve.curve_id: curve for curve in curves}
    for res in fit_results:
        curve = curves_by_id[res.curve_id]
        write_csv(
            run_dir / "predictions" / f"{res.curve_id}_{res.model_key}.csv",
            ["time_s", "stress_data_MPa", "stress_model_MPa", "residual_MPa", "accepted", "reason"],
            (
                [float(t), float(sd), float(sp), float(rr), res.accepted, res.reason]
                for t, sd, sp, rr in zip(curve.time_s, curve.stress_mpa, res.prediction_mpa, res.residual_mpa)
            ),
        )
    write_csv(
        run_dir / "pinn_metrics.csv",
        [
            "curve_id",
            "model_key",
            "evaluated",
            "accepted",
            "fit_accepted",
            "joint_accepted",
            "rmse_to_model_mpa",
            "max_abs_to_model_mpa",
            "residual_rms_norm",
            "reason",
            "fit_reason",
        ],
        (
            [
                m.curve_id,
                m.model_key,
                m.evaluated,
                m.accepted,
                m.fit_accepted,
                m.joint_accepted,
                m.rmse_to_model_mpa,
                m.max_abs_to_model_mpa,
                m.residual_rms_norm,
                m.reason,
                m.fit_reason,
            ]
            for m in pinn_metrics
        ),
    )
    write_csv(
        run_dir / "joint_acceptance.csv",
        [
            "curve_id",
            "model_key",
            "model_number",
            "fit_accepted",
            "pinn_evaluated",
            "pinn_accepted",
            "joint_accepted",
            "joint_reason",
            "fit_reason",
            "pinn_reason",
        ],
        joint_acceptance_rows(fit_results, pinn_metrics),
    )
    write_csv(
        run_dir / "publication_readiness.csv",
        [
            "curve_id",
            "model_key",
            "model_number",
            "ready_for_publication",
            "predictive_use",
            "fit_accepted",
            "pinn_evaluated",
            "pinn_accepted",
            "joint_accepted",
            "publication_status",
            "publication_reason",
            "diagnostic_warnings",
            "diagnostic_notes",
        ],
        publication_readiness_rows(fit_results, pinn_metrics),
    )
    write_csv(
        run_dir / "publication_success.csv",
        [
            "curve_id",
            "model_key",
            "model_number",
            "benchmark_success",
            "predictive_success",
            "rejection_success",
            "success_class",
            "success_claim",
            "fit_accepted",
            "pinn_evaluated",
            "pinn_accepted",
            "joint_accepted",
            "fit_reason",
            "pinn_reason",
            "diagnostic_warnings",
            "diagnostic_notes",
        ],
        publication_success_rows(fit_results, pinn_metrics),
    )
    write_json(run_dir / "run_summary.json", run_summary_payload(curves, fit_results, pinn_metrics))
    (run_dir / "publication_summary.md").write_text(
        publication_summary_markdown(curves, fit_results, pinn_metrics),
        encoding="utf-8",
    )
    if pinn_history is not None:
        write_csv(
            run_dir / "pinn_loss_history.csv",
            ["step", "loss"],
            (
                [row.get("step", idx), row.get("total_loss", float("nan"))]
                for idx, row in enumerate(pinn_history, start=1)
            ),
        )
        write_csv(
            run_dir / "loss_components.csv",
            ["step", "phase", "total_loss", "data_loss", "fit_loss", "physics_loss", "correction_loss"],
            (
                [
                    row.get("step", idx),
                    row.get("phase", ""),
                    row.get("total_loss", float("nan")),
                    row.get("data_loss", float("nan")),
                    row.get("fit_loss", float("nan")),
                    row.get("physics_loss", float("nan")),
                    row.get("correction_loss", float("nan")),
                ]
                for idx, row in enumerate(pinn_history, start=1)
            ),
        )
    for curve in curves:
        svg_plot(run_dir / "figures" / f"{curve.curve_id}_models.svg", curve, fit_results)
    if pinn_model is not None:
        torch.save(
            {
                "state_dict": pinn_model.state_dict(),
                "model_keys": MODEL_KEYS,
                "parameter_names": PARAMETER_NAMES,
                "condition_to_index": CONDITION_TO_INDEX,
                "sigma_ref": float(getattr(pinn_model, "sigma_ref", float("nan"))),
                "scale_ref": float(getattr(pinn_model, "scale_ref", float("nan"))),
            },
            run_dir / "universal_hybrid_pinn.pt",
        )
    command = (
        f'"{sys.executable}" journal_pinn_app.py --run --workbook "{config.workbook_path}" '
        f'--output-root "{config.output_root}" --device {config.device} --seed {config.seed} '
        f'--models {",".join(config.model_keys)} '
        f'--max-fit-points {config.max_fit_points} --fit-starts {config.fit_starts} '
        f'--fit-adam-steps {config.fit_adam_steps} --fit-lbfgs-iter {config.fit_lbfgs_iter} '
        f'--pinn-points-per-fit {config.pinn_points_per_fit} --pinn-adam-steps {config.pinn_adam_steps} '
        f'--pinn-lbfgs-iter {config.pinn_lbfgs_iter} --pinn-residual-finetune-steps {config.pinn_residual_finetune_steps}'
    )
    if config.curve_ids:
        command += f' --curves {",".join(config.curve_ids)}'
    if config.skip_pinn:
        command += " --skip-pinn"
    if config.strict_optional_environment:
        command += " --strict-optional-env"
    (run_dir / "reproduce_command.txt").write_text(command + "\n", encoding="utf-8")


def run_publication_pipeline(
    config: PipelineConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> PipelineResult:
    set_deterministic(config.seed)

    def emit(message: str) -> None:
        if progress:
            progress(message)

    environment = environment_report(strict_optional=config.strict_optional_environment)
    emit("Environment checked.")
    actual_device = resolve_device(config.device)
    environment["torch_device"] = device_report(actual_device, config.device)
    device_message = f"Using torch device: {actual_device}"
    if actual_device.type == "cuda":
        device_info = environment["torch_device"]
        device_message += f" ({device_info.get('cuda_name', 'CUDA')})"
    elif str(config.device).strip().lower() not in {"", "auto", "cpu", "cpu:0"}:
        device_message += f" requested from '{config.device}'"
    emit(device_message)
    curves = extract_sheet4_curves(config.workbook_path)
    for curve in curves:
        validate_curve(curve)
    if config.curve_ids:
        selected = set(config.curve_ids)
        curves = [curve for curve in curves if curve.curve_id in selected]
    if not curves:
        raise RuntimeError("No curves selected for analysis.")
    run_id = datetime.now().strftime("journal_run_%Y%m%d_%H%M%S")
    run_dir = config.output_root / run_id
    emit(f"Loaded {len(curves)} dense Sheet4 curves.")
    fit_results: List[FitResult] = []
    total = len(curves) * len(config.model_keys)
    done = 0
    for curve in curves:
        for model_key in config.model_keys:
            done += 1
            emit(f"Fitting {curve.curve_id} with {model_key} ({done}/{total})...")
            fit_results.append(fit_curve_model(curve, model_key, config))
    curves_by_id = {curve.curve_id: curve for curve in curves}
    pinn_model: Optional[UniversalHybridPINN] = None
    pinn_history: List[Dict[str, Any]] = []
    pinn_metrics: List[PinnedPredictionMetrics] = []
    if not config.skip_pinn:
        accepted_fit_count = sum(1 for res in fit_results if res.accepted and res.admissible)
        if accepted_fit_count == 0:
            emit("No accepted analytical fits; PINN training skipped.")
            pinn_metrics = [
                PinnedPredictionMetrics(
                    res.curve_id,
                    res.model_key,
                    False,
                    False,
                    res.accepted,
                    False,
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    "skipped: no accepted analytical fits available for PINN training",
                    res.reason,
                )
                for res in fit_results
            ]
        else:
            emit(f"Training universal hybrid PINN on {accepted_fit_count} accepted analytical fits...")
            pinn_model, pinn_history = train_universal_pinn(curves_by_id, fit_results, config, progress=emit)
            pinn_metrics = evaluate_pinn_metrics(pinn_model, curves_by_id, fit_results, resolve_device(config.device))
    else:
        pinn_metrics = [
            PinnedPredictionMetrics(
                res.curve_id,
                res.model_key,
                False,
                False,
                res.accepted,
                False,
                float("nan"),
                float("nan"),
                float("nan"),
                "PINN training skipped",
                res.reason,
            )
            for res in fit_results
        ]
    export_artifacts(run_dir, config, curves, fit_results, pinn_metrics, environment, pinn_model, pinn_history)
    emit(f"Run bundle written to {run_dir}")
    return PipelineResult(run_dir=run_dir, curves=curves, fit_results=fit_results, pinn_metrics=pinn_metrics, environment=environment)


def summarize_results(result: PipelineResult) -> str:
    accepted_fits = sum(1 for item in result.fit_results if item.accepted)
    evaluated_pinn = sum(1 for item in result.pinn_metrics if item.evaluated)
    accepted_pinn = sum(1 for item in result.pinn_metrics if item.evaluated and item.accepted)
    skipped_pinn = sum(1 for item in result.pinn_metrics if not item.evaluated)
    joint_accepted = sum(1 for item in result.pinn_metrics if item.joint_accepted)
    readiness_counts: Dict[str, int] = {}
    success_counts: Dict[str, int] = {}
    ready_total = 0
    benchmark_success_total = 0
    for row in publication_readiness_rows(result.fit_results, result.pinn_metrics):
        status = str(row[9])
        readiness_counts[status] = readiness_counts.get(status, 0) + 1
        ready_total += int(bool(row[3]))
    for row in publication_success_rows(result.fit_results, result.pinn_metrics):
        success_class = str(row[6])
        success_counts[success_class] = success_counts.get(success_class, 0) + 1
        benchmark_success_total += int(bool(row[3]))
    lines = [
        f"Run directory: {result.run_dir}",
        f"Curves: {len(result.curves)}",
        f"Successful benchmark classifications: {benchmark_success_total}/{len(result.fit_results)}",
        f"Analytical model fits accepted: {accepted_fits}/{len(result.fit_results)}",
        f"PINN reproductions accepted among evaluated fits: {accepted_pinn}/{evaluated_pinn}",
        f"Joint accepted for publication: {joint_accepted}/{len(result.fit_results)}",
        f"PINN skipped because analytical fit was rejected or unavailable: {skipped_pinn}",
        "Publication readiness: "
        f"ready cases={ready_total}/{len(result.fit_results)}, "
        f"predictive ready={readiness_counts.get('predictive_model_ready', 0)}, "
        f"predictive ready with caveats={readiness_counts.get('predictive_model_ready_with_caveats', 0)}, "
        f"ready as rejected={readiness_counts.get('rejected_model_ready_for_publication', 0)}",
        "Success classes: " + ", ".join(f"{key}={value}" for key, value in sorted(success_counts.items())),
    ]
    failed = [item for item in result.fit_results if not item.accepted][:8]
    if failed:
        lines.append("First rejected model fits:")
        lines.extend(f"  {item.curve_id} {item.model_key}: {item.reason}" for item in failed)
    warnings = result.environment.get("warnings") or []
    if warnings:
        lines.append("Environment warnings:")
        lines.extend(f"  {warning}" for warning in warnings)
    return "\n".join(lines)
