"""Qt GUI and CLI entry point for the journal-grade stress-relaxation PINN workflow."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from journal_pinn_core import (MODEL_KEYS, SIX_MODELS, PipelineConfig,
                               PipelineResult, PublicationFigureConfig,
                               PublicationFigureSpec,
                               export_publication_figure_bundle,
                               extract_sheet4_curves, fit_diagnostics_rows,
                               load_publication_figure_data,
                               publication_figure_specs_for_bundle,
                               publication_readiness_rows,
                               publication_success_rows,
                               render_publication_figure_svg,
                               run_publication_pipeline, summarize_results)

try:
    from relaxation_plugin import catalog as relaxation_catalog
except Exception:
    relaxation_catalog = None  # type: ignore[assignment]


DEFAULT_WORKBOOK = Path("FILES/1-s2.0-S0921509323009784-mmc1.xlsx")
RUN_INDEX_FILENAME = "journal_run_index.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Journal-grade universal PINN workflow for the six stress-relaxation models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the production pipeline from the command line.",
    )
    parser.add_argument(
        "--gui", action="store_true", help="Launch the Qt workflow GUI."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=DEFAULT_WORKBOOK,
        help="Supplementary workbook path.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("journal_runs"),
        help="Directory for timestamped run bundles.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device; 'auto' selects CUDA when available.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--curves",
        type=str,
        help="Comma-separated curve ids, e.g. ST_30,ST_75. Defaults to all Sheet4 curves.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODEL_KEYS),
        help="Comma-separated model keys.",
    )
    parser.add_argument("--max-fit-points", type=int, default=800)
    parser.add_argument("--fit-starts", type=int, default=8)
    parser.add_argument("--fit-adam-steps", type=int, default=450)
    parser.add_argument("--fit-lbfgs-iter", type=int, default=80)
    parser.add_argument("--pinn-points-per-fit", type=int, default=160)
    parser.add_argument("--pinn-adam-steps", type=int, default=1200)
    parser.add_argument("--pinn-lbfgs-iter", type=int, default=120)
    parser.add_argument("--pinn-residual-finetune-steps", type=int, default=150)
    parser.add_argument(
        "--skip-pinn", action="store_true", help="Only run analytical model fitting."
    )
    parser.add_argument(
        "--strict-optional-env",
        action="store_true",
        help="Fail if pandas/scipy/matplotlib are broken.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    curves = (
        tuple(item.strip() for item in args.curves.split(",") if item.strip())
        if args.curves
        else None
    )
    models = tuple(item.strip() for item in args.models.split(",") if item.strip())
    unknown = [key for key in models if key not in MODEL_KEYS]
    if unknown:
        raise SystemExit(f"Unknown model keys: {', '.join(unknown)}")
    return PipelineConfig(
        workbook_path=args.workbook,
        output_root=args.output_root,
        model_keys=models,
        curve_ids=curves,
        seed=args.seed,
        device=args.device,
        max_fit_points=args.max_fit_points,
        fit_starts=args.fit_starts,
        fit_adam_steps=args.fit_adam_steps,
        fit_lbfgs_iter=args.fit_lbfgs_iter,
        pinn_points_per_fit=args.pinn_points_per_fit,
        pinn_adam_steps=args.pinn_adam_steps,
        pinn_lbfgs_iter=args.pinn_lbfgs_iter,
        pinn_residual_finetune_steps=args.pinn_residual_finetune_steps,
        skip_pinn=args.skip_pinn,
        strict_optional_environment=args.strict_optional_env,
    )


def run_cli(args: argparse.Namespace) -> int:
    config = config_from_args(args)

    def progress(message: str) -> None:
        print(message, flush=True)

    try:
        result = run_publication_pipeline(config, progress=progress)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        _upsert_run_record(config.output_root, _run_record_from_bundle(result.run_dir))
    except Exception as exc:
        print(f"WARNING: could not update run archive: {exc}", file=sys.stderr)
    print(summarize_results(result))
    return 0


def _open_path(path: Path) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


def _read_csv_dicts(path: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {key: "" if value is None else value for key, value in row.items()}
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_json_dict(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "accepted"}


def _run_index_path(output_root: Path) -> Path:
    return Path(output_root) / RUN_INDEX_FILENAME


def _load_run_index(output_root: Path) -> List[Dict[str, Any]]:
    path = _run_index_path(output_root)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return payload if isinstance(payload, list) else []


def _save_run_index(output_root: Path, records: Sequence[Dict[str, Any]]) -> None:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        records, key=lambda item: str(item.get("created", "")), reverse=True
    )
    _run_index_path(root).write_text(json.dumps(ordered, indent=2), encoding="utf-8")


def _infer_created_from_run_dir(run_dir: Path) -> str:
    match = re.search(r"journal_run_(\d{8})_(\d{6})", run_dir.name)
    if match:
        stamp = match.group(1) + match.group(2)
        try:
            return datetime.strptime(stamp, "%Y%m%d%H%M%S").isoformat(
                timespec="seconds"
            )
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat(
            timespec="seconds"
        )
    except OSError:
        return ""


def _run_record_from_bundle(run_dir: Path, status: str = "Completed") -> Dict[str, Any]:
    run_dir = Path(run_dir)
    config = _read_json_dict(run_dir / "config.json")
    environment = _read_json_dict(run_dir / "environment.json")
    run_summary = _read_json_dict(run_dir / "run_summary.json")
    fit_rows = _read_csv_dicts(run_dir / "fit_parameters.csv")
    pinn_rows = _read_csv_dicts(run_dir / "pinn_metrics.csv")
    readiness_rows = _read_csv_dicts(run_dir / "publication_readiness.csv")
    success_rows = _read_csv_dicts(run_dir / "publication_success.csv")
    prediction_files = sorted((run_dir / "predictions").glob("*.csv"))
    cleaned_files = sorted((run_dir / "cleaned_data").glob("*.csv"))

    curve_ids = sorted(
        {row.get("curve_id", "") for row in fit_rows if row.get("curve_id")}
    )
    if not curve_ids:
        curve_ids = sorted(path.stem for path in cleaned_files)
    model_keys = sorted(
        {row.get("model_key", "") for row in fit_rows if row.get("model_key")}
    )
    if not model_keys:
        raw_models = config.get("model_keys") or []
        model_keys = list(raw_models) if isinstance(raw_models, list) else []

    fit_total = len(fit_rows)
    fit_accepted = sum(1 for row in fit_rows if _truthy(row.get("accepted", "")))
    pinn_total = len(pinn_rows)
    fit_by_key = {
        (row.get("curve_id", ""), row.get("model_key", "")): row for row in fit_rows
    }
    pinn_evaluated = 0
    pinn_accepted = 0
    joint_accepted = 0
    for row in pinn_rows:
        key = (row.get("curve_id", ""), row.get("model_key", ""))
        fit_row = fit_by_key.get(key, {})
        fit_ok = _truthy(row.get("fit_accepted", fit_row.get("accepted", "")))
        evaluated = _truthy(
            row.get("evaluated", "true" if row.get("accepted", "") != "" else "")
        )
        pinn_ok = _truthy(row.get("accepted", ""))
        joint_ok = (
            _truthy(row.get("joint_accepted", ""))
            if "joint_accepted" in row
            else bool(fit_ok and pinn_ok)
        )
        pinn_evaluated += int(evaluated)
        pinn_accepted += int(evaluated and pinn_ok)
        joint_accepted += int(joint_ok)
    readiness_counts: Dict[str, int] = {}
    success_counts: Dict[str, int] = {}
    publication_ready_total = 0
    predictive_ready_total = 0
    rejected_ready_total = 0
    for row in readiness_rows:
        status_key = row.get("publication_status", "")
        readiness_counts[status_key] = readiness_counts.get(status_key, 0) + 1
        publication_ready_total += int(
            _truthy(row.get("ready_for_publication", ""))
            or status_key
            in {
                "predictive_model_ready",
                "predictive_model_ready_with_caveats",
                "rejected_model_ready_for_publication",
                "publication_ready",
                "publishable_with_caveats",
            }
        )
        predictive_ready_total += int(
            _truthy(row.get("predictive_use", ""))
            or status_key
            in {
                "predictive_model_ready",
                "predictive_model_ready_with_caveats",
                "publication_ready",
                "publishable_with_caveats",
            }
        )
        rejected_ready_total += int(
            status_key == "rejected_model_ready_for_publication"
        )
    benchmark_success_total = 0
    predictive_success_total = 0
    rejection_success_total = 0
    for row in success_rows:
        class_key = row.get("success_class", "")
        success_counts[class_key] = success_counts.get(class_key, 0) + 1
        benchmark_success_total += int(_truthy(row.get("benchmark_success", "")))
        predictive_success_total += int(_truthy(row.get("predictive_success", "")))
        rejection_success_total += int(_truthy(row.get("rejection_success", "")))
    torch_device = (
        environment.get("torch_device")
        if isinstance(environment.get("torch_device"), dict)
        else {}
    )
    notes_path = run_dir / "run_notes.txt"
    notes = (
        notes_path.read_text(encoding="utf-8").strip()
        if notes_path.exists()
        else str(config.get("run_notes", "") or "")
    )
    summary = (
        f"Curves: {len(curve_ids)}; model fits accepted: {fit_accepted}/{fit_total}; "
        f"PINN accepted: {pinn_accepted}/{pinn_evaluated}; "
        f"joint accepted: {joint_accepted}/{fit_total}; predictions: {len(prediction_files)}"
    )
    if run_summary:
        fit_total = int(run_summary.get("model_fit_total", fit_total))
        fit_accepted = int(run_summary.get("model_fit_accepted", fit_accepted))
        pinn_total = int(run_summary.get("pinn_total", pinn_total))
        pinn_evaluated = int(run_summary.get("pinn_evaluated", pinn_evaluated))
        pinn_accepted = int(run_summary.get("pinn_accepted", pinn_accepted))
        joint_accepted = int(run_summary.get("joint_accepted", joint_accepted))
        raw_readiness = run_summary.get("publication_readiness", readiness_counts)
        readiness_counts = (
            raw_readiness if isinstance(raw_readiness, dict) else readiness_counts
        )
        publication_ready_total = int(
            run_summary.get("publication_ready_total", publication_ready_total)
        )
        predictive_ready_total = int(
            run_summary.get("predictive_ready_total", predictive_ready_total)
        )
        rejected_ready_total = int(
            run_summary.get("rejected_model_ready_total", rejected_ready_total)
        )
        raw_success = run_summary.get("publication_success", success_counts)
        success_counts = (
            raw_success if isinstance(raw_success, dict) else success_counts
        )
        benchmark_success_total = int(
            run_summary.get("benchmark_success_total", benchmark_success_total)
        )
        predictive_success_total = int(
            run_summary.get("predictive_success_total", predictive_success_total)
        )
        rejection_success_total = int(
            run_summary.get("rejection_success_total", rejection_success_total)
        )
        summary = (
            f"Curves: {run_summary.get('curves', len(curve_ids))}; "
            f"model fits accepted: {fit_accepted}/{fit_total}; "
            f"PINN accepted: {pinn_accepted}/{pinn_evaluated}; "
            f"joint accepted: {joint_accepted}/{fit_total}; predictions: {len(prediction_files)}"
        )
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "created": _infer_created_from_run_dir(run_dir),
        "status": status,
        "curves": curve_ids,
        "models": model_keys,
        "fit_total": fit_total,
        "fit_accepted": fit_accepted,
        "pinn_total": pinn_total,
        "pinn_evaluated": pinn_evaluated,
        "pinn_accepted": pinn_accepted,
        "joint_accepted": joint_accepted,
        "publication_ready": publication_ready_total,
        "publication_predictive_ready": predictive_ready_total,
        "publication_rejected_ready": rejected_ready_total,
        "benchmark_success": benchmark_success_total,
        "predictive_success": predictive_success_total,
        "rejection_success": rejection_success_total,
        "publication_caveats": int(
            readiness_counts.get("predictive_model_ready_with_caveats", 0)
        )
        + int(readiness_counts.get("publishable_with_caveats", 0)),
        "publication_not_ready": int(
            readiness_counts.get("diagnostic_only_incomplete", 0)
        )
        + int(readiness_counts.get("pinn_not_ready", 0)),
        "device": torch_device.get("resolved") or config.get("device", ""),
        "device_name": torch_device.get("cuda_name", ""),
        "notes": notes,
        "summary": summary,
        "prediction_files": len(prediction_files),
        "has_results": bool(fit_rows and prediction_files),
    }


def _upsert_run_record(output_root: Path, record: Dict[str, Any]) -> None:
    records = _load_run_index(output_root)
    key = (
        str(Path(record.get("run_dir", "")).resolve())
        if record.get("run_dir")
        else str(record.get("run_id", ""))
    )
    merged: List[Dict[str, Any]] = []
    replaced = False
    for item in records:
        item_key = (
            str(Path(item.get("run_dir", "")).resolve())
            if item.get("run_dir")
            else str(item.get("run_id", ""))
        )
        if item_key == key:
            merged.append(record)
            replaced = True
        else:
            merged.append(item)
    if not replaced:
        merged.append(record)
    _save_run_index(output_root, merged)


def _scan_run_records(output_root: Path) -> List[Dict[str, Any]]:
    root = Path(output_root)
    indexed = {
        str(Path(item.get("run_dir", "")).resolve()): item
        for item in _load_run_index(root)
        if item.get("run_dir")
    }
    records: Dict[str, Dict[str, Any]] = {}
    if root.exists():
        for run_dir in sorted(root.glob("journal_run_*")):
            if not run_dir.is_dir():
                continue
            key = str(run_dir.resolve())
            record = _run_record_from_bundle(run_dir)
            if key in indexed:
                record = {**indexed[key], **record}
            records[key] = record
    if root.exists():
        _save_run_index(root, list(records.values()))
    return sorted(
        records.values(), key=lambda item: str(item.get("created", "")), reverse=True
    )


def _remove_run_record(output_root: Path, run_dir: Path) -> None:
    target = str(Path(run_dir).resolve())
    records = [
        item
        for item in _load_run_index(output_root)
        if str(Path(item.get("run_dir", "")).resolve()) != target
    ]
    _save_run_index(output_root, records)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _delete_run_bundle(output_root: Path, run_dir: Path) -> None:
    root = Path(output_root).resolve()
    target = Path(run_dir).resolve()
    if target == root or not _is_relative_to(target, root):
        raise ValueError(f"Refusing to delete run outside output root: {target}")
    if not target.is_dir() or not target.name.startswith("journal_run_"):
        raise ValueError(f"Refusing to delete non-run directory: {target}")
    if (
        not (target / "config.json").exists()
        or not (target / "fit_parameters.csv").exists()
    ):
        raise ValueError(
            f"Refusing to delete directory that does not look like a run bundle: {target}"
        )
    shutil.rmtree(target)
    _remove_run_record(root, target)


def _format_float(value: Any, digits: int = 5) -> str:
    try:
        val = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(val):
        return str(value)
    return f"{val:.{digits}g}"


def _model_title(model: Any) -> str:
    prefix = f"Model {model.number}:"
    return model.label if model.label.startswith(prefix) else f"{prefix} {model.label}"


def _latex_source_html(text: str) -> str:
    return html.escape(text).replace("\\", "&#92;")


def _rendered_equation_html(model_key: str) -> str:
    sigma = "<i>&sigma;</i>"
    sigma_t = "<i>&sigma;</i>(<i>t</i>)"
    sigma0 = "<i>&sigma;</i><sub>0</sub>"
    delta_sigma = "&Delta;<i>&sigma;</i>"
    equations = {
        "paper_model_1": (
            f"{sigma_t} = {sigma0} - <i>d</i><sub>f</sub>{delta_sigma}"
            "[1 - (1 + <i>&gamma;</i><i>t</i>)<sup>-<i>n</i></sup>]"
            f" + <i>h</i>{delta_sigma}[1 - exp(-<i>t</i>/<i>&tau;</i><sub>i</sub>)]"
        ),
        "paper_model_2": (
            f"{sigma_t} = {sigma0} - <i>d</i><sub>f</sub>{delta_sigma}"
            "{1 - [1 + <i>&gamma;</i> ln(1 + <i>t</i>/<i>a</i>)]<sup>-<i>n</i></sup>}"
        ),
        "paper_model_3": (
            f"{sigma_t} = {sigma0} - <i>d</i><sub>f</sub>{delta_sigma}"
            "[1 - ((<i>t</i> + <i>a</i>)/<i>a</i>)<sup>-<i>n</i></sup>]"
        ),
        "paper_model_4": (
            f"{sigma0} - {sigma_t} = <i>&alpha;</i> ln(1 + <i>&beta;</i><i>t</i>)"
        ),
        "paper_model_5": (
            f"{sigma0} - {sigma_t} = <span style='text-decoration:overline'><i>&alpha;</i></span> "
            "ln(1 + <i>&beta;</i><sub>0</sub> exp(<i>&kappa;</i><i>t</i>)<i>t</i>)"
        ),
        "paper_model_6": (
            f"{sigma0} - {sigma_t} = <i>&alpha;</i> ln"
            "{1 + <i>&beta;</i>[((<i>t</i> + <i>a</i>)/<i>a</i>)"
            "<sup>1 - <i>&lambda;</i></sup> - 1]}"
        ),
    }
    return equations.get(model_key, "")


def _equation_detail_html(model_key: str, model: Any) -> str:
    rendered = _rendered_equation_html(model_key)
    latex = _latex_source_html(model.equation_latex or "")
    limitation = html.escape(model.known_limitation or "None")
    source = html.escape(model.source_note)
    return f"""
    <html>
      <body style="font-family: Segoe UI, Arial, sans-serif; color: #202124;">
        <h2 style="margin: 0 0 8px 0;">{html.escape(_model_title(model))}</h2>
        <p style="margin: 0 0 12px 0;"><b>Family:</b> {html.escape(model.family)}</p>
        <p style="margin: 0 0 6px 0;"><b>Rendered equation</b></p>
        <div style="
            font-family: 'Cambria Math', 'Times New Roman', serif;
            font-size: 24pt;
            line-height: 1.45;
            padding: 14px 16px;
            border: 1px solid #d7dbe0;
            background: #ffffff;">
          {rendered}
        </div>
        <p style="margin: 16px 0 6px 0;"><b>LaTeX source</b></p>
        <pre style="
            font-family: Consolas, monospace;
            font-size: 10pt;
            white-space: pre-wrap;
            padding: 10px;
            border: 1px solid #d7dbe0;
            background: #f7f8fa;">{latex}</pre>
        <p style="margin-top: 14px;"><b>Source note:</b> {source}</p>
        <p><b>Known limitation:</b> {limitation}</p>
        <p style="color:#5f6368;">Implementation note: fitted scale parameters use the observed stress drop
        &Delta;&sigma; where applicable; see the parameter table for fitted bounds and scaling.</p>
      </body>
    </html>
    """


def _qt_modules() -> Dict[str, Any]:
    try:
        from PyQt5.QtCore import (QObject, QPointF, QRectF, QSizeF, Qt,
                                  QThread, QTimer)
        from PyQt5.QtCore import pyqtSignal as Signal
        from PyQt5.QtGui import (QColor, QFont, QImage, QPainter, QPdfWriter,
                                 QPen, QPolygonF)

        try:
            from PyQt5.QtSvg import QSvgRenderer
        except Exception:
            QSvgRenderer = None  # type: ignore[assignment]
        from PyQt5.QtWidgets import (QAbstractItemView, QAction, QApplication,
                                     QCheckBox, QComboBox, QFileDialog, QFrame,
                                     QGridLayout, QGroupBox, QHBoxLayout,
                                     QHeaderView, QLabel, QLineEdit,
                                     QListWidget, QListWidgetItem, QMainWindow,
                                     QMessageBox, QProgressBar, QPushButton,
                                     QScrollArea, QSizePolicy, QSplitter,
                                     QStackedWidget, QStatusBar, QStyleFactory,
                                     QTableWidget, QTableWidgetItem,
                                     QTabWidget, QTextEdit, QVBoxLayout,
                                     QWidget)

        return locals()
    except Exception:
        try:
            from PySide6.QtCore import (QObject, QPointF, QRectF, QSizeF, Qt,
                                        QThread, QTimer, Signal)
            from PySide6.QtGui import (QAction, QColor, QFont, QImage,
                                       QPainter, QPdfWriter, QPen, QPolygonF)

            try:
                from PySide6.QtSvg import QSvgRenderer
            except Exception:
                QSvgRenderer = None  # type: ignore[assignment]
            from PySide6.QtWidgets import (QAbstractItemView, QApplication,
                                           QCheckBox, QComboBox, QFileDialog,
                                           QFrame, QGridLayout, QGroupBox,
                                           QHBoxLayout, QHeaderView, QLabel,
                                           QLineEdit, QListWidget,
                                           QListWidgetItem, QMainWindow,
                                           QMessageBox, QProgressBar,
                                           QPushButton, QScrollArea,
                                           QSizePolicy, QSplitter,
                                           QStackedWidget, QStatusBar,
                                           QStyleFactory, QTableWidget,
                                           QTableWidgetItem, QTabWidget,
                                           QTextEdit, QVBoxLayout, QWidget)

            return locals()
        except Exception as exc:
            raise RuntimeError("Qt GUI requires PySide6 or PyQt5.") from exc


def launch_gui(initial: Optional[PipelineConfig] = None) -> None:
    qt = _qt_modules()
    QAction = qt["QAction"]
    QApplication = qt["QApplication"]
    QAbstractItemView = qt["QAbstractItemView"]
    QCheckBox = qt["QCheckBox"]
    QComboBox = qt["QComboBox"]
    QFileDialog = qt["QFileDialog"]
    QFrame = qt["QFrame"]
    QGridLayout = qt["QGridLayout"]
    QGroupBox = qt["QGroupBox"]
    QHBoxLayout = qt["QHBoxLayout"]
    QHeaderView = qt["QHeaderView"]
    QLabel = qt["QLabel"]
    QLineEdit = qt["QLineEdit"]
    QMainWindow = qt["QMainWindow"]
    QMessageBox = qt["QMessageBox"]
    QObject = qt["QObject"]
    QPointF = qt["QPointF"]
    QRectF = qt["QRectF"]
    QSizeF = qt["QSizeF"]
    QThread = qt["QThread"]
    QTimer = qt["QTimer"]
    Qt = qt["Qt"]
    QColor = qt["QColor"]
    QFont = qt["QFont"]
    QImage = qt["QImage"]
    QPainter = qt["QPainter"]
    QPdfWriter = qt["QPdfWriter"]
    QPen = qt["QPen"]
    QPolygonF = qt["QPolygonF"]
    QSvgRenderer = qt["QSvgRenderer"]
    QProgressBar = qt["QProgressBar"]
    QPushButton = qt["QPushButton"]
    QScrollArea = qt["QScrollArea"]
    QSizePolicy = qt["QSizePolicy"]
    QSplitter = qt["QSplitter"]
    QStatusBar = qt["QStatusBar"]
    QStyleFactory = qt["QStyleFactory"]
    QListWidget = qt["QListWidget"]
    QListWidgetItem = qt["QListWidgetItem"]
    QStackedWidget = qt["QStackedWidget"]
    QTableWidget = qt["QTableWidget"]
    QTableWidgetItem = qt["QTableWidgetItem"]
    QTabWidget = qt["QTabWidget"]
    QTextEdit = qt["QTextEdit"]
    QVBoxLayout = qt["QVBoxLayout"]
    QWidget = qt["QWidget"]
    Signal = qt["Signal"]

    align_center = (
        Qt.AlignmentFlag.AlignCenter if hasattr(Qt, "AlignmentFlag") else Qt.AlignCenter
    )
    align_left = (
        Qt.AlignmentFlag.AlignLeft if hasattr(Qt, "AlignmentFlag") else Qt.AlignLeft
    )
    align_right = (
        Qt.AlignmentFlag.AlignRight if hasattr(Qt, "AlignmentFlag") else Qt.AlignRight
    )
    align_vcenter = (
        Qt.AlignmentFlag.AlignVCenter
        if hasattr(Qt, "AlignmentFlag")
        else Qt.AlignVCenter
    )
    dash_line = Qt.PenStyle.DashLine if hasattr(Qt, "PenStyle") else Qt.DashLine
    solid_line = Qt.PenStyle.SolidLine if hasattr(Qt, "PenStyle") else Qt.SolidLine
    horizontal_orientation = (
        Qt.Orientation.Horizontal if hasattr(Qt, "Orientation") else Qt.Horizontal
    )
    vertical_orientation = (
        Qt.Orientation.Vertical if hasattr(Qt, "Orientation") else Qt.Vertical
    )
    no_edit = (
        QAbstractItemView.EditTrigger.NoEditTriggers
        if hasattr(QAbstractItemView, "EditTrigger")
        else QAbstractItemView.NoEditTriggers
    )
    select_rows = (
        QAbstractItemView.SelectionBehavior.SelectRows
        if hasattr(QAbstractItemView, "SelectionBehavior")
        else QAbstractItemView.SelectRows
    )
    single_select = (
        QAbstractItemView.SelectionMode.SingleSelection
        if hasattr(QAbstractItemView, "SelectionMode")
        else QAbstractItemView.SingleSelection
    )
    stretch_mode = (
        QHeaderView.ResizeMode.Stretch
        if hasattr(QHeaderView, "ResizeMode")
        else QHeaderView.Stretch
    )
    resize_to_contents = (
        QHeaderView.ResizeMode.ResizeToContents
        if hasattr(QHeaderView, "ResizeMode")
        else QHeaderView.ResizeToContents
    )
    expanding = (
        QSizePolicy.Policy.Expanding
        if hasattr(QSizePolicy, "Policy")
        else QSizePolicy.Expanding
    )
    preferred = (
        QSizePolicy.Policy.Preferred
        if hasattr(QSizePolicy, "Policy")
        else QSizePolicy.Preferred
    )

    class UserCancelled(RuntimeError):
        pass

    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_qtagg import \
            FigureCanvasQTAgg as FigureCanvas
        from matplotlib.backends.backend_qtagg import \
            NavigationToolbar2QT as NavigationToolbar
        from matplotlib.figure import Figure

        mpl.rcParams.update(
            {
                "text.color": "#d4d4d4",
                "axes.labelcolor": "#d4d4d4",
                "axes.edgecolor": "#3e3e42",
                "xtick.color": "#8b949e",
                "ytick.color": "#8b949e",
                "figure.facecolor": "#1e1e1e",
                "axes.facecolor": "#1e1e1e",
                "grid.color": "#2d2d30",
                "legend.facecolor": "#252526",
                "legend.edgecolor": "#3e3e42",
            }
        )
    except ImportError:
        FigureCanvas = None
        NavigationToolbar = None
        Figure = None

    class LinePlotWidget(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.title = ""
            self.x_label = "x"
            self.y_label = "y"
            self.series: List[Dict[str, Any]] = []
            self.setMinimumHeight(280)
            self.setSizePolicy(expanding, expanding)

            self.layout = QVBoxLayout(self)
            self.layout.setContentsMargins(0, 0, 0, 0)

            if FigureCanvas is not None:
                self.figure = Figure()
                self.canvas = FigureCanvas(self.figure)
                self.toolbar = NavigationToolbar(self.canvas, self)
                self.toolbar.setObjectName("MatplotlibToolbar")

                self.layout.addWidget(self.toolbar)
                self.layout.addWidget(self.canvas)
                self.ax = self.figure.add_subplot(111)
            else:
                self.layout.addWidget(QLabel("Matplotlib required for plotting"))
                self.ax = None

        def set_plot(
            self,
            title: str,
            x_label: str,
            y_label: str,
            series: Sequence[Dict[str, Any]],
        ) -> None:
            self.title = title
            self.x_label = x_label
            self.y_label = y_label
            self.series = list(series)
            self.update_plot()

        def export_rows(self) -> List[List[Any]]:
            rows: List[List[Any]] = []
            for item in self.series:
                label = str(item.get("label", "series"))
                x = np.asarray(item.get("x", []), dtype=float)
                y = np.asarray(item.get("y", []), dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                for x_val, y_val in zip(x[mask], y[mask]):
                    rows.append(
                        [
                            label,
                            _format_float(float(x_val), 12),
                            _format_float(float(y_val), 12),
                        ]
                    )
            return rows

        def update_plot(self) -> None:
            if self.ax is None:
                return

            self.ax.clear()
            self.ax.set_title(self.title)
            self.ax.set_xlabel(self.x_label)
            self.ax.set_ylabel(self.y_label)
            self.ax.grid(True, linestyle="--", alpha=0.5)

            valid = []
            for item in self.series:
                x = np.asarray(item.get("x", []), dtype=float)
                y = np.asarray(item.get("y", []), dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                if np.any(mask):
                    valid.append((item, x[mask], y[mask]))

            if not valid:
                self.ax.text(
                    0.5,
                    0.5,
                    "No result data available",
                    ha="center",
                    va="center",
                    transform=self.ax.transAxes,
                )
            else:
                for item, x_values, y_values in valid:
                    color = str(item.get("color", "#1f77b4"))
                    linewidth = float(item.get("width", 2.0))
                    linestyle = "--" if item.get("dash") else "-"
                    label = str(item.get("label", ""))

                    if len(x_values) > 1:
                        self.ax.plot(
                            x_values,
                            y_values,
                            color=color,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            label=label,
                        )
                    else:
                        self.ax.plot(
                            x_values, y_values, marker="o", color=color, label=label
                        )

                    if item.get("points"):
                        step = max(1, len(x_values) // 120)
                        self.ax.scatter(
                            x_values[::step], y_values[::step], color=color, s=10
                        )

                if len(valid) > 1:
                    self.ax.legend(loc="best", framealpha=0.7)

            self.figure.tight_layout()
            self.canvas.draw()

    class CurveCheckRow(QWidget):
        def __init__(self, curve: Any, checked: bool) -> None:
            super().__init__()
            self.setObjectName("CurveCheckRow")
            self.check = QCheckBox(str(curve.curve_id))
            self.check.setObjectName("CurveCheck")
            self.toggled = self.check.toggled

            layout = QGridLayout(self)
            layout.setContentsMargins(10, 5, 10, 5)
            layout.setHorizontalSpacing(12)
            layout.setVerticalSpacing(2)

            values = [
                ("curve", str(curve.curve_id), 80, align_left | align_vcenter),
                ("condition", str(curve.condition), 60, align_center),
                (
                    "strain",
                    f"strain {curve.strain_level:.4g}",
                    80,
                    align_right | align_vcenter,
                ),
                (
                    "points",
                    f"{int(curve.time_s.size)} pts",
                    75,
                    align_right | align_vcenter,
                ),
                (
                    "drop",
                    f"drop {curve.observed_drop:.5g} MPa",
                    130,
                    align_right | align_vcenter,
                ),
            ]
            self.check.setMinimumWidth(values[0][2])
            self.check.setMaximumWidth(values[0][2] + 26)
            self.check.setChecked(checked)
            layout.addWidget(self.check, 0, 0)
            for col, (name, value, fixed_width, alignment) in enumerate(
                values[1:], start=1
            ):
                label = QLabel(value)
                label.setObjectName("CurveCell")
                label.setProperty("curveRole", name)
                label.setMinimumWidth(fixed_width)
                label.setMaximumWidth(fixed_width)
                label.setAlignment(alignment)
                label.setToolTip(value)
                layout.addWidget(label, 0, col)
            for col, (_name, _value, fixed_width, _alignment) in enumerate(values):
                layout.setColumnMinimumWidth(col, fixed_width)
            layout.setColumnStretch(len(values), 1)
            self.setMinimumHeight(38)
            self.setMinimumWidth(sum(width for _, _, width, _ in values) + 120)

        def isChecked(self) -> bool:
            return bool(self.check.isChecked())

        def setChecked(self, value: bool) -> None:
            self.check.setChecked(value)

    class SvgPreviewWidget(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.svg_text = ""
            self.setMinimumHeight(380)
            self.setSizePolicy(expanding, expanding)

        def set_svg(self, svg_text: str) -> None:
            self.svg_text = svg_text or ""
            self.update()

        def paintEvent(self, _event: Any) -> None:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#ffffff"))
            if not self.svg_text.strip():
                painter.setPen(QPen(QColor("#666666"), 1))
                painter.drawText(
                    self.rect(), align_center, "Render a publication figure preview"
                )
                return
            if QSvgRenderer is None:
                painter.setPen(QPen(QColor("#666666"), 1))
                painter.drawText(
                    self.rect(),
                    align_center,
                    "Qt SVG preview support is unavailable on this installation",
                )
                return
            try:
                renderer = QSvgRenderer(bytearray(self.svg_text, "utf-8"))
                if renderer.isValid():
                    margin = 12.0
                    renderer.render(
                        painter,
                        QRectF(
                            margin,
                            margin,
                            max(10.0, self.width() - 2 * margin),
                            max(10.0, self.height() - 2 * margin),
                        ),
                    )
                else:
                    painter.setPen(QPen(QColor("#b00020"), 1))
                    painter.drawText(
                        self.rect(),
                        align_center,
                        "SVG preview renderer could not parse the generated figure",
                    )
            except Exception as exc:
                painter.setPen(QPen(QColor("#b00020"), 1))
                painter.drawText(
                    self.rect(), align_center, f"SVG preview unavailable: {exc}"
                )

    class PipelineWorker(QObject):
        log = Signal(str)
        done = Signal(object)
        error = Signal(str)
        cancelled = Signal()
        finished = Signal()

        def __init__(self, config: PipelineConfig):
            super().__init__()
            self.config = config
            self._cancel_requested = False

        def request_cancel(self) -> None:
            self._cancel_requested = True

        def _progress(self, message: str) -> None:
            if self._cancel_requested:
                raise UserCancelled("Run cancelled by user.")
            self.log.emit(message)

        def run(self) -> None:
            try:
                result = run_publication_pipeline(self.config, progress=self._progress)
                if self._cancel_requested:
                    raise UserCancelled("Run cancelled by user.")
                self.done.emit(result)
            except UserCancelled:
                self.cancelled.emit()
            except Exception as exc:
                self.error.emit(str(exc))
            finally:
                self.finished.emit()

    config0 = initial or PipelineConfig()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    window = QMainWindow()
    window.setWindowTitle("Stress-Relaxation PINN Studio")
    window.resize(1280, 800)
    try:
        style_path = Path(__file__).parent / "style.qss"
        if style_path.exists():
            app.setStyleSheet(style_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Failed to load stylesheet: {e}")

    state: Dict[str, Any] = {
        "curves": [],
        "result": None,
        "thread": None,
        "worker": None,
        "run_dir": "",
        "start_time": None,
        "history_counter": 0,
        "bundle_predictions": {},
        "archive_records": [],
    }
    curve_checks: Dict[str, Any] = {}
    model_checks: Dict[str, Any] = {}

    central = QWidget()
    window.setCentralWidget(central)
    shell_layout = QVBoxLayout(central)
    shell_layout.setContentsMargins(14, 12, 14, 12)
    shell_layout.setSpacing(12)
    main_scroll = QScrollArea()
    main_scroll.setWidgetResizable(True)
    main_scroll.setFrameShape(
        QFrame.Shape.NoFrame if hasattr(QFrame, "Shape") else QFrame.NoFrame
    )
    main_page = QWidget()
    main_page.setMinimumSize(1024, 768)
    main_scroll.setWidget(main_page)
    shell_layout.addWidget(main_scroll, stretch=1)
    root_layout = QVBoxLayout(main_page)
    root_layout.setContentsMargins(2, 2, 2, 2)
    root_layout.setSpacing(12)

    hero = QFrame()
    hero.setObjectName("HeroPanel")
    hero_layout = QHBoxLayout(hero)
    hero_layout.setContentsMargins(20, 14, 20, 14)
    hero_layout.setSpacing(12)
    hero_text = QVBoxLayout()
    hero_text.setSpacing(3)
    hero_kicker = QLabel("HYBRID MATERIALS INTELLIGENCE")
    hero_kicker.setObjectName("HeroKicker")
    hero_title = QLabel("Stress-Relaxation PINN Studio")
    hero_title.setObjectName("HeroTitle")
    hero_subtitle = QLabel(
        "Journal-grade stress-relaxation fitting, hybrid PINN validation, and publication figure export"
    )
    hero_subtitle.setObjectName("HeroSubtitle")
    hero_text.addWidget(hero_kicker)
    hero_text.addWidget(hero_title)
    hero_text.addWidget(hero_subtitle)
    hero_layout.addLayout(hero_text, stretch=1)
    device_pill = QLabel("Device: auto")
    device_pill.setObjectName("Pill")
    run_pill = QLabel("Ready")
    run_pill.setObjectName("Pill")
    align_vc = (
        Qt.AlignmentFlag.AlignVCenter
        if hasattr(Qt, "AlignmentFlag")
        else Qt.AlignVCenter
    )
    hero_layout.addWidget(device_pill, alignment=align_vc)
    hero_layout.addWidget(run_pill, alignment=align_vc)
    root_layout.addWidget(hero)

    metric_labels: Dict[str, Any] = {}

    def make_metric_card(label: str, value: str, hint: str, color: str) -> Any:
        card = QFrame()
        card.setObjectName("MetricCard")
        card.setMinimumHeight(96)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(15, 11, 15, 12)
        card_layout.setSpacing(4)
        accent = QLabel("")
        accent.setObjectName("AccentStrip")
        accent.setStyleSheet(f"background: {color};")
        label_widget = QLabel(label.upper())
        label_widget.setObjectName("MetricLabel")
        value_widget = QLabel(value)
        value_widget.setObjectName("MetricValue")
        hint_widget = QLabel(hint)
        hint_widget.setObjectName("MetricHint")
        hint_widget.setWordWrap(True)
        card_layout.addWidget(accent)
        card_layout.addWidget(label_widget)
        card_layout.addWidget(value_widget)
        card_layout.addWidget(hint_widget)
        metric_labels[label] = value_widget
        return card

    metric_row = QHBoxLayout()
    metric_row.setSpacing(10)
    for card in (
        make_metric_card("Dataset", "Auto", "Workbook source ready", "#1f8a70"),
        make_metric_card("Curves", "0", "Sheet4 curves loaded", "#2a7de1"),
        make_metric_card(
            "Models",
            str(len(config0.model_keys)),
            "Selected analytical models",
            "#8a63d2",
        ),
        make_metric_card("Run", "None", "No bundle loaded yet", "#d9822b"),
        make_metric_card("Readiness", "--", "Publication acceptance status", "#c05299"),
    ):
        metric_row.addWidget(card, stretch=1)
    root_layout.addLayout(metric_row)

    stage_row = QHBoxLayout()
    stage_row.setSpacing(8)
    stage_pills = []
    for idx, label in enumerate(
        ("Configure", "Curves", "Models", "Train", "Review", "Publish")
    ):
        pill = QLabel(label)
        pill.setObjectName("StagePill")
        pill.setProperty("active", idx == 0)
        pill.setAlignment(align_center)
        pill.setMinimumHeight(36)
        stage_pills.append(pill)
        stage_row.addWidget(pill)
    root_layout.addLayout(stage_row)

    # Modern Master-Detail Layout
    main_split = QSplitter(horizontal_orientation)
    main_split.setHandleWidth(0)

    sidebar = QListWidget()
    sidebar.setObjectName("Sidebar")
    sidebar.setFixedWidth(240)

    # Optional: we remove focus so it doesn't show a dotted outline
    sidebar.setFocusPolicy(
        Qt.FocusPolicy.NoFocus if hasattr(Qt, "FocusPolicy") else Qt.NoFocus
    )

    stacked_widget = QStackedWidget()
    main_split.addWidget(sidebar)
    main_split.addWidget(stacked_widget)
    main_split.setSizes([240, 1000])

    root_layout.addWidget(main_split, stretch=1)

    parameter_tab = QWidget()
    equations_tab = QWidget()
    data_tab = QWidget()
    plugin_tab = QWidget()
    monitor_tab = QWidget()
    archive_tab = QWidget()
    results_tab = QWidget()
    publication_figures_tab = QWidget()

    tabs_data = [
        (parameter_tab, "01 Parameters", "⚙️  Parameters"),
        (equations_tab, "02 Equations", "🧮  Equations"),
        (data_tab, "03 Data && Notes", "📊  Data & Notes"),
        (plugin_tab, "04 Plugin Catalog", "🔌  Plugin Catalog"),
        (monitor_tab, "05 Monitor", "🖥️  Monitor"),
        (archive_tab, "06 Run Archive", "📁  Run Archive"),
        (results_tab, "07 Results", "📈  Results"),
        (publication_figures_tab, "08 Figures", "🖼️  Figures"),
    ]

    for widget, old_name, display_name in tabs_data:
        item = QListWidgetItem(display_name)
        sidebar.addItem(item)
        stacked_widget.addWidget(widget)

    sidebar.currentRowChanged.connect(stacked_widget.setCurrentIndex)
    sidebar.setCurrentRow(0)

    class FakeTabs:
        def __init__(self):
            self.currentChanged = sidebar.currentRowChanged

        def setTabToolTip(self, index, tip):
            sidebar.item(index).setToolTip(tip)

        def currentWidget(self):
            return stacked_widget.currentWidget()

        def setCurrentWidget(self, widget):
            idx = stacked_widget.indexOf(widget)
            if idx >= 0:
                sidebar.setCurrentRow(idx)

    tabs = FakeTabs()
    for index, tip in enumerate(
        (
            "Configure workbook, output root, training controls, and model selection.",
            "Review model equations, parameter bounds, and known limitations.",
            "Load Sheet4 curves, inspect notes, and preview raw data rows.",
            "Inspect the relaxation plugin model catalog.",
            "Watch training progress, logs, and run history.",
            "Load, open, or delete stored run bundles.",
            "Review model fits, PINN metrics, predictions, and diagnostics.",
            "Render and export publication-ready figures.",
        )
    ):
        tabs.setTabToolTip(index, tip)

    command_bar = QFrame()
    command_bar.setObjectName("CommandBar")
    action_bar = QHBoxLayout(command_bar)
    action_bar.setContentsMargins(14, 10, 14, 10)
    action_bar.setSpacing(8)
    run_button = QPushButton("Run Publication Pipeline")
    cancel_button = QPushButton("Cancel Run")
    open_run_button = QPushButton("Open Run Folder")
    close_button = QPushButton("Close")
    run_button.setObjectName("PrimaryButton")
    cancel_button.setObjectName("DangerButton")
    cancel_button.setEnabled(False)
    open_run_button.setEnabled(False)
    action_bar.addStretch(1)
    action_bar.addWidget(run_button)
    action_bar.addWidget(cancel_button)
    action_bar.addWidget(open_run_button)
    action_bar.addWidget(close_button)
    shell_layout.addWidget(command_bar)

    status = QStatusBar()
    status_summary = QLabel("Idle")
    elapsed_label = QLabel("Elapsed: 00:00")
    clock_label = QLabel(datetime.now().strftime("%H:%M:%S"))
    status.addWidget(status_summary, 1)
    status.addPermanentWidget(elapsed_label)
    status.addPermanentWidget(clock_label)
    # window.setStatusBar(status)

    # Parameters tab
    parameter_layout = QHBoxLayout(parameter_tab)
    parameter_layout.setContentsMargins(10, 10, 10, 10)
    parameter_split = QSplitter(horizontal_orientation)
    parameter_layout.addWidget(parameter_split)

    left_param = QWidget()
    left_param_layout = QVBoxLayout(left_param)
    left_param_layout.setContentsMargins(0, 0, 8, 0)
    left_param_layout.setSpacing(12)
    parameter_split.addWidget(left_param)

    input_group = QGroupBox("Dataset Source")
    input_layout = QGridLayout(input_group)
    input_layout.setHorizontalSpacing(10)
    input_layout.setVerticalSpacing(10)
    workbook_edit = QLineEdit(str(config0.workbook_path))
    output_edit = QLineEdit(str(config0.output_root))
    workbook_browse = QPushButton("Browse")
    output_browse = QPushButton("Browse")
    load_button = QPushButton("Refresh Dataset")
    workbook_label = QLabel("Workbook")
    workbook_label.setObjectName("FormLabel")
    output_label = QLabel("Output root")
    output_label.setObjectName("FormLabel")
    workbook_label.setAlignment(align_right | align_vcenter)
    output_label.setAlignment(align_right | align_vcenter)
    input_layout.addWidget(workbook_label, 0, 0)
    input_layout.addWidget(workbook_edit, 0, 1)
    input_layout.addWidget(workbook_browse, 0, 2)
    input_layout.addWidget(output_label, 1, 0)
    input_layout.addWidget(output_edit, 1, 1)
    input_layout.addWidget(output_browse, 1, 2)
    input_layout.addWidget(load_button, 2, 2)
    input_layout.setColumnStretch(1, 1)
    left_param_layout.addWidget(input_group)

    dataset_intel_group = QGroupBox("Dataset Intelligence")
    dataset_intel_layout = QGridLayout(dataset_intel_group)
    dataset_intel_layout.setHorizontalSpacing(12)
    dataset_intel_layout.setVerticalSpacing(7)
    dataset_insights: Dict[str, Any] = {}

    def add_insight(
        row: int, col: int, key: str, label: str, value: str = "--"
    ) -> None:
        badge = QFrame()
        badge.setObjectName("StatBadge")
        badge_layout = QVBoxLayout(badge)
        badge_layout.setContentsMargins(12, 10, 12, 10)
        badge_layout.setSpacing(2)

        label_widget = QLabel(label.upper())
        label_widget.setObjectName("StatTitle")
        value_widget = QLabel(value)
        value_widget.setObjectName("StatValue")
        
        badge_layout.addWidget(label_widget)
        badge_layout.addWidget(value_widget)

        dataset_insights[key] = value_widget
        dataset_intel_layout.addWidget(badge, row, col)
        dataset_intel_layout.setColumnStretch(col, 1)

    add_insight(0, 0, "conditions", "Conditions")
    add_insight(0, 1, "points", "Total points")
    add_insight(0, 2, "drop", "Drop range")
    add_insight(1, 0, "strain", "Strain levels")
    add_insight(1, 1, "duration", "Duration range")
    add_insight(1, 2, "recommendation", "Suggested run")
    left_param_layout.addWidget(dataset_intel_group)

    training_group = QGroupBox("Solver Controls")
    training_layout = QGridLayout(training_group)
    training_layout.setHorizontalSpacing(10)
    training_layout.setVerticalSpacing(10)
    seed_edit = QLineEdit(str(config0.seed))
    device_edit = QComboBox()
    device_edit.setEditable(True)
    device_options = ["auto", "cpu"]
    if torch.cuda.is_available():
        device_options.extend(f"cuda:{idx}" for idx in range(torch.cuda.device_count()))
        device_options.append("cuda")
    device_edit.addItems(device_options)
    device_edit.setCurrentText(config0.device or "auto")
    max_fit_points_edit = QLineEdit(str(config0.max_fit_points))
    fit_starts_edit = QLineEdit(str(config0.fit_starts))
    fit_adam_edit = QLineEdit(str(config0.fit_adam_steps))
    fit_lbfgs_edit = QLineEdit(str(config0.fit_lbfgs_iter))
    pinn_points_edit = QLineEdit(str(config0.pinn_points_per_fit))
    pinn_adam_edit = QLineEdit(str(config0.pinn_adam_steps))
    pinn_lbfgs_edit = QLineEdit(str(config0.pinn_lbfgs_iter))
    pinn_finetune_edit = QLineEdit(str(config0.pinn_residual_finetune_steps))
    skip_pinn_check = QCheckBox("Skip PINN")
    strict_env_check = QCheckBox("Strict optional environment check")
    skip_pinn_check.setChecked(config0.skip_pinn)
    strict_env_check.setChecked(config0.strict_optional_environment)
    solver_preset_combo = QComboBox()
    solver_preset_combo.addItems(
        ["Balanced research", "Fast preview", "Publication grade"]
    )
    training_fields = [
        ("Run profile", solver_preset_combo),
        ("Seed", seed_edit),
        ("Device", device_edit),
        ("Max fit points", max_fit_points_edit),
        ("Fit starts", fit_starts_edit),
        ("Fit Adam", fit_adam_edit),
        ("Fit L-BFGS", fit_lbfgs_edit),
        ("PINN points/fit", pinn_points_edit),
        ("PINN Adam", pinn_adam_edit),
        ("PINN L-BFGS", pinn_lbfgs_edit),
        ("PINN residual tune", pinn_finetune_edit),
    ]
    for idx, (label, widget) in enumerate(training_fields):
        row = idx // 3
        col = (idx % 3) * 2
        label_widget = QLabel(label)
        label_widget.setObjectName("FormLabel")
        label_widget.setAlignment(align_right | align_vcenter)
        training_layout.addWidget(label_widget, row, col)
        training_layout.addWidget(widget, row, col + 1)
    training_layout.addWidget(skip_pinn_check, 4, 0, 1, 2)
    training_layout.addWidget(strict_env_check, 4, 2, 1, 4)
    left_param_layout.addWidget(training_group)

    models_group = QGroupBox("Auto-Selected Models")
    models_layout = QGridLayout(models_group)
    models_layout.setHorizontalSpacing(12)
    models_layout.setVerticalSpacing(7)
    checkbox_container = QWidget()
    checkbox_container.setObjectName("TransparentWidget")
    checkbox_layout = QVBoxLayout(checkbox_container)
    checkbox_layout.setContentsMargins(0, 0, 0, 0)
    checkbox_layout.setSpacing(7)
    
    for key in MODEL_KEYS:
        model = SIX_MODELS[key]
        check = QCheckBox(model.label)
        check.setObjectName("ModelCheck")
        check.setChecked(key in config0.model_keys)
        model_checks[key] = check
        checkbox_layout.addWidget(check)
        
    models_layout.addWidget(checkbox_container, 0, 0, 1, 2, align_center)
    
    model_select_all = QPushButton("Select All Models")
    model_clear = QPushButton("Clear Models")
    model_power_law = QPushButton("Power Law Family")
    model_log = QPushButton("Log Family")
    models_layout.addWidget(model_select_all, 1, 0)
    models_layout.addWidget(model_clear, 1, 1)
    models_layout.addWidget(model_power_law, 2, 0)
    models_layout.addWidget(model_log, 2, 1)
    left_param_layout.addWidget(models_group)
    left_param_layout.addStretch(1)

    right_param = QWidget()
    right_param_layout = QVBoxLayout(right_param)
    right_param_layout.setContentsMargins(8, 0, 0, 0)
    right_param_layout.setSpacing(12)
    parameter_split.addWidget(right_param)

    curves_group = QGroupBox("Auto-Fetched Curves")
    curves_layout = QVBoxLayout(curves_group)
    curves_layout.setSpacing(10)
    preview_row = QHBoxLayout()
    preview_curve_combo = QComboBox()
    preview_curve_combo.setMinimumWidth(170)
    preview_row.addWidget(QLabel("Preview curve"))
    preview_row.addWidget(preview_curve_combo)
    preview_row.addStretch(1)
    curves_layout.addLayout(preview_row)
    curve_preview_plot = LinePlotWidget()
    curve_preview_plot.setMinimumHeight(260)
    curves_layout.addWidget(curve_preview_plot)
    curve_filter_row = QHBoxLayout()
    curve_filter_edit = QLineEdit("")
    curve_filter_edit.setObjectName("SearchField")
    curve_filter_edit.setPlaceholderText(
        "Filter curves by ID, condition, strain, or point count"
    )
    curve_selection_label = QLabel("0 selected")
    curve_selection_label.setObjectName("SelectionBadge")
    curve_filter_row.addWidget(curve_filter_edit, stretch=1)
    curve_filter_row.addWidget(curve_selection_label)
    curves_layout.addLayout(curve_filter_row)
    curve_button_row = QHBoxLayout()
    curve_button_row.setSpacing(8)
    curve_select_all = QPushButton("Select All Curves")
    curve_clear = QPushButton("Clear Curves")
    curve_st = QPushButton("ST")
    curve_ua = QPushButton("UA")
    curve_pa = QPushButton("PA")
    curve_oa = QPushButton("OA")
    curve_button_row.addWidget(curve_select_all)
    curve_button_row.addWidget(curve_clear)
    for button in (curve_st, curve_ua, curve_pa, curve_oa):
        curve_button_row.addWidget(button)
    curve_button_row.addStretch(1)
    curves_layout.addLayout(curve_button_row)
    curve_scroll = QScrollArea()
    curve_scroll.setWidgetResizable(True)
    curve_scroll.setMinimumHeight(220)
    curve_box = QWidget()
    curve_box_layout = QVBoxLayout(curve_box)
    curve_box_layout.setContentsMargins(2, 2, 2, 2)
    curve_box_layout.setSpacing(6)
    curve_box_layout.addStretch(1)
    curve_scroll.setWidget(curve_box)
    curves_layout.addWidget(curve_scroll, stretch=1)
    right_param_layout.addWidget(curves_group)

    parameter_split.setSizes([760, 620])

    # Equations tab
    equations_layout = QVBoxLayout(equations_tab)
    equation_split = QSplitter(vertical_orientation)
    equations_layout.addWidget(equation_split)
    equations_top = QWidget()
    equations_top_layout = QVBoxLayout(equations_top)
    equation_table = QTableWidget()
    equation_table.setEditTriggers(no_edit)
    equation_table.setSelectionBehavior(select_rows)
    equation_table.setSelectionMode(single_select)
    equations_top_layout.addWidget(equation_table)
    equation_split.addWidget(equations_top)
    equations_bottom = QWidget()
    equations_bottom_layout = QHBoxLayout(equations_bottom)
    equation_detail = QTextEdit()
    equation_detail.setReadOnly(True)
    param_table = QTableWidget()
    param_table.setEditTriggers(no_edit)
    equations_bottom_layout.addWidget(equation_detail, stretch=2)
    equations_bottom_layout.addWidget(param_table, stretch=1)
    equation_split.addWidget(equations_bottom)
    equation_split.setSizes([330, 420])

    # Data and notes tab
    data_layout = QVBoxLayout(data_tab)
    data_layout.setContentsMargins(10, 10, 10, 10)
    data_layout.setSpacing(10)
    notes_group = QGroupBox("Run Notes")
    notes_layout = QVBoxLayout(notes_group)
    notes_text = QTextEdit()
    notes_text.setPlainText(config0.run_notes)
    notes_text.setMaximumHeight(115)
    notes_layout.addWidget(notes_text)
    data_layout.addWidget(notes_group)
    data_split = QSplitter(vertical_orientation)
    data_layout.addWidget(data_split, stretch=1)
    stats_widget = QWidget()
    stats_layout = QVBoxLayout(stats_widget)
    stats_layout.setContentsMargins(0, 0, 0, 0)
    stats_layout.setSpacing(8)
    stats_header = QHBoxLayout()
    stats_status = QLabel("No workbook loaded")
    refresh_preview_button = QPushButton("Refresh Preview")
    stats_header.addWidget(stats_status)
    stats_header.addStretch(1)
    stats_header.addWidget(refresh_preview_button)
    stats_layout.addLayout(stats_header)
    curve_stats_table = QTableWidget()
    curve_stats_table.setEditTriggers(no_edit)
    curve_stats_table.setSelectionBehavior(select_rows)
    stats_layout.addWidget(curve_stats_table)
    data_split.addWidget(stats_widget)
    sample_widget = QWidget()
    sample_layout = QVBoxLayout(sample_widget)
    sample_layout.setContentsMargins(0, 0, 0, 0)
    sample_layout.setSpacing(8)
    sample_controls = QHBoxLayout()
    sample_curve_combo = QComboBox()
    sample_controls.addWidget(QLabel("Curve"))
    sample_controls.addWidget(sample_curve_combo)
    sample_controls.addStretch(1)
    sample_layout.addLayout(sample_controls)
    sample_table = QTableWidget()
    sample_table.setEditTriggers(no_edit)
    sample_layout.addWidget(sample_table)
    data_split.addWidget(sample_widget)
    data_split.setSizes([340, 360])

    # Plugin catalog tab
    plugin_layout = QHBoxLayout(plugin_tab)
    plugin_layout.setContentsMargins(10, 10, 10, 10)
    plugin_layout.setSpacing(10)
    plugin_table = QTableWidget()
    plugin_table.setEditTriggers(no_edit)
    plugin_table.setSelectionBehavior(select_rows)
    plugin_table.setSelectionMode(single_select)
    plugin_detail = QTextEdit()
    plugin_detail.setReadOnly(True)
    plugin_layout.addWidget(plugin_table, stretch=3)
    plugin_layout.addWidget(plugin_detail, stretch=2)

    # Monitoring tab
    monitor_layout = QVBoxLayout(monitor_tab)
    monitor_layout.setContentsMargins(10, 10, 10, 10)
    monitor_layout.setSpacing(10)
    monitor_top = QWidget()
    monitor_top_layout = QGridLayout(monitor_top)
    status_label = QLabel("Waiting to start")
    status_label.setWordWrap(True)
    progress_bar = QProgressBar()
    progress_bar.setRange(0, 100)
    progress_bar.setValue(0)
    progress_detail = QLabel("Idle")
    progress_detail.setWordWrap(True)
    monitor_top_layout.addWidget(status_label, 0, 0)
    monitor_top_layout.addWidget(progress_bar, 1, 0)
    monitor_top_layout.addWidget(progress_detail, 2, 0)
    monitor_layout.addWidget(monitor_top)
    monitor_split = QSplitter(vertical_orientation)
    monitor_layout.addWidget(monitor_split, stretch=1)
    log_text = QTextEdit()
    log_text.setReadOnly(True)
    log_text.setSizePolicy(expanding, expanding)
    monitor_split.addWidget(log_text)
    history_widget = QWidget()
    history_layout = QVBoxLayout(history_widget)
    history_controls = QHBoxLayout()
    open_history_button = QPushButton("Open Selected Run")
    history_controls.addWidget(open_history_button)
    history_controls.addStretch(1)
    history_layout.addLayout(history_controls)
    history_table = QTableWidget()
    history_table.setEditTriggers(no_edit)
    history_table.setSelectionBehavior(select_rows)
    history_layout.addWidget(history_table)
    monitor_split.addWidget(history_widget)
    monitor_split.setSizes([480, 260])

    # Run archive tab
    archive_layout = QVBoxLayout(archive_tab)
    archive_layout.setContentsMargins(10, 10, 10, 10)
    archive_layout.setSpacing(10)
    archive_top = QHBoxLayout()
    archive_status = QLabel("Stored runs are indexed from the selected output root.")
    archive_refresh_button = QPushButton("Refresh Archive")
    archive_load_button = QPushButton("Load Selected")
    archive_open_button = QPushButton("Open Folder")
    archive_delete_button = QPushButton("Delete Selected")
    archive_delete_button.setObjectName("DangerButton")
    archive_top.addWidget(archive_status, stretch=1)
    archive_top.addWidget(archive_refresh_button)
    archive_top.addWidget(archive_load_button)
    archive_top.addWidget(archive_open_button)
    archive_top.addWidget(archive_delete_button)
    archive_layout.addLayout(archive_top)
    archive_split = QSplitter(vertical_orientation)
    archive_layout.addWidget(archive_split, stretch=1)
    archive_table = QTableWidget()
    archive_table.setEditTriggers(no_edit)
    archive_table.setSelectionBehavior(select_rows)
    archive_table.setSelectionMode(single_select)
    archive_split.addWidget(archive_table)
    archive_detail = QTextEdit()
    archive_detail.setReadOnly(True)
    archive_split.addWidget(archive_detail)
    archive_split.setSizes([520, 220])

    # Results tab
    results_layout = QVBoxLayout(results_tab)
    results_layout.setContentsMargins(10, 10, 10, 10)
    results_layout.setSpacing(10)
    result_summary = QLabel("No completed run loaded")
    result_summary.setWordWrap(True)
    results_layout.addWidget(result_summary)
    result_controls = QHBoxLayout()
    result_curve_combo = QComboBox()
    result_model_combo = QComboBox()
    result_curve_combo.setMinimumWidth(140)
    result_model_combo.setMinimumWidth(190)
    refresh_results_button = QPushButton("Refresh Results")
    open_figure_button = QPushButton("Open Figure")
    load_bundle_button = QPushButton("Load Run Bundle")
    result_controls.addWidget(QLabel("Curve"))
    result_controls.addWidget(result_curve_combo)
    result_controls.addWidget(QLabel("Model"))
    result_controls.addWidget(result_model_combo)
    result_controls.addWidget(refresh_results_button)
    result_controls.addWidget(open_figure_button)
    result_controls.addWidget(load_bundle_button)
    result_controls.addStretch(1)
    results_layout.addLayout(result_controls)
    results_split = QSplitter(vertical_orientation)
    results_layout.addWidget(results_split, stretch=1)
    result_plot_tabs = QTabWidget()
    fit_plot = LinePlotWidget()
    residual_plot = LinePlotWidget()
    loss_plot = LinePlotWidget()
    result_plot_tabs.addTab(fit_plot, "  Stress Fit  ")
    result_plot_tabs.addTab(residual_plot, "  Residuals  ")
    result_plot_tabs.addTab(loss_plot, "  PINN Loss  ")
    results_split.addWidget(result_plot_tabs)
    result_tables_tabs = QTabWidget()
    joint_metrics_table = QTableWidget()
    success_table = QTableWidget()
    readiness_table = QTableWidget()
    fit_metrics_table = QTableWidget()
    diagnostics_table = QTableWidget()
    pinn_metrics_table = QTableWidget()
    prediction_table = QTableWidget()
    prediction_guide_text = QTextEdit()
    prediction_guide_text.setReadOnly(True)
    for table in (
        joint_metrics_table,
        success_table,
        readiness_table,
        fit_metrics_table,
        diagnostics_table,
        pinn_metrics_table,
        prediction_table,
    ):
        table.setEditTriggers(no_edit)
        table.setSelectionBehavior(select_rows)
    result_tables_tabs.addTab(joint_metrics_table, "  Joint Acceptance  ")
    result_tables_tabs.addTab(success_table, "  Publication Success  ")
    result_tables_tabs.addTab(readiness_table, "  Publication Readiness  ")
    result_tables_tabs.addTab(fit_metrics_table, "  Model Fit Metrics  ")
    result_tables_tabs.addTab(diagnostics_table, "  Diagnostics  ")
    result_tables_tabs.addTab(pinn_metrics_table, "  PINN Metrics  ")
    result_tables_tabs.addTab(prediction_table, "  Predictions  ")
    result_tables_tabs.addTab(prediction_guide_text, "  Prediction Guide  ")
    results_split.addWidget(result_tables_tabs)
    results_split.setSizes([470, 330])

    # Publication figures tab
    pub_layout = QVBoxLayout(publication_figures_tab)
    pub_layout.setContentsMargins(10, 10, 10, 10)
    pub_layout.setSpacing(10)
    pub_top = QGridLayout()
    pub_top.setHorizontalSpacing(10)
    pub_top.setVerticalSpacing(9)
    pub_run_edit = QLineEdit("")
    pub_run_edit.setMinimumWidth(360)
    pub_run_button = QPushButton("Use Loaded Run")
    pub_browse_button = QPushButton("Browse Run")
    pub_type_combo = QComboBox()
    pub_type_items = [
        ("Stress Fit", "stress_fit_all_curves"),
        ("Residuals", "residuals_all_curves"),
        ("Acceptance Heatmap", "acceptance_heatmap"),
        ("Model Metric Heatmap", "model_metric_heatmap"),
        ("PINN Loss Components", "pinn_loss_components"),
        ("Complete Bundle", "complete_bundle"),
    ]
    for label, value in pub_type_items:
        pub_type_combo.addItem(label, value)
    pub_curve_filter_edit = QLineEdit("")
    pub_model_filter_edit = QLineEdit("")
    pub_prefix_edit = QLineEdit("Fig")
    pub_title_edit = QLineEdit("")
    pub_x_label_edit = QLineEdit("Time (s)")
    pub_y_label_edit = QLineEdit("Stress (MPa)")
    pub_legend_title_edit = QLineEdit("Model")
    pub_caption_edit = QLineEdit("")
    pub_width_edit = QLineEdit("180")
    pub_height_edit = QLineEdit("120")
    pub_dpi_edit = QLineEdit("1000")
    pub_font_edit = QLineEdit("Arial, Helvetica, sans-serif")
    pub_font_edit.setMinimumWidth(190)
    pub_font_size_edit = QLineEdit("8")
    pub_line_width_edit = QLineEdit("0.9")
    pub_marker_size_edit = QLineEdit("1.8")
    pub_predictive_only_check = QCheckBox("Predictive successes only")
    pub_include_rejections_check = QCheckBox("Include rejection findings")
    pub_include_rejections_check.setChecked(True)
    pub_best_joint_check = QCheckBox("Best joint model only")
    pub_grid_check = QCheckBox("Grid")
    pub_grid_check.setChecked(True)
    pub_svg_check = QCheckBox("SVG")
    pub_svg_check.setChecked(True)
    pub_svg_check.setEnabled(False)
    pub_pdf_check = QCheckBox("PDF")
    pub_pdf_check.setChecked(True)
    pub_png_check = QCheckBox("PNG")
    pub_png_check.setChecked(True)
    pub_tiff_check = QCheckBox("TIFF")
    pub_tiff_check.setChecked(True)
    pub_render_button = QPushButton("Render Preview")
    pub_export_selected_button = QPushButton("Export Selected")
    pub_export_bundle_button = QPushButton("Export Complete Bundle")
    pub_save_preset_button = QPushButton("Save Preset")
    pub_load_preset_button = QPushButton("Load Preset")
    pub_reset_preset_button = QPushButton("Reset Elsevier Preset")

    pub_top.addWidget(QLabel("Run bundle"), 0, 0)
    pub_top.addWidget(pub_run_edit, 0, 1, 1, 5)
    pub_top.addWidget(pub_run_button, 0, 6)
    pub_top.addWidget(pub_browse_button, 0, 7)
    pub_top.addWidget(QLabel("Figure"), 1, 0)
    pub_top.addWidget(pub_type_combo, 1, 1)
    pub_top.addWidget(QLabel("Curves"), 1, 2)
    pub_top.addWidget(pub_curve_filter_edit, 1, 3)
    pub_top.addWidget(QLabel("Models"), 1, 4)
    pub_top.addWidget(pub_model_filter_edit, 1, 5)
    pub_top.addWidget(QLabel("Prefix"), 1, 6)
    pub_top.addWidget(pub_prefix_edit, 1, 7)
    pub_top.addWidget(QLabel("Title"), 2, 0)
    pub_top.addWidget(pub_title_edit, 2, 1, 1, 3)
    pub_top.addWidget(QLabel("X label"), 2, 4)
    pub_top.addWidget(pub_x_label_edit, 2, 5)
    pub_top.addWidget(QLabel("Y label"), 2, 6)
    pub_top.addWidget(pub_y_label_edit, 2, 7)
    pub_top.addWidget(QLabel("Legend"), 3, 0)
    pub_top.addWidget(pub_legend_title_edit, 3, 1)
    pub_top.addWidget(QLabel("Caption note"), 3, 2)
    pub_top.addWidget(pub_caption_edit, 3, 3, 1, 5)
    pub_top.addWidget(QLabel("Width mm"), 4, 0)
    pub_top.addWidget(pub_width_edit, 4, 1)
    pub_top.addWidget(QLabel("Height mm"), 4, 2)
    pub_top.addWidget(pub_height_edit, 4, 3)
    pub_top.addWidget(QLabel("DPI"), 4, 4)
    pub_top.addWidget(pub_dpi_edit, 4, 5)
    pub_top.addWidget(QLabel("Font"), 4, 6)
    pub_top.addWidget(pub_font_edit, 4, 7)
    pub_top.addWidget(QLabel("Font pt"), 5, 0)
    pub_top.addWidget(pub_font_size_edit, 5, 1)
    pub_top.addWidget(QLabel("Line pt"), 5, 2)
    pub_top.addWidget(pub_line_width_edit, 5, 3)
    pub_top.addWidget(QLabel("Marker pt"), 5, 4)
    pub_top.addWidget(pub_marker_size_edit, 5, 5)
    pub_top.addWidget(pub_grid_check, 5, 6)
    format_row = QHBoxLayout()
    for widget in (pub_svg_check, pub_pdf_check, pub_png_check, pub_tiff_check):
        format_row.addWidget(widget)
    pub_top.addLayout(format_row, 5, 7)
    filter_row = QHBoxLayout()
    filter_row.addWidget(pub_predictive_only_check)
    filter_row.addWidget(pub_include_rejections_check)
    filter_row.addWidget(pub_best_joint_check)
    filter_row.addStretch(1)
    pub_top.addLayout(filter_row, 6, 0, 1, 5)
    button_row = QHBoxLayout()
    for button in (
        pub_render_button,
        pub_export_selected_button,
        pub_export_bundle_button,
        pub_save_preset_button,
        pub_load_preset_button,
        pub_reset_preset_button,
    ):
        button_row.addWidget(button)
    button_row.addStretch(1)
    pub_top.addLayout(button_row, 6, 5, 1, 3)
    pub_layout.addLayout(pub_top)
    pub_status = QLabel(
        "Load a completed run bundle, then render or export publication figures."
    )
    pub_status.setWordWrap(True)
    pub_layout.addWidget(pub_status)
    pub_preview = SvgPreviewWidget()
    pub_layout.addWidget(pub_preview, stretch=1)

    def set_table(
        table: Any,
        headers: Sequence[str],
        rows: Iterable[Sequence[Any]],
        stretch_last: bool = True,
    ) -> None:
        row_list = list(rows)
        table.clear()
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setColumnCount(len(headers))
        table.setRowCount(len(row_list))
        table.setHorizontalHeaderLabels([f"  {h}  " for h in headers])

        def looks_numeric(value: str) -> bool:
            text = value.strip().replace(",", "")
            if not text or text.lower() in {"true", "false", "yes", "no"}:
                return False
            try:
                float(text)
            except ValueError:
                return False
            return True

        for row_idx, row in enumerate(row_list):
            for col_idx, value in enumerate(row):
                text = "" if value is None else str(value)
                item = QTableWidgetItem(text)
                if headers[col_idx].strip().lower() in {"number", "id"}:
                    item.setTextAlignment(align_center | align_vcenter)
                elif looks_numeric(text):
                    item.setTextAlignment(align_right | align_vcenter)
                else:
                    item.setTextAlignment(align_left | align_vcenter)
                table.setItem(row_idx, col_idx, item)
        header = table.horizontalHeader()
        vertical_header = table.verticalHeader()
        vertical_header.setVisible(False)
        vertical_header.setDefaultSectionSize(30)
        header.setMinimumSectionSize(78)
        try:
            header.setHighlightSections(False)
            table.setCornerButtonEnabled(False)
        except Exception:
            pass
        if stretch_last and len(headers) > 0:
            header.setStretchLastSection(True)
        for col in range(len(headers)):
            header.setSectionResizeMode(col, resize_to_contents)
            # If resize_to_contents is used but clips, we also add some padding manually in Qt:
            table.horizontalHeaderItem(col)

    def update_dashboard_cards() -> None:
        workbook_path = Path(workbook_edit.text())
        dataset_state = "Ready" if workbook_path.exists() else "Missing"
        if state.get("curves"):
            dataset_state = "Fetched"
        metric_labels["Dataset"].setText(dataset_state)
        metric_labels["Curves"].setText(str(len(state.get("curves") or [])))
        metric_labels["Models"].setText(str(len(selected_model_keys())))
        run_dir = str(state.get("run_dir") or "").strip()
        metric_labels["Run"].setText(
            Path(run_dir).name.replace("journal_run_", "") if run_dir else "None"
        )
        result = state.get("result")
        readiness = "--"
        if result is not None:
            fit_total = max(1, len(result.fit_results))
            joint = sum(1 for item in result.pinn_metrics if item.joint_accepted)
            readiness = f"{joint}/{fit_total}"
        elif run_dir:
            record = _run_record_from_bundle(Path(run_dir))
            readiness = (
                f"{record.get('joint_accepted', 0)}/{record.get('fit_total', 0)}"
            )
        metric_labels["Readiness"].setText(readiness)
        device_pill.setText(f"Device: {device_edit.currentText().strip() or 'auto'}")

    def set_active_stage(stage_name: str) -> None:
        for pill in stage_pills:
            is_active = pill.text().lower() == stage_name.lower()
            pill.setProperty("active", is_active)
            pill.style().unpolish(pill)
            pill.style().polish(pill)
            pill.update()

    def update_stage_from_tab() -> None:
        current = tabs.currentWidget()
        if current is parameter_tab:
            set_active_stage("Configure")
        elif current is data_tab:
            set_active_stage("Curves")
        elif current in (equations_tab, plugin_tab):
            set_active_stage("Models")
        elif current is monitor_tab:
            set_active_stage("Train")
        elif current in (archive_tab, results_tab):
            set_active_stage("Review")
        elif current is publication_figures_tab:
            set_active_stage("Publish")

    def append_log(message: str) -> None:
        text = message.rstrip()
        if not text:
            return
        stamped = (
            text
            if text.startswith("[")
            else f"[{datetime.now().strftime('%H:%M:%S')}] {text}"
        )
        log_text.append(stamped)
        status_label.setText(text)
        status_summary.setText(text[:180])
        update_progress_from_message(text)

    def parse_int(widget: Any, name: str, min_value: int = 0) -> int:
        try:
            value = int(widget.text().strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer.") from exc
        if value < min_value:
            raise ValueError(f"{name} must be >= {min_value}.")
        return value

    def parse_float(widget: Any, name: str, min_value: float = 0.0) -> float:
        try:
            value = float(widget.text().strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a number.") from exc
        if value < min_value:
            raise ValueError(f"{name} must be >= {min_value}.")
        return value

    def selected_curve_ids() -> Optional[Tuple[str, ...]]:
        selected = tuple(
            key for key, check in curve_checks.items() if check.isChecked()
        )
        return selected or None

    def selected_model_keys() -> Tuple[str, ...]:
        return tuple(key for key, check in model_checks.items() if check.isChecked())

    def update_curve_selection_label() -> None:
        selected_count = sum(1 for check in curve_checks.values() if check.isChecked())
        visible_count = sum(
            1 for check in curve_checks.values() if not check.isHidden()
        )
        total_count = len(curve_checks)
        curve_selection_label.setText(
            f"{selected_count}/{total_count} selected - {visible_count} visible"
        )
        update_dashboard_cards()

    def filter_curve_checks() -> None:
        query = curve_filter_edit.text().strip().lower()
        for curve in state.get("curves", []):
            check = curve_checks.get(curve.curve_id)
            if check is None:
                continue
            haystack = " ".join(
                [
                    curve.curve_id,
                    curve.condition,
                    _format_float(curve.strain_level, 4),
                    str(curve.time_s.size),
                    _format_float(curve.observed_drop, 5),
                ]
            ).lower()
            check.setVisible(not query or query in haystack)
        update_curve_selection_label()

    def select_curve_condition(condition: str) -> None:
        target = condition.strip().upper()
        for curve in state.get("curves", []):
            check = curve_checks.get(curve.curve_id)
            if check is not None:
                check.setChecked(curve.condition.upper() == target)
        curve_filter_edit.setText(target)
        filter_curve_checks()

    def select_model_family(family_query: str) -> None:
        query = family_query.strip().lower()
        for key, check in model_checks.items():
            model = SIX_MODELS[key]
            check.setChecked(query in model.family.lower())
        update_dashboard_cards()

    def update_curve_preview() -> None:
        curve_id = preview_curve_combo.currentText()
        curve = next(
            (item for item in state.get("curves", []) if item.curve_id == curve_id),
            None,
        )
        if curve is None:
            curve_preview_plot.set_plot(
                "Dataset curve preview", "Time (s)", "Stress (MPa)", []
            )
            return
        curve_preview_plot.set_plot(
            f"{curve.curve_id} - {curve.condition}, strain {curve.strain_level:.2f}",
            "Time (s)",
            "Stress (MPa)",
            [
                {
                    "label": "measured stress",
                    "x": curve.time_s,
                    "y": curve.stress_mpa,
                    "color": "#1664c0",
                    "width": 2.2,
                    "points": True,
                }
            ],
        )

    def update_dataset_intelligence() -> None:
        curves = list(state.get("curves") or [])
        if not curves:
            for value_widget in dataset_insights.values():
                value_widget.setText("--")
            return
        condition_counts: Dict[str, int] = {}
        total_points = 0
        drops: List[float] = []
        strains: List[float] = []
        durations: List[float] = []
        for curve in curves:
            condition_counts[curve.condition] = (
                condition_counts.get(curve.condition, 0) + 1
            )
            total_points += int(curve.time_s.size)
            drops.append(float(curve.observed_drop))
            strains.append(float(curve.strain_level))
            durations.append(float(curve.duration))
        condition_text = ", ".join(
            f"{key}:{condition_counts[key]}" for key in sorted(condition_counts)
        )
        dataset_insights["conditions"].setText(condition_text)
        dataset_insights["points"].setText(f"{total_points:,}")
        dataset_insights["drop"].setText(f"{min(drops):.3g}-{max(drops):.3g} MPa")
        dataset_insights["strain"].setText(
            ", ".join(_format_float(value, 3) for value in sorted(set(strains)))
        )
        dataset_insights["duration"].setText(
            f"{min(durations):.3g}-{max(durations):.3g} s"
        )
        total_fits = len(curves) * max(1, len(selected_model_keys()))
        if total_fits <= 12:
            suggestion = "Publication grade"
        elif total_fits <= 36:
            suggestion = "Balanced research"
        else:
            suggestion = "Fast preview first"
        dataset_insights["recommendation"].setText(suggestion)

    def apply_solver_preset(name: str) -> None:
        presets = {
            "Fast preview": {
                "max_fit_points": "300",
                "fit_starts": "3",
                "fit_adam": "180",
                "fit_lbfgs": "35",
                "pinn_points": "80",
                "pinn_adam": "350",
                "pinn_lbfgs": "40",
                "pinn_finetune": "50",
            },
            "Balanced research": {
                "max_fit_points": "800",
                "fit_starts": "8",
                "fit_adam": "450",
                "fit_lbfgs": "80",
                "pinn_points": "160",
                "pinn_adam": "1200",
                "pinn_lbfgs": "120",
                "pinn_finetune": "150",
            },
            "Publication grade": {
                "max_fit_points": "1200",
                "fit_starts": "12",
                "fit_adam": "700",
                "fit_lbfgs": "130",
                "pinn_points": "240",
                "pinn_adam": "1800",
                "pinn_lbfgs": "180",
                "pinn_finetune": "220",
            },
        }
        preset = presets.get(name)
        if not preset:
            return
        max_fit_points_edit.setText(preset["max_fit_points"])
        fit_starts_edit.setText(preset["fit_starts"])
        fit_adam_edit.setText(preset["fit_adam"])
        fit_lbfgs_edit.setText(preset["fit_lbfgs"])
        pinn_points_edit.setText(preset["pinn_points"])
        pinn_adam_edit.setText(preset["pinn_adam"])
        pinn_lbfgs_edit.setText(preset["pinn_lbfgs"])
        pinn_finetune_edit.setText(preset["pinn_finetune"])
        status_summary.setText(f"Solver profile applied: {name}")

    def clear_curve_checks() -> None:
        while curve_box_layout.count() > 1:
            item = curve_box_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        curve_checks.clear()

    def populate_curve_tables() -> None:
        curves = state["curves"]
        set_table(
            curve_stats_table,
            [
                "curve_id",
                "condition",
                "strain",
                "points",
                "t_min_s",
                "t_max_s",
                "sigma0_MPa",
                "min_MPa",
                "drop_MPa",
            ],
            (
                [
                    curve.curve_id,
                    curve.condition,
                    _format_float(curve.strain_level, 4),
                    curve.time_s.size,
                    _format_float(np.min(curve.time_s), 6),
                    _format_float(np.max(curve.time_s), 6),
                    _format_float(curve.sigma0, 6),
                    _format_float(np.min(curve.stress_mpa), 6),
                    _format_float(curve.observed_drop, 6),
                ]
                for curve in curves
            ),
        )
        sample_curve_combo.blockSignals(True)
        sample_curve_combo.clear()
        preview_curve_combo.blockSignals(True)
        preview_curve_combo.clear()
        for curve in curves:
            sample_curve_combo.addItem(curve.curve_id)
            preview_curve_combo.addItem(curve.curve_id)
        sample_curve_combo.blockSignals(False)
        preview_curve_combo.blockSignals(False)
        if curves:
            populate_sample_table(curves[0].curve_id)
            stats_status.setText(f"Loaded {len(curves)} Sheet4 curves")
            update_curve_preview()
        else:
            set_table(sample_table, [], [])
            stats_status.setText("No curves loaded")
            curve_preview_plot.set_plot(
                "Dataset curve preview", "Time (s)", "Stress (MPa)", []
            )
        update_dataset_intelligence()
        update_curve_selection_label()
        if curves:
            set_active_stage("Curves")

    def populate_sample_table(curve_id: str) -> None:
        curve = next(
            (item for item in state["curves"] if item.curve_id == curve_id), None
        )
        if curve is None:
            set_table(sample_table, [], [])
            return
        max_rows = min(250, curve.time_s.size)
        set_table(
            sample_table,
            ["row", "time_s", "stress_MPa", "sigma_minus_sigma0_MPa"],
            (
                [
                    idx,
                    _format_float(curve.time_s[idx], 8),
                    _format_float(curve.stress_mpa[idx], 8),
                    _format_float(curve.stress_mpa[idx] - curve.sigma0, 8),
                ]
                for idx in range(max_rows)
            ),
        )

    def load_workbook(select_ids: Optional[Sequence[str]] = None) -> None:
        clear_curve_checks()
        app.setOverrideCursor(
            Qt.CursorShape.WaitCursor if hasattr(Qt, "CursorShape") else Qt.WaitCursor
        )
        try:
            curves = extract_sheet4_curves(Path(workbook_edit.text()))
        except Exception as exc:
            QMessageBox.critical(window, "Workbook import failed", str(exc))
            status_label.setText("Workbook import failed")
            return
        finally:
            app.restoreOverrideCursor()
        state["curves"] = curves
        selected = set(select_ids or [])
        for curve in curves:
            check = CurveCheckRow(
                curve, curve.curve_id in selected if selected else True
            )
            check.setToolTip(
                f"{curve.curve_id}: {curve.condition}, strain {curve.strain_level:.4g}, "
                f"{curve.time_s.size} points, drop {curve.observed_drop:.6g} MPa"
            )
            check.toggled.connect(lambda _checked=False: update_curve_selection_label())
            curve_checks[curve.curve_id] = check
            curve_box_layout.insertWidget(curve_box_layout.count() - 1, check)
        populate_curve_tables()
        filter_curve_checks()
        run_pill.setText("Dataset fetched")
        append_log(
            f"Auto-fetched dataset: {len(curves)} dense Sheet4 curves from workbook."
        )

    def build_config() -> PipelineConfig:
        models = selected_model_keys()
        if not models:
            raise ValueError("Select at least one paper model.")
        return PipelineConfig(
            workbook_path=Path(workbook_edit.text()),
            output_root=Path(output_edit.text()),
            model_keys=models,
            curve_ids=selected_curve_ids(),
            seed=parse_int(seed_edit, "Seed", 0),
            device=device_edit.currentText().strip() or "auto",
            max_fit_points=max(1, parse_int(max_fit_points_edit, "Max fit points", 1)),
            fit_starts=max(1, parse_int(fit_starts_edit, "Fit starts", 1)),
            fit_adam_steps=parse_int(fit_adam_edit, "Fit Adam", 0),
            fit_lbfgs_iter=parse_int(fit_lbfgs_edit, "Fit L-BFGS", 0),
            pinn_points_per_fit=max(
                1, parse_int(pinn_points_edit, "PINN points per fit", 1)
            ),
            pinn_adam_steps=parse_int(pinn_adam_edit, "PINN Adam", 0),
            pinn_lbfgs_iter=parse_int(pinn_lbfgs_edit, "PINN L-BFGS", 0),
            pinn_residual_finetune_steps=parse_int(
                pinn_finetune_edit, "PINN residual tune", 0
            ),
            skip_pinn=skip_pinn_check.isChecked(),
            strict_optional_environment=strict_env_check.isChecked(),
            run_notes=notes_text.toPlainText().strip(),
        )

    def update_progress_from_message(message: str) -> None:
        fit_match = re.search(r"\((\d+)/(\d+)\)", message)
        if fit_match and "Fitting " in message:
            done = int(fit_match.group(1))
            total = max(1, int(fit_match.group(2)))
            value = 5 + int(55 * done / total)
            progress_bar.setValue(min(60, value))
            progress_detail.setText(f"Analytical fitting {done}/{total}")
            return
        adam_match = re.search(r"PINN Adam\s+(\d+)/(\d+)", message)
        if adam_match:
            done = int(adam_match.group(1))
            total = max(1, int(adam_match.group(2)))
            progress_bar.setValue(65 + int(25 * done / total))
            progress_detail.setText(message)
            return
        if "Training universal" in message:
            progress_bar.setValue(max(progress_bar.value(), 62))
            progress_detail.setText(message)
        elif "L-BFGS complete" in message:
            progress_bar.setValue(max(progress_bar.value(), 94))
            progress_detail.setText(message)
        elif "Run bundle written" in message:
            progress_bar.setValue(100)
            progress_detail.setText("Run bundle complete")
        else:
            progress_detail.setText(message)

    def set_running(running: bool) -> None:
        controls = [
            run_button,
            load_button,
            workbook_browse,
            output_browse,
            model_select_all,
            model_clear,
            curve_select_all,
            curve_clear,
            refresh_preview_button,
        ]
        for widget in controls:
            widget.setEnabled(not running)
        cancel_button.setEnabled(running)
        if running:
            progress_bar.setValue(0)
            run_pill.setText("Running")
            set_active_stage("Train")
        else:
            run_pill.setText("Ready" if not state.get("start_time") else "Settling")
        open_run_button.setEnabled(bool(state.get("run_dir")) and not running)
        update_dashboard_cards()

    def add_history_entry(status_text: str, run_dir: str = "") -> None:
        state["history_counter"] += 1
        elapsed = ""
        if state.get("start_time"):
            duration = time.time() - float(state["start_time"])
            elapsed = f"{duration:.1f}s"
        rows = []
        for row in range(history_table.rowCount()):
            rows.append(
                [
                    (
                        history_table.item(row, col).text()
                        if history_table.item(row, col)
                        else ""
                    )
                    for col in range(history_table.columnCount())
                ]
            )
        rows.append(
            [
                state["history_counter"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ",".join(selected_curve_ids() or ("all",)),
                ",".join(selected_model_keys()),
                status_text,
                elapsed,
                run_dir,
            ]
        )
        set_table(
            history_table,
            ["#", "Start", "Curves", "Models", "Status", "Elapsed", "Run directory"],
            rows,
        )

    def load_loss_series(run_dir: Path) -> Dict[str, Any]:
        rows = _read_csv_dicts(run_dir / "pinn_loss_history.csv")
        if not rows:
            return {"x": [], "y": []}
        x_values: List[float] = []
        y_values: List[float] = []
        for row in rows:
            try:
                x_values.append(float(row.get("step", len(x_values) + 1)))
                y_values.append(float(row.get("loss", "nan")))
            except ValueError:
                continue
        return {"x": np.asarray(x_values), "y": np.asarray(y_values)}

    def populate_metrics_tables(result: PipelineResult) -> None:
        pinn_by_key = {
            (item.curve_id, item.model_key): item for item in result.pinn_metrics
        }
        set_table(
            joint_metrics_table,
            [
                "curve",
                "model",
                "fit accepted",
                "PINN evaluated",
                "PINN accepted",
                "joint accepted",
                "reason",
            ],
            (
                [
                    fit.curve_id,
                    f"M{SIX_MODELS[fit.model_key].number}",
                    fit.accepted,
                    (
                        bool(pinn_by_key.get((fit.curve_id, fit.model_key)).evaluated)
                        if pinn_by_key.get((fit.curve_id, fit.model_key))
                        else False
                    ),
                    (
                        bool(pinn_by_key.get((fit.curve_id, fit.model_key)).accepted)
                        if pinn_by_key.get((fit.curve_id, fit.model_key))
                        else False
                    ),
                    (
                        bool(
                            pinn_by_key.get(
                                (fit.curve_id, fit.model_key)
                            ).joint_accepted
                        )
                        if pinn_by_key.get((fit.curve_id, fit.model_key))
                        else False
                    ),
                    (
                        "accepted"
                        if pinn_by_key.get((fit.curve_id, fit.model_key))
                        and pinn_by_key[(fit.curve_id, fit.model_key)].joint_accepted
                        else (
                            pinn_by_key[(fit.curve_id, fit.model_key)].reason
                            if fit.accepted
                            and pinn_by_key.get((fit.curve_id, fit.model_key))
                            else fit.reason
                        )
                    ),
                ]
                for fit in result.fit_results
            ),
        )
        set_table(
            readiness_table,
            [
                "curve",
                "model",
                "ready",
                "predictive use",
                "fit accepted",
                "PINN evaluated",
                "PINN accepted",
                "joint",
                "status",
                "reason",
                "warnings",
                "diagnostic notes",
            ],
            (
                [
                    row[0],
                    f"M{row[2]}",
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                    row[7],
                    row[8],
                    row[9],
                    row[10],
                    row[11],
                    row[12],
                ]
                for row in publication_readiness_rows(
                    result.fit_results, result.pinn_metrics
                )
            ),
        )
        set_table(
            success_table,
            [
                "curve",
                "model",
                "benchmark",
                "predictive",
                "rejection",
                "class",
                "claim",
                "fit accepted",
                "PINN accepted",
                "warnings",
            ],
            (
                [
                    row[0],
                    f"M{row[2]}",
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                    row[7],
                    row[8],
                    row[10],
                    row[14],
                ]
                for row in publication_success_rows(
                    result.fit_results, result.pinn_metrics
                )
            ),
        )
        set_table(
            fit_metrics_table,
            [
                "curve",
                "model",
                "accepted",
                "admissible",
                "R2",
                "RMSE MPa",
                "max abs MPa",
                "reason",
            ],
            (
                [
                    item.curve_id,
                    f"M{SIX_MODELS[item.model_key].number}",
                    item.accepted,
                    item.admissible,
                    _format_float(item.r2, 7),
                    _format_float(item.rmse_mpa, 7),
                    _format_float(item.max_abs_mpa, 7),
                    item.reason,
                ]
                for item in result.fit_results
            ),
        )
        set_table(
            diagnostics_table,
            [
                "curve",
                "model",
                "n",
                "k",
                "AICc",
                "BIC",
                "lag1",
                "Durbin-Watson",
                "runs z",
                "|long slope|",
                "bound dist",
                "warnings",
                "diagnostic notes",
            ],
            (
                [
                    row[0],
                    f"M{row[2]}",
                    row[3],
                    row[4],
                    _format_float(row[7], 7),
                    _format_float(row[8], 7),
                    _format_float(row[11], 7),
                    _format_float(row[12], 7),
                    _format_float(row[13], 7),
                    _format_float(row[14], 7),
                    _format_float(row[17], 7),
                    row[19],
                    row[20],
                ]
                for row in fit_diagnostics_rows(result.fit_results)
            ),
        )
        set_table(
            pinn_metrics_table,
            [
                "curve",
                "model",
                "evaluated",
                "accepted",
                "fit accepted",
                "joint",
                "RMSE MPa",
                "max abs MPa",
                "residual RMS",
                "reason",
            ],
            (
                [
                    item.curve_id,
                    f"M{SIX_MODELS[item.model_key].number}",
                    item.evaluated,
                    item.accepted,
                    item.fit_accepted,
                    item.joint_accepted,
                    _format_float(item.rmse_to_model_mpa, 7),
                    _format_float(item.max_abs_to_model_mpa, 7),
                    _format_float(item.residual_rms_norm, 7),
                    item.reason,
                ]
                for item in result.pinn_metrics
            ),
        )

    def populate_results(result: PipelineResult) -> None:
        state["result"] = result
        state["run_dir"] = str(result.run_dir)
        pub_run_edit.setText(str(result.run_dir))
        open_run_button.setEnabled(True)
        result_summary.setText(summarize_results(result))
        populate_metrics_tables(result)
        result_curve_combo.blockSignals(True)
        result_curve_combo.clear()
        for curve in result.curves:
            result_curve_combo.addItem(curve.curve_id)
        result_curve_combo.blockSignals(False)
        refresh_model_combo()
        update_result_visuals()
        update_dashboard_cards()
        set_active_stage("Review")
        tabs.setCurrentWidget(results_tab)

    def refresh_model_combo() -> None:
        result_model_combo.blockSignals(True)
        result_model_combo.clear()
        result_model_combo.addItem("All models", "")
        result = state.get("result")
        curve_id = result_curve_combo.currentText()
        if result is not None:
            for item in result.fit_results:
                if item.curve_id == curve_id:
                    result_model_combo.addItem(
                        f"M{SIX_MODELS[item.model_key].number}: {item.model_key}",
                        item.model_key,
                    )
        else:
            predictions = state.get("bundle_predictions") or {}
            for label in predictions:
                if label.startswith(curve_id + "_") or not curve_id:
                    result_model_combo.addItem(label, label)
        result_model_combo.blockSignals(False)

    def update_prediction_table(rows: List[List[Any]]) -> None:
        set_table(
            prediction_table,
            [
                "model",
                "time_s",
                "stress_data_MPa",
                "stress_model_MPa",
                "residual_MPa",
                "accepted",
            ],
            rows,
        )

    def selected_prediction_target() -> Tuple[str, str]:
        curve_id = result_curve_combo.currentText()
        selected = result_model_combo.currentData()
        result = state.get("result")
        if result is not None:
            if selected:
                return curve_id, str(selected)
            for metric in result.pinn_metrics:
                if metric.curve_id == curve_id and metric.joint_accepted:
                    return curve_id, metric.model_key
            for fit in result.fit_results:
                if fit.curve_id == curve_id:
                    return curve_id, fit.model_key
            return curve_id, ""
        predictions = state.get("bundle_predictions") or {}
        label = str(selected or "")
        if not label or label not in predictions:
            for candidate in predictions:
                if candidate.startswith(curve_id + "_paper_model_"):
                    label = candidate
                    break
            if not label and predictions:
                label = next(iter(predictions))
        if "_paper_model_" in label:
            curve_part, model_num = label.split("_paper_model_", 1)
            return curve_part, "paper_model_" + model_num
        return curve_id, label

    def update_prediction_guide() -> None:
        run_dir_text = str(state.get("run_dir") or "").strip()
        if not run_dir_text:
            prediction_guide_text.setPlainText(
                "Run the pipeline or load a run bundle to see checkpoint-based prediction instructions."
            )
            return
        run_dir = Path(run_dir_text)
        curve_id, model_key = selected_prediction_target()
        checkpoint = run_dir / "universal_hybrid_pinn.pt"
        fit_json = run_dir / "fit_parameters.json"
        cleaned_csv = run_dir / "cleaned_data" / f"{curve_id}.csv"
        status_lines = [
            "Full Prediction Guide",
            "",
            f"Selected run: {run_dir}",
            f"Selected curve: {curve_id or '(select a curve)'}",
            f"Selected model: {model_key or '(select a model)'}",
            "",
            "Required files:",
            f"  checkpoint: {checkpoint} [{'found' if checkpoint.exists() else 'missing'}]",
            f"  fitted parameters: {fit_json} [{'found' if fit_json.exists() else 'missing'}]",
            f"  curve metadata/scale: {cleaned_csv} [{'found' if cleaned_csv.exists() else 'missing'}]",
            "",
            "Use a joint-accepted curve/model for publication predictions. Rejected fits and skipped PINN cases are diagnostic only.",
            "",
            "Example: load the trained universal PINN and predict stress for new time values",
            "",
        ]
        example = f"""from pathlib import Path
import json
import numpy as np
import torch

from journal_pinn_core import (
    CONDITION_TO_INDEX,
    MODEL_INDEX,
    PARAMETER_NAMES,
    UniversalHybridPINN,
    evaluate_model_torch,
    params_to_feature_vector,
)

run_dir = Path(r"{run_dir}")
curve_id = "{curve_id or 'ST_30'}"
model_key = "{model_key or 'paper_model_1'}"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(run_dir / "universal_hybrid_pinn.pt", map_location=device)
pinn = UniversalHybridPINN(len(PARAMETER_NAMES)).to(device=device, dtype=torch.float64)
pinn.load_state_dict(checkpoint["state_dict"])
pinn.eval()

fits = json.loads((run_dir / "fit_parameters.json").read_text(encoding="utf-8"))
fit = next(item for item in fits if item["curve_id"] == curve_id and item["model_key"] == model_key)
params = {{name: float(value) for name, value in fit["params"].items()}}

curve_data = np.genfromtxt(
    run_dir / "cleaned_data" / f"{{curve_id}}.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf-8",
)
sigma0 = float(curve_data["stress_MPa"][0])
stress_drop = float(fit.get("stress_drop_mpa") or (sigma0 - np.nanmin(curve_data["stress_MPa"])))
condition = str(curve_data["condition"][0])
strain_level = float(curve_data["strain_level"][0])

t_new = np.linspace(0.0, float(np.max(curve_data["time_s"])), 500)
t_s = torch.tensor(t_new, dtype=torch.float64, device=device)
t_norm = (t_s / max(float(np.max(t_new)), 1.0e-12)).clamp(0.0, 1.0)
torch_params = {{name: torch.tensor(value, dtype=torch.float64, device=device) for name, value in params.items()}}

with torch.no_grad():
    analytic = evaluate_model_torch(model_key, t_s, torch_params, sigma0, stress_drop)
    param_features = torch.tensor(
        params_to_feature_vector(model_key, params),
        dtype=torch.float64,
        device=device,
    ).repeat(t_s.numel(), 1)
    model_idx = torch.full((t_s.numel(),), MODEL_INDEX[model_key], dtype=torch.long, device=device)
    condition_idx = torch.full((t_s.numel(),), CONDITION_TO_INDEX[condition], dtype=torch.long, device=device)
    strain = torch.full((t_s.numel(),), strain_level, dtype=torch.float64, device=device)
    sigma0_vec = torch.full((t_s.numel(),), sigma0, dtype=torch.float64, device=device)
    scale_vec = torch.full((t_s.numel(),), stress_drop, dtype=torch.float64, device=device)
    sigma_ref = float(checkpoint.get("sigma_ref", max(abs(sigma0), 1.0e-9)))
    scale_ref = float(checkpoint.get("scale_ref", max(stress_drop, 1.0e-9)))
    correction = pinn.correction(
        t_norm,
        model_idx,
        condition_idx,
        strain,
        param_features,
        sigma0_vec / max(sigma_ref, 1.0e-9),
        scale_vec / max(scale_ref, 1.0e-9),
    )
    stress_prediction_mpa = analytic + scale_vec * correction

prediction = np.column_stack([t_new, stress_prediction_mpa.cpu().numpy()])
np.savetxt(
    run_dir / f"{{curve_id}}_{{model_key}}_checkpoint_prediction.csv",
    prediction,
    delimiter=",",
    header="time_s,stress_prediction_MPa",
    comments="",
)
"""
        if not checkpoint.exists():
            status_lines.extend(
                [
                    "Checkpoint note:",
                    "  This run does not contain universal_hybrid_pinn.pt, usually because PINN training was skipped",
                    "  or no accepted analytical fits were available. Re-run with PINN enabled to create a checkpoint.",
                    "",
                ]
            )
        prediction_guide_text.setPlainText("\n".join(status_lines) + example)

    def _csv_tuple(text: str) -> Optional[Tuple[str, ...]]:
        values = tuple(
            item.strip() for item in str(text or "").split(",") if item.strip()
        )
        return values or None

    def current_publication_run_dir() -> Path:
        text = pub_run_edit.text().strip()
        if text:
            return Path(text)
        run_text = str(state.get("run_dir") or "").strip()
        if run_text:
            return Path(run_text)
        return Path(output_edit.text())

    def publication_config_from_widgets() -> PublicationFigureConfig:
        formats = ["svg"]
        if pub_pdf_check.isChecked():
            formats.append("pdf")
        if pub_png_check.isChecked():
            formats.append("png")
        if pub_tiff_check.isChecked():
            formats.append("tiff")
        return PublicationFigureConfig(
            width_mm=parse_float(pub_width_edit, "Figure width", 10.0),
            height_mm=parse_float(pub_height_edit, "Figure height", 10.0),
            dpi=max(72, parse_int(pub_dpi_edit, "DPI", 72)),
            font_family=pub_font_edit.text().strip() or "Arial, Helvetica, sans-serif",
            font_size_pt=parse_float(pub_font_size_edit, "Font size", 4.0),
            title_size_pt=max(
                parse_float(pub_font_size_edit, "Font size", 4.0) + 2.0, 6.0
            ),
            line_width_pt=parse_float(pub_line_width_edit, "Line width", 0.1),
            marker_size_pt=parse_float(pub_marker_size_edit, "Marker size", 0.1),
            show_grid=pub_grid_check.isChecked(),
            include_rejections=pub_include_rejections_check.isChecked(),
            predictive_only=pub_predictive_only_check.isChecked(),
            best_joint_only=pub_best_joint_check.isChecked(),
            output_formats=tuple(formats),
            title=pub_title_edit.text().strip(),
            x_label=pub_x_label_edit.text().strip() or "Time (s)",
            y_label=pub_y_label_edit.text().strip() or "Stress (MPa)",
            legend_title=pub_legend_title_edit.text().strip() or "Model",
            caption_note=pub_caption_edit.text().strip(),
            filename_prefix=pub_prefix_edit.text().strip() or "Fig",
            selected_curves=_csv_tuple(pub_curve_filter_edit.text()),
            selected_models=_csv_tuple(pub_model_filter_edit.text()),
        )

    def publication_spec_from_widgets(
        config: PublicationFigureConfig, data: Optional[Dict[str, Any]] = None
    ) -> PublicationFigureSpec:
        figure_type = str(pub_type_combo.currentData() or "stress_fit_all_curves")
        if figure_type == "complete_bundle":
            figure_type = "stress_fit_all_curves"
        filename = f"{config.filename_prefix}_{figure_type}"
        return PublicationFigureSpec(
            figure_type=figure_type,
            filename=filename,
            title=config.title,
            curve_ids=config.selected_curves,
            model_keys=config.selected_models,
        )

    def use_loaded_run_for_publication() -> None:
        run_text = str(state.get("run_dir") or "").strip()
        if not run_text:
            QMessageBox.information(
                window,
                "Publication figures",
                "Run the pipeline or load a run bundle first.",
            )
            return
        pub_run_edit.setText(run_text)

    def browse_publication_run() -> None:
        path = QFileDialog.getExistingDirectory(
            window, "Select run bundle", str(Path(output_edit.text()))
        )
        if path:
            pub_run_edit.setText(path)

    def render_publication_preview() -> None:
        try:
            run_dir = current_publication_run_dir()
            data = load_publication_figure_data(run_dir)
            config = publication_config_from_widgets()
            spec = publication_spec_from_widgets(config, data)
            svg_text = render_publication_figure_svg(data, spec, config)
        except Exception as exc:
            QMessageBox.critical(window, "Publication figure preview", str(exc))
            return
        pub_preview.set_svg(svg_text)
        pub_status.setText(f"Preview rendered from {run_dir}")
        set_active_stage("Publish")

    def _append_publication_manifest_rows(
        output_dir: Path, rows: Sequence[Sequence[Any]]
    ) -> None:
        if not rows:
            return
        manifest = output_dir / "figure_manifest.csv"
        existing: List[Dict[str, str]] = _read_csv_dicts(manifest)
        header = [
            "figure_id",
            "figure_type",
            "format",
            "path",
            "width_mm",
            "height_mm",
            "dpi",
        ]
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for row in existing:
                writer.writerow([row.get(key, "") for key in header])
            writer.writerows(rows)

    def export_svg_to_pdf_png_tiff(
        svg_path: Path, config: PublicationFigureConfig
    ) -> Tuple[List[Path], List[str]]:
        created: List[Path] = []
        warnings: List[str] = []
        formats = {item.lower() for item in config.output_formats}
        if formats == {"svg"}:
            return created, warnings
        if QSvgRenderer is None:
            return created, [
                "Qt SVG renderer is unavailable; only SVG masters were exported."
            ]
        renderer = QSvgRenderer(str(svg_path))
        if not renderer.isValid():
            return created, [f"SVG renderer could not load {svg_path.name}"]
        width_px = max(32, int(round(config.width_mm / 25.4 * config.dpi)))
        height_px = max(32, int(round(config.height_mm / 25.4 * config.dpi)))

        def raster_image() -> Any:
            image = QImage(
                width_px,
                height_px,
                (
                    QImage.Format.Format_ARGB32
                    if hasattr(QImage, "Format")
                    else QImage.Format_ARGB32
                ),
            )
            image.fill(QColor("#ffffff"))
            image.setDotsPerMeterX(int(config.dpi / 0.0254))
            image.setDotsPerMeterY(int(config.dpi / 0.0254))
            painter = QPainter(image)
            renderer.render(painter)
            painter.end()
            return image

        if "pdf" in formats:
            pdf_path = svg_path.with_suffix(".pdf")
            try:
                writer = QPdfWriter(str(pdf_path))
                writer.setResolution(config.dpi)
                if hasattr(writer, "setPageSizeMM"):
                    writer.setPageSizeMM(
                        QSizeF(float(config.width_mm), float(config.height_mm))
                    )
                painter = QPainter(writer)
                renderer.render(painter)
                painter.end()
                created.append(pdf_path)
            except Exception as exc:
                warnings.append(f"PDF export failed for {svg_path.name}: {exc}")
        image = None
        if "png" in formats or "tiff" in formats:
            try:
                image = raster_image()
            except Exception as exc:
                warnings.append(f"Raster export failed for {svg_path.name}: {exc}")
        if image is not None and "png" in formats:
            png_path = svg_path.with_suffix(".png")
            if image.save(str(png_path), "PNG"):
                created.append(png_path)
            else:
                warnings.append(f"PNG export failed for {svg_path.name}")
        if image is not None and "tiff" in formats:
            tiff_path = svg_path.with_suffix(".tiff")
            if image.save(str(tiff_path), "TIFF"):
                created.append(tiff_path)
            else:
                try:
                    from PIL import Image

                    png_tmp = svg_path.with_suffix(".png")
                    if not png_tmp.exists():
                        image.save(str(png_tmp), "PNG")
                    Image.open(png_tmp).save(tiff_path, dpi=(config.dpi, config.dpi))
                    created.append(tiff_path)
                except Exception as exc:
                    warnings.append(f"TIFF export failed for {svg_path.name}: {exc}")
        return created, warnings

    def export_publication_specs(specs: Sequence[PublicationFigureSpec]) -> None:
        try:
            run_dir = current_publication_run_dir()
            config = publication_config_from_widgets()
            result = export_publication_figure_bundle(run_dir, specs, config)
            extra_manifest_rows: List[List[Any]] = []
            warnings = list(result.warnings)
            for svg_path in result.files:
                converted, convert_warnings = export_svg_to_pdf_png_tiff(
                    svg_path, config
                )
                warnings.extend(convert_warnings)
                for out_path in converted:
                    extra_manifest_rows.append(
                        [
                            svg_path.stem,
                            svg_path.stem,
                            out_path.suffix.lstrip(".").lower(),
                            str(out_path),
                            config.width_mm,
                            config.height_mm,
                            config.dpi,
                        ]
                    )
            _append_publication_manifest_rows(result.output_dir, extra_manifest_rows)
        except Exception as exc:
            QMessageBox.critical(window, "Publication figure export", str(exc))
            return
        message = (
            f"Exported {len(result.files)} SVG master figure(s) to {result.output_dir}"
        )
        if warnings:
            message += "\n\nWarnings:\n" + "\n".join(warnings[:12])
        pub_status.setText(message)
        append_log(message.replace("\n", " "))
        set_active_stage("Publish")
        _open_path(result.output_dir)

    def export_selected_publication_figure() -> None:
        if str(pub_type_combo.currentData() or "") == "complete_bundle":
            export_complete_publication_bundle_gui()
            return
        try:
            config = publication_config_from_widgets()
            data = load_publication_figure_data(current_publication_run_dir())
            spec = publication_spec_from_widgets(config, data)
        except Exception as exc:
            QMessageBox.critical(window, "Publication figure export", str(exc))
            return
        export_publication_specs([spec])

    def export_complete_publication_bundle_gui() -> None:
        try:
            run_dir = current_publication_run_dir()
            config = publication_config_from_widgets()
            data = load_publication_figure_data(run_dir)
            specs = publication_figure_specs_for_bundle(data, config)
        except Exception as exc:
            QMessageBox.critical(window, "Publication figure export", str(exc))
            return
        export_publication_specs(specs)

    def reset_publication_preset() -> None:
        default = PublicationFigureConfig()
        pub_width_edit.setText(str(default.width_mm))
        pub_height_edit.setText(str(default.height_mm))
        pub_dpi_edit.setText(str(default.dpi))
        pub_font_edit.setText(default.font_family)
        pub_font_size_edit.setText(str(default.font_size_pt))
        pub_line_width_edit.setText(str(default.line_width_pt))
        pub_marker_size_edit.setText(str(default.marker_size_pt))
        pub_prefix_edit.setText(default.filename_prefix)
        pub_x_label_edit.setText(default.x_label)
        pub_y_label_edit.setText(default.y_label)
        pub_legend_title_edit.setText(default.legend_title)
        pub_grid_check.setChecked(default.show_grid)
        pub_include_rejections_check.setChecked(default.include_rejections)
        pub_predictive_only_check.setChecked(default.predictive_only)
        pub_best_joint_check.setChecked(default.best_joint_only)
        pub_pdf_check.setChecked("pdf" in default.output_formats)
        pub_png_check.setChecked("png" in default.output_formats)
        pub_tiff_check.setChecked("tiff" in default.output_formats)

    def save_publication_preset() -> None:
        path, _ = QFileDialog.getSaveFileName(
            window,
            "Save publication figure preset",
            str(Path.cwd() / "publication_figure_preset.json"),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            config = publication_config_from_widgets()
            payload = {
                **config.__dict__,
                "output_formats": list(config.output_formats),
                "palette": list(config.palette),
                "selected_curves": (
                    list(config.selected_curves) if config.selected_curves else None
                ),
                "selected_models": (
                    list(config.selected_models) if config.selected_models else None
                ),
            }
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(window, "Save publication preset", str(exc))

    def load_publication_preset() -> None:
        path, _ = QFileDialog.getOpenFileName(
            window,
            "Load publication figure preset",
            str(Path.cwd()),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            pub_width_edit.setText(str(payload.get("width_mm", pub_width_edit.text())))
            pub_height_edit.setText(
                str(payload.get("height_mm", pub_height_edit.text()))
            )
            pub_dpi_edit.setText(str(payload.get("dpi", pub_dpi_edit.text())))
            pub_font_edit.setText(str(payload.get("font_family", pub_font_edit.text())))
            pub_font_size_edit.setText(
                str(payload.get("font_size_pt", pub_font_size_edit.text()))
            )
            pub_line_width_edit.setText(
                str(payload.get("line_width_pt", pub_line_width_edit.text()))
            )
            pub_marker_size_edit.setText(
                str(payload.get("marker_size_pt", pub_marker_size_edit.text()))
            )
            pub_prefix_edit.setText(
                str(payload.get("filename_prefix", pub_prefix_edit.text()))
            )
            pub_x_label_edit.setText(
                str(payload.get("x_label", pub_x_label_edit.text()))
            )
            pub_y_label_edit.setText(
                str(payload.get("y_label", pub_y_label_edit.text()))
            )
            pub_legend_title_edit.setText(
                str(payload.get("legend_title", pub_legend_title_edit.text()))
            )
            pub_grid_check.setChecked(
                bool(payload.get("show_grid", pub_grid_check.isChecked()))
            )
            pub_include_rejections_check.setChecked(
                bool(
                    payload.get(
                        "include_rejections", pub_include_rejections_check.isChecked()
                    )
                )
            )
            pub_predictive_only_check.setChecked(
                bool(
                    payload.get(
                        "predictive_only", pub_predictive_only_check.isChecked()
                    )
                )
            )
            pub_best_joint_check.setChecked(
                bool(payload.get("best_joint_only", pub_best_joint_check.isChecked()))
            )
            formats = {str(item).lower() for item in payload.get("output_formats", [])}
            pub_pdf_check.setChecked("pdf" in formats)
            pub_png_check.setChecked("png" in formats)
            pub_tiff_check.setChecked("tiff" in formats)
        except Exception as exc:
            QMessageBox.critical(window, "Load publication preset", str(exc))

    def update_result_visuals() -> None:
        result = state.get("result")
        if result is None:
            update_bundle_visuals()
            return
        curve_id = result_curve_combo.currentText()
        curve = next(
            (item for item in result.curves if item.curve_id == curve_id), None
        )
        if curve is None:
            fit_plot.set_plot("Stress fit", "Time (s)", "Stress (MPa)", [])
            residual_plot.set_plot("Residuals", "Time (s)", "Residual (MPa)", [])
            update_prediction_table([])
            return
        colors = [
            "#1f77b4",
            "#d62728",
            "#2ca02c",
            "#9467bd",
            "#ff7f0e",
            "#17becf",
            "#8c564b",
        ]
        fits = [item for item in result.fit_results if item.curve_id == curve_id]
        pinn_by_key = {
            (item.curve_id, item.model_key): item for item in result.pinn_metrics
        }
        series = [
            {
                "label": "data",
                "x": curve.time_s,
                "y": curve.stress_mpa,
                "color": colors[0],
                "width": 2.0,
                "points": True,
            }
        ]
        for idx, item in enumerate(fits, start=1):
            pinn = pinn_by_key.get((item.curve_id, item.model_key))
            if not item.accepted:
                status = "fit fail"
            elif pinn is None or not pinn.evaluated:
                status = "pinn skipped"
            elif pinn.accepted:
                status = "joint ok"
            else:
                status = "pinn fail"
            series.append(
                {
                    "label": f"M{SIX_MODELS[item.model_key].number} {status}",
                    "x": curve.time_s,
                    "y": item.prediction_mpa,
                    "color": colors[idx % len(colors)],
                    "width": 1.8,
                    "dash": status != "joint ok",
                }
            )
        fit_plot.set_plot(
            f"{curve_id} stress relaxation", "Time (s)", "Stress (MPa)", series
        )

        selected_model = result_model_combo.currentData()
        residual_fits = (
            fits
            if not selected_model
            else [item for item in fits if item.model_key == selected_model]
        )
        residual_series = [
            {
                "label": f"M{SIX_MODELS[item.model_key].number}",
                "x": curve.time_s,
                "y": item.residual_mpa,
                "color": colors[(idx + 1) % len(colors)],
                "dash": not item.accepted,
            }
            for idx, item in enumerate(residual_fits)
        ]
        residual_plot.set_plot(
            f"{curve_id} model residuals",
            "Time (s)",
            "Model - data (MPa)",
            residual_series,
        )

        table_rows: List[List[Any]] = []
        for item in residual_fits:
            step = max(1, curve.time_s.size // 500)
            for t_val, data_val, pred_val, residual_val in zip(
                curve.time_s[::step],
                curve.stress_mpa[::step],
                item.prediction_mpa[::step],
                item.residual_mpa[::step],
            ):
                table_rows.append(
                    [
                        f"M{SIX_MODELS[item.model_key].number}",
                        _format_float(t_val, 8),
                        _format_float(data_val, 8),
                        _format_float(pred_val, 8),
                        _format_float(residual_val, 8),
                        item.accepted,
                    ]
                )
        update_prediction_table(table_rows[:2000])

        loss = load_loss_series(Path(result.run_dir))
        loss_plot.set_plot(
            "Universal PINN loss history",
            "Step",
            "Loss",
            [{"label": "loss", "x": loss["x"], "y": loss["y"], "color": "#7f3c8d"}],
        )
        update_prediction_guide()

    def update_bundle_visuals() -> None:
        predictions = state.get("bundle_predictions") or {}
        if not predictions:
            fit_plot.set_plot("Stress fit", "Time (s)", "Stress (MPa)", [])
            residual_plot.set_plot("Residuals", "Time (s)", "Residual (MPa)", [])
            update_prediction_table([])
            update_prediction_guide()
            return
        label = result_model_combo.currentData() or result_model_combo.currentText()
        if not label or label not in predictions:
            label = next(iter(predictions))
        rows = _read_csv_dicts(Path(predictions[label]))
        x_values = np.asarray(
            [float(row["time_s"]) for row in rows if row.get("time_s")], dtype=float
        )
        data_values = np.asarray(
            [
                float(row["stress_data_MPa"])
                for row in rows
                if row.get("stress_data_MPa")
            ],
            dtype=float,
        )
        pred_values = np.asarray(
            [
                float(row["stress_model_MPa"])
                for row in rows
                if row.get("stress_model_MPa")
            ],
            dtype=float,
        )
        residual_values = np.asarray(
            [float(row["residual_MPa"]) for row in rows if row.get("residual_MPa")],
            dtype=float,
        )
        fit_plot.set_plot(
            label,
            "Time (s)",
            "Stress (MPa)",
            [
                {
                    "label": "data",
                    "x": x_values,
                    "y": data_values,
                    "color": "#1f77b4",
                    "points": True,
                },
                {"label": "model", "x": x_values, "y": pred_values, "color": "#d62728"},
            ],
        )
        residual_plot.set_plot(
            label,
            "Time (s)",
            "Model - data (MPa)",
            [
                {
                    "label": "residual",
                    "x": x_values,
                    "y": residual_values,
                    "color": "#8c564b",
                }
            ],
        )
        update_prediction_table(
            [
                [
                    label,
                    row.get("time_s", ""),
                    row.get("stress_data_MPa", ""),
                    row.get("stress_model_MPa", ""),
                    row.get("residual_MPa", ""),
                    row.get("accepted", ""),
                ]
                for row in rows[:2000]
            ]
        )
        loss = load_loss_series(Path(state.get("run_dir") or "."))
        loss_plot.set_plot(
            "Universal PINN loss history",
            "Step",
            "Loss",
            [{"label": "loss", "x": loss["x"], "y": loss["y"], "color": "#7f3c8d"}],
        )
        update_prediction_guide()

    def on_done(result: Any) -> None:
        append_log(summarize_results(result))
        populate_results(result)
        set_running(False)
        add_history_entry("Completed", str(result.run_dir))
        try:
            _upsert_run_record(
                Path(output_edit.text()), _run_record_from_bundle(Path(result.run_dir))
            )
            refresh_archive()
        except Exception as exc:
            append_log(f"Archive update warning: {exc}")
        state["start_time"] = None
        run_pill.setText("Completed")
        update_dashboard_cards()

    def on_error(message: str) -> None:
        append_log(f"ERROR: {message}")
        status_label.setText("Error")
        progress_detail.setText("Check the run log for details")
        set_running(False)
        add_history_entry(f"Error: {message[:80]}", state.get("run_dir", ""))
        state["start_time"] = None
        run_pill.setText("Error")
        update_dashboard_cards()
        QMessageBox.critical(window, "Run failed", message)

    def on_cancelled() -> None:
        append_log("Run cancelled.")
        status_label.setText("Cancelled")
        progress_detail.setText("Cancelled")
        set_running(False)
        add_history_entry("Cancelled", state.get("run_dir", ""))
        state["start_time"] = None
        run_pill.setText("Cancelled")
        update_dashboard_cards()

    def start_run() -> None:
        thread = state.get("thread")
        if thread is not None and thread.isRunning():
            return
        try:
            cfg = build_config()
        except Exception as exc:
            QMessageBox.critical(window, "Invalid configuration", str(exc))
            return
        log_text.clear()
        append_log("--- Starting publication pipeline ---")
        state["result"] = None
        state["bundle_predictions"] = {}
        state["run_dir"] = ""
        state["start_time"] = time.time()
        run_pill.setText("Running")
        set_running(True)
        tabs.setCurrentWidget(monitor_tab)
        thread = QThread()
        worker = PipelineWorker(cfg)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.log.connect(append_log)
        worker.done.connect(on_done)
        worker.error.connect(on_error)
        worker.cancelled.connect(on_cancelled)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: state.update({"thread": None, "worker": None}))
        state["thread"] = thread
        state["worker"] = worker
        thread.start()

    def cancel_run() -> None:
        worker = state.get("worker")
        if worker is not None:
            worker.request_cancel()
            append_log(
                "Cancel requested. The current optimizer step will finish first."
            )
            cancel_button.setEnabled(False)

    def browse_workbook() -> None:
        path, _ = QFileDialog.getOpenFileName(
            window,
            "Select supplementary workbook",
            str(Path(workbook_edit.text()).parent),
            "Excel Workbooks (*.xlsx);;All Files (*)",
        )
        if path:
            workbook_edit.setText(path)

    def browse_output() -> None:
        path = QFileDialog.getExistingDirectory(
            window, "Select output root", output_edit.text()
        )
        if path:
            output_edit.setText(path)
            refresh_archive()

    def open_current_run() -> None:
        run_dir = state.get("run_dir")
        if run_dir:
            _open_path(Path(run_dir))

    def open_selected_history() -> None:
        row = history_table.currentRow()
        if row < 0:
            return
        item = history_table.item(row, 6)
        if item and item.text():
            _open_path(Path(item.text()))

    def open_current_figure() -> None:
        run_dir = state.get("run_dir")
        curve_id = result_curve_combo.currentText()
        if not run_dir or not curve_id:
            return
        figure = Path(run_dir) / "figures" / f"{curve_id}_models.svg"
        if figure.exists():
            _open_path(figure)

    def gather_configuration() -> Dict[str, Any]:
        return {
            "workbook_path": workbook_edit.text(),
            "output_root": output_edit.text(),
            "solver_profile": solver_preset_combo.currentText(),
            "seed": seed_edit.text(),
            "device": device_edit.currentText(),
            "max_fit_points": max_fit_points_edit.text(),
            "fit_starts": fit_starts_edit.text(),
            "fit_adam_steps": fit_adam_edit.text(),
            "fit_lbfgs_iter": fit_lbfgs_edit.text(),
            "pinn_points_per_fit": pinn_points_edit.text(),
            "pinn_adam_steps": pinn_adam_edit.text(),
            "pinn_lbfgs_iter": pinn_lbfgs_edit.text(),
            "pinn_residual_finetune_steps": pinn_finetune_edit.text(),
            "skip_pinn": skip_pinn_check.isChecked(),
            "strict_optional_environment": strict_env_check.isChecked(),
            "selected_curves": list(selected_curve_ids() or []),
            "selected_models": list(selected_model_keys()),
            "run_notes": notes_text.toPlainText(),
            "qt_style": app.style().objectName(),
        }

    def apply_configuration(payload: Dict[str, Any]) -> None:
        workbook_edit.setText(str(payload.get("workbook_path", workbook_edit.text())))
        output_edit.setText(str(payload.get("output_root", output_edit.text())))
        solver_preset_combo.setCurrentText(
            str(payload.get("solver_profile", solver_preset_combo.currentText()))
        )
        seed_edit.setText(str(payload.get("seed", seed_edit.text())))
        device_edit.setCurrentText(
            str(payload.get("device", device_edit.currentText()))
        )
        max_fit_points_edit.setText(
            str(payload.get("max_fit_points", max_fit_points_edit.text()))
        )
        fit_starts_edit.setText(str(payload.get("fit_starts", fit_starts_edit.text())))
        fit_adam_edit.setText(str(payload.get("fit_adam_steps", fit_adam_edit.text())))
        fit_lbfgs_edit.setText(
            str(payload.get("fit_lbfgs_iter", fit_lbfgs_edit.text()))
        )
        pinn_points_edit.setText(
            str(payload.get("pinn_points_per_fit", pinn_points_edit.text()))
        )
        pinn_adam_edit.setText(
            str(payload.get("pinn_adam_steps", pinn_adam_edit.text()))
        )
        pinn_lbfgs_edit.setText(
            str(payload.get("pinn_lbfgs_iter", pinn_lbfgs_edit.text()))
        )
        pinn_finetune_edit.setText(
            str(payload.get("pinn_residual_finetune_steps", pinn_finetune_edit.text()))
        )
        skip_pinn_check.setChecked(
            bool(payload.get("skip_pinn", skip_pinn_check.isChecked()))
        )
        strict_env_check.setChecked(
            bool(
                payload.get("strict_optional_environment", strict_env_check.isChecked())
            )
        )
        notes_text.setPlainText(str(payload.get("run_notes", "")))
        selected_models = set(payload.get("selected_models") or MODEL_KEYS)
        for key, check in model_checks.items():
            check.setChecked(key in selected_models)
        style_name = payload.get("qt_style")
        if style_name:
            app.setStyle(str(style_name))
        update_dashboard_cards()
        try:
            load_workbook(payload.get("selected_curves") or None)
        except Exception:
            pass

    def load_config_file() -> None:
        path, _ = QFileDialog.getOpenFileName(
            window,
            "Load configuration",
            str(Path.cwd()),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.critical(window, "Load configuration", str(exc))
            return
        apply_configuration(payload)

    def save_config_file() -> None:
        path, _ = QFileDialog.getSaveFileName(
            window,
            "Save configuration",
            str(Path.cwd() / "journal_pinn_config.json"),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(gather_configuration(), indent=2), encoding="utf-8"
            )
        except Exception as exc:
            QMessageBox.critical(window, "Save configuration", str(exc))

    def load_run_bundle_from_path(run_dir: Path) -> None:
        run_dir = Path(run_dir)
        if not run_dir.exists():
            QMessageBox.warning(
                window, "Load run bundle", f"Run bundle does not exist:\n{run_dir}"
            )
            return
        state["result"] = None
        state["run_dir"] = str(run_dir)
        pub_run_edit.setText(str(run_dir))
        state["bundle_predictions"] = {
            item.stem: item for item in sorted((run_dir / "predictions").glob("*.csv"))
        }
        fit_rows = _read_csv_dicts(run_dir / "fit_parameters.csv")
        pinn_rows = _read_csv_dicts(run_dir / "pinn_metrics.csv")
        joint_rows = _read_csv_dicts(run_dir / "joint_acceptance.csv")
        success_rows = _read_csv_dicts(run_dir / "publication_success.csv")
        readiness_rows = _read_csv_dicts(run_dir / "publication_readiness.csv")
        diagnostics_rows = _read_csv_dicts(run_dir / "fit_diagnostics.csv")
        fit_by_key = {
            (row.get("curve_id", ""), row.get("model_key", "")): row for row in fit_rows
        }
        pinn_by_key = {
            (row.get("curve_id", ""), row.get("model_key", "")): row
            for row in pinn_rows
        }
        if not joint_rows:
            joint_rows = []
            for row in fit_rows:
                key = (row.get("curve_id", ""), row.get("model_key", ""))
                pinn = pinn_by_key.get(key, {})
                fit_ok = _truthy(row.get("accepted", ""))
                evaluated = _truthy(pinn.get("evaluated", "true" if pinn else ""))
                pinn_ok = _truthy(pinn.get("accepted", ""))
                joint_rows.append(
                    {
                        "curve_id": key[0],
                        "model_key": key[1],
                        "fit_accepted": str(fit_ok),
                        "pinn_evaluated": str(evaluated and fit_ok),
                        "pinn_accepted": str(pinn_ok and evaluated),
                        "joint_accepted": str(fit_ok and pinn_ok and evaluated),
                        "joint_reason": (
                            "accepted"
                            if fit_ok and pinn_ok and evaluated
                            else (
                                pinn.get("reason") if fit_ok else row.get("reason", "")
                            )
                        ),
                    }
                )
        set_table(
            joint_metrics_table,
            [
                "curve",
                "model",
                "fit accepted",
                "PINN evaluated",
                "PINN accepted",
                "joint accepted",
                "reason",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("fit_accepted", ""),
                    row.get("pinn_evaluated", row.get("evaluated", "")),
                    row.get("pinn_accepted", row.get("accepted", "")),
                    row.get("joint_accepted", ""),
                    row.get("joint_reason", row.get("reason", "")),
                ]
                for row in joint_rows
            ),
        )
        if not readiness_rows:
            readiness_rows = []
            for row in joint_rows:
                joint_ok = _truthy(row.get("joint_accepted", ""))
                fit_ok = _truthy(row.get("fit_accepted", ""))
                status = (
                    "predictive_model_ready"
                    if joint_ok
                    else (
                        "rejected_model_ready_for_publication"
                        if not fit_ok
                        else "pinn_not_ready"
                    )
                )
                readiness_rows.append(
                    {
                        "curve_id": row.get("curve_id", ""),
                        "model_key": row.get("model_key", ""),
                        "ready_for_publication": str(joint_ok or not fit_ok),
                        "predictive_use": str(joint_ok),
                        "fit_accepted": row.get("fit_accepted", ""),
                        "pinn_evaluated": row.get("pinn_evaluated", ""),
                        "pinn_accepted": row.get("pinn_accepted", ""),
                        "joint_accepted": row.get("joint_accepted", ""),
                        "publication_status": status,
                        "publication_reason": row.get("joint_reason", ""),
                        "diagnostic_warnings": "",
                        "diagnostic_notes": "",
                    }
                )
        set_table(
            readiness_table,
            [
                "curve",
                "model",
                "ready",
                "predictive use",
                "fit accepted",
                "PINN evaluated",
                "PINN accepted",
                "joint",
                "status",
                "reason",
                "warnings",
                "diagnostic notes",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("ready_for_publication", ""),
                    row.get("predictive_use", ""),
                    row.get("fit_accepted", ""),
                    row.get("pinn_evaluated", ""),
                    row.get("pinn_accepted", ""),
                    row.get("joint_accepted", ""),
                    row.get("publication_status", ""),
                    row.get("publication_reason", ""),
                    row.get("diagnostic_warnings", ""),
                    row.get("diagnostic_notes", ""),
                ]
                for row in readiness_rows
            ),
        )
        if not success_rows:
            success_rows = []
            for row in joint_rows:
                joint_ok = _truthy(row.get("joint_accepted", ""))
                fit_ok = _truthy(row.get("fit_accepted", ""))
                success_class = (
                    "predictive_success"
                    if joint_ok
                    else (
                        "successful_rejection_finding"
                        if not fit_ok
                        else "incomplete_benchmark"
                    )
                )
                success_rows.append(
                    {
                        "curve_id": row.get("curve_id", ""),
                        "model_key": row.get("model_key", ""),
                        "benchmark_success": str(joint_ok or not fit_ok),
                        "predictive_success": str(joint_ok),
                        "rejection_success": str(not fit_ok),
                        "success_class": success_class,
                        "success_claim": row.get("joint_reason", ""),
                        "fit_accepted": row.get("fit_accepted", ""),
                        "pinn_accepted": row.get("pinn_accepted", ""),
                        "diagnostic_warnings": "",
                    }
                )
        set_table(
            success_table,
            [
                "curve",
                "model",
                "benchmark",
                "predictive",
                "rejection",
                "class",
                "claim",
                "fit accepted",
                "PINN accepted",
                "warnings",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("benchmark_success", ""),
                    row.get("predictive_success", ""),
                    row.get("rejection_success", ""),
                    row.get("success_class", ""),
                    row.get("success_claim", ""),
                    row.get("fit_accepted", ""),
                    row.get("pinn_accepted", ""),
                    row.get("diagnostic_warnings", ""),
                ]
                for row in success_rows
            ),
        )
        set_table(
            fit_metrics_table,
            [
                "curve",
                "model",
                "accepted",
                "admissible",
                "R2",
                "RMSE MPa",
                "max abs MPa",
                "reason",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("accepted", ""),
                    row.get("admissible", ""),
                    row.get("r2", ""),
                    row.get("rmse_mpa", ""),
                    row.get("max_abs_mpa", ""),
                    row.get("reason", ""),
                ]
                for row in fit_rows
            ),
        )
        set_table(
            diagnostics_table,
            [
                "curve",
                "model",
                "n",
                "k",
                "AICc",
                "BIC",
                "lag1",
                "Durbin-Watson",
                "runs z",
                "|long slope|",
                "bound dist",
                "warnings",
                "diagnostic notes",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("n_points", ""),
                    row.get("parameter_count", ""),
                    row.get("aicc", ""),
                    row.get("bic", ""),
                    row.get("residual_lag1", ""),
                    row.get("durbin_watson", ""),
                    row.get("runs_z", ""),
                    row.get("long_time_rate_slope_abs", ""),
                    row.get("nearest_parameter_bound_fraction", ""),
                    row.get("publication_warnings", ""),
                    row.get("diagnostic_notes", ""),
                ]
                for row in diagnostics_rows
            ),
        )
        set_table(
            pinn_metrics_table,
            [
                "curve",
                "model",
                "evaluated",
                "accepted",
                "fit accepted",
                "joint",
                "RMSE MPa",
                "max abs MPa",
                "residual RMS",
                "reason",
            ],
            (
                [
                    row.get("curve_id", ""),
                    row.get("model_key", ""),
                    row.get("evaluated", ""),
                    row.get("accepted", ""),
                    row.get(
                        "fit_accepted",
                        fit_by_key.get(
                            (row.get("curve_id", ""), row.get("model_key", "")), {}
                        ).get("accepted", ""),
                    ),
                    row.get("joint_accepted", ""),
                    row.get("rmse_to_model_mpa", ""),
                    row.get("max_abs_to_model_mpa", ""),
                    row.get("residual_rms_norm", ""),
                    row.get("reason", ""),
                ]
                for row in pinn_rows
            ),
        )
        result_curve_combo.blockSignals(True)
        result_curve_combo.clear()
        curve_ids = sorted(
            {label.split("_paper_model_")[0] for label in state["bundle_predictions"]}
        )
        for curve_id in curve_ids:
            result_curve_combo.addItem(curve_id)
        result_curve_combo.blockSignals(False)
        result_model_combo.blockSignals(True)
        result_model_combo.clear()
        for label in state["bundle_predictions"]:
            result_model_combo.addItem(label, label)
        result_model_combo.blockSignals(False)
        summary_payload = _read_json_dict(run_dir / "run_summary.json")
        if summary_payload:
            result_summary.setText(
                "\n".join(
                    [
                        f"Loaded run bundle: {run_dir}",
                        f"Successful benchmark classifications: {summary_payload.get('benchmark_success_total', 0)}/{summary_payload.get('model_fit_total', 0)}",
                        f"Predictive successes: {summary_payload.get('predictive_success_total', 0)}/{summary_payload.get('model_fit_total', 0)}",
                        f"Successful rejection findings: {summary_payload.get('rejection_success_total', 0)}/{summary_payload.get('model_fit_total', 0)}",
                        f"Analytical model fits accepted: {summary_payload.get('model_fit_accepted', 0)}/{summary_payload.get('model_fit_total', 0)}",
                        f"PINN reproductions accepted among evaluated fits: {summary_payload.get('pinn_accepted', 0)}/{summary_payload.get('pinn_evaluated', 0)}",
                        f"Joint accepted for publication: {summary_payload.get('joint_accepted', 0)}/{summary_payload.get('model_fit_total', 0)}",
                        f"PINN skipped because analytical fit was rejected or unavailable: {summary_payload.get('pinn_skipped_invalid_fit', 0)}",
                        "Publication readiness: "
                        f"{summary_payload.get('publication_ready_total', 0)}/{summary_payload.get('model_fit_total', 0)} ready, "
                        f"{summary_payload.get('predictive_ready_total', 0)} predictive, "
                        f"{summary_payload.get('rejected_model_ready_total', 0)} ready as rejected",
                    ]
                )
            )
        else:
            record = _run_record_from_bundle(run_dir)
            result_summary.setText(
                f"Loaded run bundle: {run_dir}\n{record.get('summary', '')}"
            )
        open_run_button.setEnabled(True)
        update_bundle_visuals()
        run_pill.setText("Loaded")
        update_dashboard_cards()
        set_active_stage("Review")
        tabs.setCurrentWidget(results_tab)

    def load_run_bundle() -> None:
        path = QFileDialog.getExistingDirectory(
            window, "Select run bundle", str(Path(output_edit.text()))
        )
        if path:
            load_run_bundle_from_path(Path(path))

    def refresh_archive() -> None:
        output_root = Path(output_edit.text())
        records = _scan_run_records(output_root)
        state["archive_records"] = records
        set_table(
            archive_table,
            [
                "Run",
                "Created",
                "Status",
                "Curves",
                "Benchmark",
                "Predictive",
                "Rejected",
                "Fits",
                "PINN",
                "Joint",
                "Ready",
                "Caveats",
                "Device",
                "Predictions",
                "Notes",
                "Path",
            ],
            (
                [
                    record.get("run_id", ""),
                    record.get("created", ""),
                    record.get("status", ""),
                    len(record.get("curves") or []),
                    f"{record.get('benchmark_success', 0)}/{record.get('fit_total', 0)}",
                    record.get("predictive_success", 0),
                    record.get("rejection_success", 0),
                    f"{record.get('fit_accepted', 0)}/{record.get('fit_total', 0)}",
                    f"{record.get('pinn_accepted', 0)}/{record.get('pinn_evaluated', record.get('pinn_total', 0))}",
                    f"{record.get('joint_accepted', 0)}/{record.get('fit_total', 0)}",
                    f"{record.get('publication_ready', 0)}/{record.get('fit_total', 0)}",
                    record.get("publication_caveats", 0),
                    record.get("device", ""),
                    record.get("prediction_files", 0),
                    "yes" if str(record.get("notes", "")).strip() else "",
                    record.get("run_dir", ""),
                ]
                for record in records
            ),
        )
        archive_status.setText(f"{len(records)} stored run bundle(s) in {output_root}")
        if records and archive_table.currentRow() < 0:
            archive_table.selectRow(0)
        update_archive_detail()

    def selected_archive_record() -> Optional[Dict[str, Any]]:
        row = archive_table.currentRow()
        if row < 0:
            return None
        path_item = archive_table.item(row, 15)
        if path_item is None:
            return None
        target = str(Path(path_item.text()).resolve())
        for record in state.get("archive_records", []):
            if str(Path(record.get("run_dir", "")).resolve()) == target:
                return record
        return None

    def update_archive_detail() -> None:
        record = selected_archive_record()
        if record is None:
            archive_detail.setPlainText("No stored run selected.")
            return
        archive_detail.setPlainText(
            "\n".join(
                [
                    f"Run: {record.get('run_id', '')}",
                    f"Created: {record.get('created', '')}",
                    f"Status: {record.get('status', '')}",
                    f"Directory: {record.get('run_dir', '')}",
                    f"Summary: {record.get('summary', '')}",
                    f"Benchmark success: {record.get('benchmark_success', 0)}/{record.get('fit_total', 0)}",
                    f"Predictive success: {record.get('predictive_success', 0)}/{record.get('fit_total', 0)}",
                    f"Rejection success: {record.get('rejection_success', 0)}",
                    f"Publication readiness: ready={record.get('publication_ready', 0)}/{record.get('fit_total', 0)}, "
                    f"predictive={record.get('publication_predictive_ready', 0)}, "
                    f"ready as rejected={record.get('publication_rejected_ready', 0)}, "
                    f"with caveats={record.get('publication_caveats', 0)}, "
                    f"not ready={record.get('publication_not_ready', 0)}",
                    f"Device: {record.get('device', '')} {record.get('device_name', '')}".strip(),
                    f"Curves: {', '.join(record.get('curves') or [])}",
                    f"Models: {', '.join(record.get('models') or [])}",
                    "",
                    "Notes:",
                    str(record.get("notes", "") or ""),
                ]
            )
        )

    def load_selected_archive_run() -> None:
        record = selected_archive_record()
        if record is None:
            QMessageBox.information(window, "Run archive", "Select a stored run first.")
            return
        load_run_bundle_from_path(Path(record.get("run_dir", "")))

    def open_selected_archive_run() -> None:
        record = selected_archive_record()
        if record is not None:
            _open_path(Path(record.get("run_dir", "")))

    def delete_selected_archive_run() -> None:
        record = selected_archive_record()
        if record is None:
            QMessageBox.information(window, "Run archive", "Select a stored run first.")
            return
        run_dir = Path(record.get("run_dir", ""))
        question = (
            "Delete this stored run bundle?\n\n"
            f"{run_dir}\n\n"
            "This removes the exported data, metrics, figures, predictions, checkpoint, and archive entry."
        )
        answer = QMessageBox.question(window, "Delete stored run", question)
        yes_value = (
            QMessageBox.StandardButton.Yes
            if hasattr(QMessageBox, "StandardButton")
            else QMessageBox.Yes
        )
        if answer != yes_value:
            return
        try:
            _delete_run_bundle(Path(output_edit.text()), run_dir)
        except Exception as exc:
            QMessageBox.critical(window, "Delete stored run", str(exc))
            return
        if (
            state.get("run_dir")
            and Path(state["run_dir"]).resolve() == run_dir.resolve()
        ):
            state["run_dir"] = ""
            state["result"] = None
            state["bundle_predictions"] = {}
            result_summary.setText("Deleted selected run bundle.")
            update_bundle_visuals()
            open_run_button.setEnabled(False)
        refresh_archive()
        append_log(f"Deleted stored run bundle: {run_dir}")

    def populate_equation_metadata() -> None:
        set_table(
            equation_table,
            ["number", "key", "label", "family", "known limitation"],
            (
                [
                    model.number,
                    key,
                    _model_title(model),
                    model.family,
                    model.known_limitation,
                ]
                for key, model in SIX_MODELS.items()
            ),
        )
        if equation_table.rowCount() > 0:
            equation_table.selectRow(0)

    def update_equation_detail() -> None:
        row = equation_table.currentRow()
        if row < 0:
            return
        key_item = equation_table.item(row, 1)
        if key_item is None:
            return
        key = key_item.text()
        model = SIX_MODELS.get(key)
        if model is None:
            return
        equation_detail.setHtml(_equation_detail_html(key, model))
        set_table(
            param_table,
            ["parameter", "lower", "upper", "default", "scale"],
            (
                [
                    spec.name,
                    _format_float(spec.lower, 8),
                    _format_float(spec.upper, 8),
                    _format_float(spec.default, 8),
                    "log" if spec.log_scale else "linear",
                ]
                for spec in model.parameter_specs
            ),
        )

    def populate_plugin_catalog() -> None:
        items: List[Dict[str, Any]] = []
        if relaxation_catalog is not None:
            try:
                items = list(relaxation_catalog())
            except Exception:
                items = []
        set_table(
            plugin_table,
            ["id", "key", "kind", "params", "state", "damage", "description"],
            (
                [
                    "" if item.get("id") is None else item.get("id"),
                    item.get("key", ""),
                    item.get("kind", ""),
                    ", ".join(item.get("params") or []),
                    ", ".join(item.get("state") or []),
                    item.get("needs_damage", ""),
                    item.get("doc", ""),
                ]
                for item in items
            ),
        )
        if plugin_table.rowCount() > 0:
            plugin_table.selectRow(0)
        else:
            plugin_detail.setPlainText("No relaxation plugin catalog is available.")

    def update_plugin_detail() -> None:
        row = plugin_table.currentRow()
        if row < 0:
            return
        values = [
            plugin_table.item(row, col).text() if plugin_table.item(row, col) else ""
            for col in range(plugin_table.columnCount())
        ]
        plugin_detail.setPlainText(
            "\n".join(
                [
                    f"ID: {values[0]}",
                    f"Key: {values[1]}",
                    f"Kind: {values[2]}",
                    f"Parameters: {values[3] or 'none'}",
                    f"State variables: {values[4] or 'none'}",
                    f"Needs damage: {values[5]}",
                    "",
                    values[6],
                ]
            )
        )

    def update_clock() -> None:
        clock_label.setText(datetime.now().strftime("%H:%M:%S"))
        if state.get("start_time"):
            elapsed = max(0, int(time.time() - float(state["start_time"])))
            elapsed_label.setText(f"Elapsed: {elapsed // 60:02d}:{elapsed % 60:02d}")
        else:
            elapsed_label.setText("Elapsed: 00:00")

    def add_menu_action(
        menu: Any,
        label: str,
        callback: Any,
        checkable: bool = False,
        checked: bool = False,
    ) -> Any:
        action = QAction(label, window)
        action.setCheckable(checkable)
        action.setChecked(checked)
        action.triggered.connect(callback)
        menu.addAction(action)
        return action

    menubar = window.menuBar()
    file_menu = menubar.addMenu("File")
    add_menu_action(file_menu, "Load Configuration...", load_config_file)
    add_menu_action(file_menu, "Save Configuration...", save_config_file)
    file_menu.addSeparator()
    add_menu_action(file_menu, "Load Run Bundle...", load_run_bundle)
    add_menu_action(file_menu, "Open Run Folder", open_current_run)
    file_menu.addSeparator()
    add_menu_action(file_menu, "Exit", window.close)

    view_menu = menubar.addMenu("View")
    for style_name in QStyleFactory.keys():
        add_menu_action(
            view_menu,
            style_name,
            lambda _checked=False, name=style_name: app.setStyle(name),
        )

    help_menu = menubar.addMenu("Help")
    add_menu_action(
        help_menu,
        "About",
        lambda: QMessageBox.information(
            window,
            "About",
            "Stress Relaxation Universal PINN\nQt dashboard for workbook import, six-model fitting, PINN training, monitoring, and result review.",
        ),
    )

    workbook_browse.clicked.connect(browse_workbook)
    output_browse.clicked.connect(browse_output)
    load_button.clicked.connect(lambda: load_workbook())
    curve_select_all.clicked.connect(
        lambda: [check.setChecked(True) for check in curve_checks.values()]
    )
    curve_clear.clicked.connect(
        lambda: [check.setChecked(False) for check in curve_checks.values()]
    )
    curve_filter_edit.textChanged.connect(lambda _text: filter_curve_checks())
    curve_st.clicked.connect(lambda: select_curve_condition("ST"))
    curve_ua.clicked.connect(lambda: select_curve_condition("UA"))
    curve_pa.clicked.connect(lambda: select_curve_condition("PA"))
    curve_oa.clicked.connect(lambda: select_curve_condition("OA"))
    preview_curve_combo.currentTextChanged.connect(lambda _text: update_curve_preview())
    model_select_all.clicked.connect(
        lambda: [check.setChecked(True) for check in model_checks.values()]
    )
    model_clear.clicked.connect(
        lambda: [check.setChecked(False) for check in model_checks.values()]
    )
    model_power_law.clicked.connect(lambda: select_model_family("power"))
    model_log.clicked.connect(lambda: select_model_family("log"))
    for check in model_checks.values():
        check.toggled.connect(
            lambda _checked=False: (
                update_dashboard_cards(),
                update_dataset_intelligence(),
            )
        )
    device_edit.currentTextChanged.connect(lambda _text: update_dashboard_cards())
    solver_preset_combo.currentTextChanged.connect(apply_solver_preset)
    refresh_preview_button.clicked.connect(populate_curve_tables)
    sample_curve_combo.currentTextChanged.connect(populate_sample_table)
    run_button.clicked.connect(start_run)
    cancel_button.clicked.connect(cancel_run)
    open_run_button.clicked.connect(open_current_run)
    close_button.clicked.connect(window.close)
    open_history_button.clicked.connect(open_selected_history)
    archive_refresh_button.clicked.connect(refresh_archive)
    archive_load_button.clicked.connect(load_selected_archive_run)
    archive_open_button.clicked.connect(open_selected_archive_run)
    archive_delete_button.clicked.connect(delete_selected_archive_run)
    archive_table.itemSelectionChanged.connect(update_archive_detail)
    archive_table.doubleClicked.connect(lambda _idx: load_selected_archive_run())
    tabs.currentChanged.connect(lambda _idx: update_stage_from_tab())
    result_curve_combo.currentTextChanged.connect(
        lambda _text: (refresh_model_combo(), update_result_visuals())
    )
    result_model_combo.currentIndexChanged.connect(lambda _idx: update_result_visuals())
    refresh_results_button.clicked.connect(update_result_visuals)
    open_figure_button.clicked.connect(open_current_figure)
    load_bundle_button.clicked.connect(load_run_bundle)
    pub_run_button.clicked.connect(use_loaded_run_for_publication)
    pub_browse_button.clicked.connect(browse_publication_run)
    pub_render_button.clicked.connect(render_publication_preview)
    pub_export_selected_button.clicked.connect(export_selected_publication_figure)
    pub_export_bundle_button.clicked.connect(export_complete_publication_bundle_gui)
    pub_save_preset_button.clicked.connect(save_publication_preset)
    pub_load_preset_button.clicked.connect(load_publication_preset)
    pub_reset_preset_button.clicked.connect(reset_publication_preset)
    equation_table.itemSelectionChanged.connect(update_equation_detail)
    plugin_table.itemSelectionChanged.connect(update_plugin_detail)

    populate_equation_metadata()
    populate_plugin_catalog()
    set_table(
        history_table,
        ["#", "Start", "Curves", "Models", "Status", "Elapsed", "Run directory"],
        [],
    )
    set_table(
        archive_table,
        [
            "Run",
            "Created",
            "Status",
            "Curves",
            "Benchmark",
            "Predictive",
            "Rejected",
            "Fits",
            "PINN",
            "Joint",
            "Ready",
            "Caveats",
            "Device",
            "Predictions",
            "Notes",
            "Path",
        ],
        [],
    )
    set_table(
        joint_metrics_table,
        [
            "curve",
            "model",
            "fit accepted",
            "PINN evaluated",
            "PINN accepted",
            "joint accepted",
            "reason",
        ],
        [],
    )
    set_table(
        success_table,
        [
            "curve",
            "model",
            "benchmark",
            "predictive",
            "rejection",
            "class",
            "claim",
            "fit accepted",
            "PINN accepted",
            "warnings",
        ],
        [],
    )
    set_table(
        readiness_table,
        [
            "curve",
            "model",
            "ready",
            "predictive use",
            "fit accepted",
            "PINN evaluated",
            "PINN accepted",
            "joint",
            "status",
            "reason",
            "warnings",
            "diagnostic notes",
        ],
        [],
    )
    set_table(
        fit_metrics_table,
        [
            "curve",
            "model",
            "accepted",
            "admissible",
            "R2",
            "RMSE MPa",
            "max abs MPa",
            "reason",
        ],
        [],
    )
    set_table(
        diagnostics_table,
        [
            "curve",
            "model",
            "n",
            "k",
            "AICc",
            "BIC",
            "lag1",
            "Durbin-Watson",
            "runs z",
            "|long slope|",
            "bound dist",
            "warnings",
            "diagnostic notes",
        ],
        [],
    )
    set_table(
        pinn_metrics_table,
        [
            "curve",
            "model",
            "evaluated",
            "accepted",
            "fit accepted",
            "joint",
            "RMSE MPa",
            "max abs MPa",
            "residual RMS",
            "reason",
        ],
        [],
    )
    set_table(
        prediction_table,
        [
            "model",
            "time_s",
            "stress_data_MPa",
            "stress_model_MPa",
            "residual_MPa",
            "accepted",
        ],
        [],
    )
    prediction_guide_text.setPlainText(
        "Run the pipeline or load a run bundle to see checkpoint-based prediction instructions."
    )
    fit_plot.set_plot("Stress fit", "Time (s)", "Stress (MPa)", [])
    residual_plot.set_plot("Residuals", "Time (s)", "Residual (MPa)", [])
    loss_plot.set_plot("Universal PINN loss history", "Step", "Loss", [])

    timer = QTimer(window)
    timer.timeout.connect(update_clock)
    timer.start(1000)

    load_workbook(config0.curve_ids)
    refresh_archive()
    window.show()
    if hasattr(app, "exec"):
        app.exec()
    else:
        app.exec_()


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.run:
        return run_cli(args)
    cfg = config_from_args(args)
    try:
        launch_gui(cfg)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
