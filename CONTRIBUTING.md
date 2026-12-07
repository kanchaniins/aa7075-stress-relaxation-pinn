# Contributing to Stress-Relaxation PINN Studio

Thank you for your interest in contributing!

## Development Setup

1. Fork the repository and create a branch from `main`.
2. Create a virtual environment and install core + dev dependencies:
   ```bash
   python -m venv .venv
   pip install -e ".[dev]"
   ```
3. Run the automated test suite before opening a pull request:
   ```bash
   pytest
   ```

## Guidelines

- Keep `journal_pinn_core.py` functional without requiring `pandas`, `scipy`, or `matplotlib` at import time so headless CLI runs remain portable.
- Do not commit `.venv/`, `journal_runs/`, `*.pt` checkpoints, or third-party `.xlsx` datasets.
- By submitting a pull request, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE).
