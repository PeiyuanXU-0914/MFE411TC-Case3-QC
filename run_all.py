"""
run_all.py
----------
One-click end-to-end execution script for MFE411TC Case 3 (Dry Etching
E-SD-Damage Analysis).

Runs all six pipeline stages sequentially using the active Python interpreter:
    1. src/01_eda_audit.py            -> Data audit tables & JSON summaries
    2. src/02_data_cleaning.py        -> Cleaning, collinearity pruning & EDA plots
    3. src/03_baseline_linear.py      -> Leakage-free linear baselines (Ridge & Lasso)
    4. src/04_advanced_models.py      -> Decision Tree, RF, LightGBM & ablations
    5. src/05_shap_interpretability.py -> SHAP attributions, dependence plots & NG rules
    6. src/06_qc_validation.py         -> Controlled transfer and fixed inspection budgets

Usage:
    .venv/Scripts/python.exe run_all.py
    .venv/Scripts/python.exe run_all.py --data path/to/Etch.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(script_path: Path, extra_args: list[str] | None = None) -> None:
    """Execute a pipeline step as a subprocess and fail fast on any non-zero exit."""
    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    """Run all six stages of the Case 3 analytical pipeline."""
    project_root = Path(__file__).resolve().parent
    src_dir = project_root / "src"

    parser = argparse.ArgumentParser(description="Run full Case 3 Etch analysis pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional path to raw Etch.csv (defaults to relative scenario pack path).",
    )
    args = parser.parse_args()
    data_args = ["--data", str(args.data)] if args.data else []

    steps = [
        (src_dir / "01_eda_audit.py", data_args),
        (src_dir / "02_data_cleaning.py", data_args),
        (src_dir / "03_baseline_linear.py", []),
        (src_dir / "04_advanced_models.py", []),
        (src_dir / "05_shap_interpretability.py", []),
        (src_dir / "06_qc_validation.py", []),
    ]

    for script, step_args in steps:
        run_step(script, step_args)

    print("\n=== All 6 pipeline stages completed successfully! ===")
    print(f"Tables saved to:  {project_root / 'outputs' / 'tables'}")
    print(f"Figures saved to: {project_root / 'outputs' / 'figures'}")


if __name__ == "__main__":
    main()
