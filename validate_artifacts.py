"""Post-run artifact validator for QGreenCloud.

Checks numerical result structure plus figure export integrity.  It does not judge
scientific significance; it detects stale/missing tables, broken image/vector exports,
invalid probability ranges, unequal OOD scenario counts and qubit-budget violations.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image

FIGURES = [
    "fig01_mastroianni_qaoa_reproduction",
    "fig02_risk_aware_pareto",
    "fig03_ood_carbon_distribution",
    "fig04_qbcd_scalability",
    "fig05_warm_start_ablation",
    "fig06_spatiotemporal_schedule",
    "fig07_ood_carbon_ecdf",
    "fig08_ambiguity_refinement",
]
TABLES = [
    "mastroianni_reproduction.csv", "ambiguity_trace.csv", "risk_pareto.csv",
    "ood_scenarios.csv", "ood_summary.csv", "qbcd_scaling.csv",
    "warm_start_ablation.csv", "key_validation_gaps.csv", "figure_provenance.csv",
]


def validate(root: Path) -> list[str]:
    errors: list[str] = []
    figdir, tabdir = root / "figures", root / "tables"
    for name in TABLES:
        p = tabdir / name
        if not p.exists() or p.stat().st_size < 10:
            errors.append(f"missing/empty table: {p}")

    for stem in FIGURES:
        png, pdf, svg = (figdir / f"{stem}.{ext}" for ext in ("png", "pdf", "svg"))
        for p in (png, pdf, svg):
            if not p.exists() or p.stat().st_size < 1000:
                errors.append(f"missing/suspicious figure export: {p}")
        if png.exists():
            try:
                im = Image.open(png); im.verify()
                im = Image.open(png)
                if im.width < 1200 or im.height < 700:
                    errors.append(f"PNG resolution too small: {png} -> {im.size}")
            except Exception as exc:
                errors.append(f"broken PNG {png}: {exc}")
        if pdf.exists():
            try:
                if pdf.read_bytes()[:5] != b"%PDF-":
                    errors.append(f"invalid PDF header: {pdf}")
            except Exception as exc:
                errors.append(f"broken PDF {pdf}: {exc}")
        if svg.exists():
            try:
                ET.parse(svg)
            except Exception as exc:
                errors.append(f"broken SVG {svg}: {exc}")

    # Numerical consistency checks.
    try:
        mast = pd.read_csv(tabdir / "mastroianni_reproduction.csv")
        if not mast.p_opt.between(0, 1).all() or not mast.p_feasible.between(0, 1).all():
            errors.append("Mastroianni probability table contains values outside [0,1]")
    except Exception as exc:
        errors.append(f"cannot validate Mastroianni table: {exc}")

    try:
        warm = pd.read_csv(tabdir / "warm_start_ablation.csv")
        if not warm.p_opt.between(0, 1).all():
            errors.append("warm-start probabilities outside [0,1]")
        if not np.isfinite(warm.expected_gap.astype(float)).all():
            errors.append("warm-start expected_gap contains non-finite values")
    except Exception as exc:
        errors.append(f"cannot validate warm-start table: {exc}")

    try:
        ood = pd.read_csv(tabdir / "ood_scenarios.csv")
        counts = ood.groupby("algorithm").scenario.nunique()
        if counts.nunique() != 1:
            errors.append(f"OOD algorithms do not share matched scenario counts: {counts.to_dict()}")
        if (ood[["carbon_kg", "cost_usd"]].to_numpy(float) < 0).any():
            errors.append("negative carbon/cost in OOD scenarios")
    except Exception as exc:
        errors.append(f"cannot validate OOD table: {exc}")

    try:
        scale = pd.read_csv(tabdir / "qbcd_scaling.csv")
        if (scale.qbcd_max_qubits > 12).any():
            errors.append("QBCD scaling exceeds configured 12-qubit budget")
        if (scale.qbcd_max_qubits > scale.direct_qubits).any():
            errors.append("QBCD subproblem larger than direct QUBO")
        if not scale.conflict_capture.between(0, 1).all():
            errors.append("QBCD conflict capture outside [0,1]")
    except Exception as exc:
        errors.append(f"cannot validate QBCD scaling table: {exc}")

    try:
        pareto = pd.read_csv(tabdir / "risk_pareto.csv")
        if int(pareto.pareto.sum()) < 2:
            errors.append("Pareto study has fewer than two non-dominated points")
    except Exception as exc:
        errors.append(f"cannot validate Pareto table: {exc}")

    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results_v2")
    args = ap.parse_args()
    root = Path(args.results)
    errors = validate(root)
    if errors:
        print("ARTIFACT VALIDATION: FAILED")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)
    print(f"ARTIFACT VALIDATION: PASS ({len(FIGURES)} figures x PNG/PDF/SVG; {len(TABLES)} tables)")

if __name__ == "__main__":
    main()
