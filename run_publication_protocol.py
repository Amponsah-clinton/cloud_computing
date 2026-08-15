"""Multi-workload publication protocol for QGreenCloud.

This is intentionally heavier than run_research_v2.py.  It repeats the matched OOD
comparison over independent workload seeds, then aggregates mean, standard deviation
and a normal-approximation 95% CI across workload instances.  It is intended for the
final paper after the real workload adapter is selected; the calibrated instance
factory remains the default for reproducibility/debugging.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import math
import pandas as pd
from scipy.stats import t as student_t

from qgreencarbon.ruparel_port import build_ruparel_calibrated_instance
from qgreencarbon.advanced_studies import run_ood_benchmark


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "mean_carbon_kg", "cvar90_carbon_kg", "mean_cost_usd",
        "cvar90_cost_usd", "objective", "runtime_s", "max_batch_qubits",
        "repair_rate", "decoded_onehot_fraction",
    ]
    rows = []
    for alg, g in df.groupby("algorithm"):
        row = {"algorithm": alg, "workload_seeds": int(g.seed.nunique())}
        for m in metrics:
            vals = g[m].astype(float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            crit = float(student_t.ppf(0.975, df=len(vals)-1)) if len(vals) > 1 else 0.0
            ci = crit * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            row[f"{m}_mean"] = mean
            row[f"{m}_sd"] = sd
            row[f"{m}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="publication_results")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--ood", type=int, default=1000)
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for k in range(args.seeds):
        seed = args.seed_start + k
        print(f"[{k+1}/{args.seeds}] workload seed {seed}")
        inst = build_ruparel_calibrated_instance(args.jobs, seed=seed)
        _, summary, _ = run_ood_benchmark(inst, n_scenarios=args.ood, seed=9000 + seed)
        summary.insert(0, "seed", seed)
        per_seed.append(summary)
        pd.concat(per_seed, ignore_index=True).to_csv(out / "per_seed_summary.csv", index=False)

    df = pd.concat(per_seed, ignore_index=True)
    agg = _aggregate(df)
    agg.to_csv(out / "aggregate_summary.csv", index=False)

    # Paired DWS-QAOA vs exact Risk-MILP comparison at the workload-seed level.
    p = df.pivot(index="seed", columns="algorithm", values=["objective", "cvar90_carbon_kg", "mean_carbon_kg"])
    paired = []
    if "DWS-QAOA" in df.algorithm.unique() and "Risk-MILP" in df.algorithm.unique():
        for metric in ("objective", "cvar90_carbon_kg", "mean_carbon_kg"):
            d = 100.0 * (p[(metric, "DWS-QAOA")] - p[(metric, "Risk-MILP")]) / p[(metric, "Risk-MILP")].abs()
            sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0
            crit=float(student_t.ppf(0.975, df=len(d)-1)) if len(d)>1 else 0.0
            ci=crit*sd/math.sqrt(len(d)) if len(d)>1 else 0.0
            paired.append({
                "metric": metric,
                "mean_relative_gap_pct": float(d.mean()),
                "sd_relative_gap_pct": sd,
                "ci95_halfwidth_pct": ci,
                "min_relative_gap_pct": float(d.min()),
                "max_relative_gap_pct": float(d.max()),
            })
    pd.DataFrame(paired).to_csv(out / "paired_dws_vs_milp.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
