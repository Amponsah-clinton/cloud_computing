from __future__ import annotations
from pathlib import Path
import argparse, json
import pandas as pd

from qgreencarbon.ruparel_port import build_ruparel_calibrated_instance
from qgreencarbon.advanced_studies import (
    run_mastroianni_reproduction, run_risk_pareto, run_ood_benchmark,
    run_decomposition_scaling, run_warm_start_ablation,
)
from qgreencarbon.ruparel_port import adaptive_ambiguity_trace
from qgreencarbon.advanced_plots import (
    plot_mastroianni_reproduction, plot_risk_pareto, plot_ood_violin,
    plot_decomposition_scaling, plot_warm_start_ablation,
    plot_schedule_carbon_map, plot_ood_ecdf, plot_ambiguity_trace,
)


def main():
    ap=argparse.ArgumentParser(description='QGreenCloud research-grade reproduction + extension pipeline')
    ap.add_argument('--outdir',default='results_v2')
    ap.add_argument('--jobs',type=int,default=12,help='Jobs in the quantum/OOD validation instance')
    ap.add_argument('--ood',type=int,default=200,help='Matched OOD scenarios')
    args=ap.parse_args()
    out=Path(args.outdir); fig=out/'figures'; tab=out/'tables'; fig.mkdir(parents=True,exist_ok=True); tab.mkdir(parents=True,exist_ok=True)
    inst=build_ruparel_calibrated_instance(args.jobs,seed=42)
    factory=lambda n: build_ruparel_calibrated_instance(n,seed=42)

    print('[1/6] Mastroianni structural QAOA reproduction')
    mast=run_mastroianni_reproduction(process_counts=(2,3),reps_values=(1,2,3),seeds=(17,29,41),maxiter=45); mast.to_csv(tab/'mastroianni_reproduction.csv',index=False)
    print('[2/6] Ruparel adaptive ambiguity trace + risk-aware Pareto')
    amb=adaptive_ambiguity_trace(inst,n_samples=20,epochs=10,seed=31); amb.to_csv(tab/'ambiguity_trace.csv',index=False)
    pareto=run_risk_pareto(inst,risk_blends=(0.0,.45,.75),n_weights=13,n_scenarios=50); pareto.to_csv(tab/'risk_pareto.csv',index=False)
    print('[3/6] Matched OOD benchmark')
    ood_raw,ood_sum,schedules=run_ood_benchmark(inst,n_scenarios=args.ood,seed=900); ood_raw.to_csv(tab/'ood_scenarios.csv',index=False); ood_sum.to_csv(tab/'ood_summary.csv',index=False)
    # Keep validation gaps generated from the same run so they can never become stale.
    if {'Risk-MILP','DWS-QAOA'} <= set(ood_sum.algorithm):
        rm=ood_sum.set_index('algorithm').loc['Risk-MILP']; dq=ood_sum.set_index('algorithm').loc['DWS-QAOA']
        gap_rows=[]
        for label,col in [('objective','objective'),('mean_OOD_carbon_kg','mean_carbon_kg'),
                          ('CVaR90_OOD_carbon_kg','cvar90_carbon_kg'),('mean_OOD_cost_usd','mean_cost_usd')]:
            ref=float(rm[col]); val=float(dq[col]); rel=100.0*(val-ref)/abs(ref) if abs(ref)>1e-15 else float('nan')
            gap_rows.append({'metric':label,'Risk-MILP':ref,'DWS-QAOA':val,'relative_gap_pct':rel})
        pd.DataFrame(gap_rows).to_csv(tab/'key_validation_gaps.csv',index=False)
    print('[4/6] QBCD scaling ablation')
    scale=run_decomposition_scaling(factory,job_counts=(6,9,12,18,24,32,40),top_k=3,qubit_budget=12); scale.to_csv(tab/'qbcd_scaling.csv',index=False)
    print('[5/6] Warm-start ablation')
    warm=run_warm_start_ablation(inst,seed=77,reps_values=(1,2,3),seeds=(11,29,47)); warm.to_csv(tab/'warm_start_ablation.csv',index=False)
    print('[6/6] Publication figure rendering')
    plot_mastroianni_reproduction(mast,fig); plot_risk_pareto(pareto,fig); plot_ood_violin(ood_raw,ood_sum,fig)
    plot_decomposition_scaling(scale,fig); plot_warm_start_ablation(warm,fig); plot_ood_ecdf(ood_raw,ood_sum,fig); plot_ambiguity_trace(amb,fig)
    best=next((r for r in schedules if r.algorithm=='DWS-QAOA'),schedules[-1]); plot_schedule_carbon_map(inst,best,fig)
    pd.DataFrame([
        {'figure':'fig01_mastroianni_qaoa_reproduction','source_tables':'mastroianni_reproduction.csv','plot_function':'plot_mastroianni_reproduction'},
        {'figure':'fig02_risk_aware_pareto','source_tables':'risk_pareto.csv','plot_function':'plot_risk_pareto'},
        {'figure':'fig03_ood_carbon_distribution','source_tables':'ood_scenarios.csv;ood_summary.csv','plot_function':'plot_ood_violin'},
        {'figure':'fig04_qbcd_scalability','source_tables':'qbcd_scaling.csv','plot_function':'plot_decomposition_scaling'},
        {'figure':'fig05_warm_start_ablation','source_tables':'warm_start_ablation.csv','plot_function':'plot_warm_start_ablation'},
        {'figure':'fig06_spatiotemporal_schedule','source_tables':'run schedule assignments + calibrated signal table','plot_function':'plot_schedule_carbon_map'},
        {'figure':'fig07_ood_carbon_ecdf','source_tables':'ood_scenarios.csv;ood_summary.csv','plot_function':'plot_ood_ecdf'},
        {'figure':'fig08_ambiguity_refinement','source_tables':'ambiguity_trace.csv','plot_function':'plot_ambiguity_trace'},
    ]).to_csv(tab/'figure_provenance.csv',index=False)
    meta={"instance_jobs":args.jobs,"ood_scenarios":args.ood,"signal_source":"Ruparel v4.2 embedded CAISO/WattTime-calibrated 24h profiles",
          "quantum_base":"Mastroianni et al. public Quantum-Edge constrained assignment/QAOA structure",
          "proposed":"DWS-QAOA with scenario-CVaR scoring + QBCD + feasible-seed warm start",
          "deterministic_tie_breaking":True,
          "warning":"Generated numerical outputs are reproducibility/validation experiments; do not call them final paper findings until the full experiment protocol is run across prespecified seeds and real workload traces."}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    print('\nOOD summary:')
    print(ood_sum.to_string(index=False))
    print(f'\nWrote results to {out.resolve()}')

if __name__=='__main__': main()
