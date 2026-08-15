from __future__ import annotations

from dataclasses import replace
import numpy as np
import pandas as pd

from .config import ExperimentConfig, ObjectiveWeights
from .models import CloudInstance, ScheduleResult
from .candidates import enumerate_candidates, score_candidates, select_top_k_diverse
from .classical import greedy_schedule, solve_milp, genetic_schedule
from .risk_scoring import apply_scenario_cvar_scores
from .ruparel_port import evaluate_schedule_ood, adaptive_ambiguity_trace
from .decomposition import qubit_budgeted_conflict_batches, conflict_weights
from .qubo import count_qubo_variables, build_batch_qubo, exact_qubo_solve
from .hybrid_v2 import dws_qaoa_schedule, _feasible_seed
from .quantum_numpy import solve_numpy_qaoa
from .mastroianni_port import run_mastroianni_reproduction


def _pareto_mask(df: pd.DataFrame, cols=("cost_usd","carbon_kg")) -> np.ndarray:
    z=df[list(cols)].to_numpy(float); keep=np.ones(len(df),bool)
    for i in range(len(df)):
        for j in range(len(df)):
            if i==j: continue
            if np.all(z[j] <= z[i] + 1e-12) and np.any(z[j] < z[i] - 1e-12):
                keep[i]=False; break
    return keep


def run_risk_pareto(instance: CloudInstance, risk_blends=(0.0,0.45,0.75), n_weights=17,
                    n_scenarios=60, seed=101) -> pd.DataFrame:
    raw=enumerate_candidates(instance,0.0); rows=[]
    for rb in risk_blends:
        for wc in np.linspace(0.0,1.0,n_weights):
            weights=ObjectiveWeights(carbon=float(wc),cost=float(1-wc),energy=0.0,response_time=0.0)
            if rb>0:
                scored,_=apply_scenario_cvar_scores(instance,raw,weights,n_scenarios=n_scenarios,alpha=0.90,risk_blend=rb,seed=seed)
            else:
                scored=score_candidates(raw,weights)
            res=solve_milp(instance,scored,time_limit_s=30)
            rows.append({"risk_blend":rb,"carbon_weight":wc,
                         "carbon_kg":sum(c.carbon_kg for c in res.assignments),
                         "cost_usd":sum(c.cost_usd for c in res.assignments),
                         "energy_kwh":sum(c.energy_kwh for c in res.assignments),
                         "objective":res.objective_value})
    df=pd.DataFrame(rows); df["pareto"]=False
    for rb,g in df.groupby("risk_blend"):
        # Collapse identical discrete operating points before non-dominance.
        unique=g.drop_duplicates(subset=["cost_usd","carbon_kg"])
        mask=_pareto_mask(unique)
        df.loc[unique.index[mask],"pareto"]=True
    return df


def build_method_schedules(instance: CloudInstance, seed=42, quantum_jobs_limit=18) -> list[ScheduleResult]:
    raw=enumerate_candidates(instance,0.0)
    nominal=score_candidates(raw,ObjectiveWeights(carbon=.45,cost=.35,energy=.05,response_time=.15))
    risk,_=apply_scenario_cvar_scores(instance,raw,ObjectiveWeights(carbon=.50,cost=.30,energy=.05,response_time=.15),
                                      n_scenarios=80,alpha=.90,risk_blend=.70,seed=seed+9)
    out=[]
    a=greedy_schedule(instance,nominal,"cost"); a.algorithm="Cost-Min"; out.append(a)
    a=greedy_schedule(instance,nominal,"carbon"); a.algorithm="Carbon-First"; out.append(a)
    a=greedy_schedule(instance,risk,"robust"); a.algorithm="Ruparel-style CVaR"; out.append(a)
    a=genetic_schedule(instance,select_top_k_diverse(risk,5),seed=seed,population=50,generations=70); a.algorithm="Risk-GA"; out.append(a)
    a=solve_milp(instance,risk,time_limit_s=45); a.algorithm="Risk-MILP"; out.append(a)
    if len(instance.jobs)<=quantum_jobs_limit:
        a=dws_qaoa_schedule(instance,risk,method="warm_qaoa",qubit_budget=10,top_k=2,reps=1,maxiter=45,shots=2048,seed=seed)
        out.append(a)
    return out


def run_ood_benchmark(instance: CloudInstance, n_scenarios=250, seed=900) -> tuple[pd.DataFrame,pd.DataFrame,list[ScheduleResult]]:
    schedules=build_method_schedules(instance,seed=seed)
    raw=[]; summary=[]
    for r in schedules:
        df=evaluate_schedule_ood(instance,r,n_scenarios=n_scenarios,alpha=.90,seed=seed,ood=True)
        raw.append(df)
        vals_c=df.carbon_kg.to_numpy(); vals_p=df.cost_usd.to_numpy()
        q90c=float(np.quantile(vals_c,.90)); q90p=float(np.quantile(vals_p,.90))
        summary.append({"algorithm":r.algorithm,"mean_carbon_kg":vals_c.mean(),"std_carbon_kg":vals_c.std(ddof=1),
                        "p90_carbon_kg":q90c,"cvar90_carbon_kg":vals_c[vals_c>=q90c].mean(),
                        "mean_cost_usd":vals_p.mean(),"std_cost_usd":vals_p.std(ddof=1),
                        "p90_cost_usd":q90p,"cvar90_cost_usd":vals_p[vals_p>=q90p].mean(),
                        "objective":r.objective_value,"runtime_s":r.runtime_s,
                        "max_batch_qubits":max([b.get("n_qubits",0) for b in r.metadata.get("batches",[])] or [0]),
                        "repair_rate":float(r.metadata.get("repair_rate",0.0)),
                        "decoded_onehot_fraction":float(r.metadata.get("decoded_onehot_fraction",0.0))})
    return pd.concat(raw,ignore_index=True),pd.DataFrame(summary),schedules


def run_decomposition_scaling(instance_factory, job_counts=(6,9,12,18,24,32,40), top_k=3, qubit_budget=12) -> pd.DataFrame:
    rows=[]
    for n in job_counts:
        inst=instance_factory(n)
        raw=score_candidates(enumerate_candidates(inst,0.0),ObjectiveWeights(carbon=.45,cost=.35,energy=.05,response_time=.15))
        residual={(node.id,t):node.capacity_units for node in inst.nodes for t in range(int(inst.signals.slot.min()),int(inst.signals.slot.max())+1)}
        jobs=[j.id for j in inst.jobs]
        direct=count_qubo_variables(jobs,raw,residual)
        reduced=select_top_k_diverse(raw,top_k)
        top=count_qubo_variables(jobs,reduced,residual)
        # Fixed batches serve as the decomposition ablation.
        fixed=[]
        for k in range(0,len(jobs),3):
            fixed.append(count_qubo_variables(jobs[k:k+3],[c for c in reduced if c.job_id in set(jobs[k:k+3])],residual)["n_qubits"])
        plan=qubit_budgeted_conflict_batches(inst,reduced,qubit_budget=qubit_budget,top_k=top_k)
        cw=conflict_weights(inst,reduced); total_w=float(sum(cw.values()))
        fixed_batches=[jobs[k:k+3] for k in range(0,len(jobs),3)]
        fixed_captured=0.0
        for batch in fixed_batches:
            bs=set(batch)
            fixed_captured += sum(w for (a,b),w in cw.items() if a in bs and b in bs)
        fixed_capture=(fixed_captured/total_w if total_w>0 else 1.0)
        rows.append({"jobs":n,"direct_qubits":direct["n_qubits"],"topk_qubits":top["n_qubits"],
                     "fixed_max_qubits":max(fixed),"qbcd_max_qubits":plan.max_qubits,
                     "qbcd_mean_qubits":plan.mean_qubits,"conflict_capture":plan.conflict_capture,
                     "fixed_conflict_capture":fixed_capture,"n_batches":len(plan.batches),
                     "reduction_pct":100*(1-plan.max_qubits/direct["n_qubits"])})
    return pd.DataFrame(rows)


def run_warm_start_ablation(instance: CloudInstance, seed=77, reps_values=(1,2,3), seeds=(11,29,47)) -> pd.DataFrame:
    raw=enumerate_candidates(instance,0.0)
    scored,_=apply_scenario_cvar_scores(instance,raw,ObjectiveWeights(carbon=.50,cost=.30,energy=.05,response_time=.15),
                                        n_scenarios=60,alpha=.90,risk_blend=.70,seed=seed)
    reduced=select_top_k_diverse(scored,2)
    # Find a two-job batch whose QUBO stays <= 10 qubits.
    residual={(n.id,t):n.capacity_units for n in instance.nodes for t in range(int(instance.signals.slot.min()),int(instance.signals.slot.max())+1)}
    job_ids=[j.id for j in sorted(instance.jobs,key=lambda x:(x.deadline_slot-x.release_slot,x.deadline_slot))]
    chosen=None; model=None
    for i in range(len(job_ids)):
        for j in range(i+1,len(job_ids)):
            batch=[job_ids[i],job_ids[j]]; opts=[c for c in reduced if c.job_id in set(batch)]
            m=build_batch_qubo(instance,batch,opts,residual,12.0)
            if len(m.variables)<=10:
                chosen=batch; model=m; break
        if model is not None: break
    if model is None:
        chosen=[job_ids[0]]; opts=[c for c in reduced if c.job_id==chosen[0]]; model=build_batch_qubo(instance,chosen,opts,residual,12.0)
    by_job={jid:sorted([c for c in scored if c.job_id==jid],key=lambda c:c.score) for jid in chosen}
    feasible_seed=_feasible_seed(model,chosen,by_job,residual)
    _, exact=exact_qubo_solve(model,max_variables=18)
    rows=[]
    for reps in reps_values:
        for sd in seeds:
            for mode in ("Standard","Continuous warm","Feasible-seed warm"):
                if mode=="Standard":
                    _,rt,meta=solve_numpy_qaoa(model,reps=reps,maxiter=60,seed=sd,warm_start=False,shots=2048,restarts=2,max_qubits=14)
                elif mode=="Continuous warm":
                    _,rt,meta=solve_numpy_qaoa(model,reps=reps,maxiter=60,seed=sd,warm_start=True,shots=2048,restarts=2,max_qubits=14)
                else:
                    _,rt,meta=solve_numpy_qaoa(model,reps=reps,maxiter=60,seed=sd,warm_start=True,shots=2048,restarts=2,max_qubits=14,warm_values_override=feasible_seed)
                rows.append({"mode":mode,"reps":reps,"seed":sd,"qubits":len(model.variables),
                             "p_opt":meta["best_solution_probability"],"expected_gap":meta["expected_qubo_energy"]-exact,
                             "runtime_s":rt,"warm_start_source":meta.get("warm_start_source","none")})
    return pd.DataFrame(rows)


def run_full_advanced_studies(instance: CloudInstance, instance_factory) -> dict[str,pd.DataFrame]:
    return {
        "mastroianni_reproduction":run_mastroianni_reproduction(),
        "ambiguity_trace":adaptive_ambiguity_trace(instance,n_samples=20,epochs=10,seed=31),
        "risk_pareto":run_risk_pareto(instance),
        "decomposition_scaling":run_decomposition_scaling(instance_factory),
        "warm_start_ablation":run_warm_start_ablation(instance),
    }
