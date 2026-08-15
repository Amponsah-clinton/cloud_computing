from __future__ import annotations
import math, time
import numpy as np

from .models import Candidate, CloudInstance, ScheduleResult
from .candidates import select_top_k_diverse
from .decomposition import qubit_budgeted_conflict_batches, budget_safe_candidates
from .qubo import build_batch_qubo, decode_candidate_bits, exact_qubo_solve
from .quantum_numpy import solve_numpy_qaoa


def _group(candidates):
    d={}
    for c in candidates: d.setdefault(c.job_id,[]).append(c)
    for k in d: d[k]=sorted(d[k],key=lambda c:(c.score,c.response_time_s))
    return d


def _feasible_seed(model, batch_ids, candidate_pool, residual) -> np.ndarray:
    """Build a feasible one-hot assignment plus exact capacity slack bit seed."""
    bits={v:0 for v in model.variables}
    local=dict(residual)
    chosen=[]
    # Greedy feasible candidate warm-start, earliest-deadline order already supplied by batch plan.
    for jid in batch_ids:
        pick=None
        for c in candidate_pool[jid]:
            if (f"x::{c.id}" in bits) and local[(c.node_id,c.slot)]>=c.demand_units:
                pick=c; break
        if pick is None:
            for c in candidate_pool[jid]:
                if local[(c.node_id,c.slot)]>=c.demand_units:
                    pick=c; break
        if pick is None: continue
        if f"x::{pick.id}" in bits: bits[f"x::{pick.id}"]=1
        local[(pick.node_id,pick.slot)]-=pick.demand_units
        chosen.append(pick)
    # Slack represents residual capacity after selected assignments.
    for v in model.variables:
        if not v.startswith('s::'): continue
        parts=v.split('::')
        node=parts[1]; slot=int(parts[2][1:]); b=int(parts[3][1:])
        used=sum(c.demand_units for c in chosen if c.node_id==node and c.slot==slot)
        slack=max(0,int(residual[(node,slot)])-used)
        bits[v]=(slack>>b)&1
    return np.array([0.96 if bits[v] else 0.04 for v in model.variables],dtype=float)


def _repair(batch_ids, decoded, by_job, residual):
    selected={j:[] for j in batch_ids}
    for c in decoded:
        if c.job_id in selected: selected[c.job_id].append(c)
    local=dict(residual); chosen=[]
    for jid in batch_ids:
        sequence=[]; seen=set()
        for c in sorted(selected[jid],key=lambda z:z.score)+by_job[jid]:
            if c.id not in seen: sequence.append(c); seen.add(c.id)
        pick=next((c for c in sequence if local[(c.node_id,c.slot)]>=c.demand_units),None)
        if pick is None: raise RuntimeError(f'No feasible repair option for {jid}')
        chosen.append(pick); local[(pick.node_id,pick.slot)]-=pick.demand_units
    return chosen


def dws_qaoa_schedule(
    instance: CloudInstance,
    candidates: list[Candidate],
    method: str='warm_qaoa',
    qubit_budget: int=12,
    top_k: int=3,
    reps: int=1,
    maxiter: int=70,
    shots: int=2048,
    seed: int=123,
    penalty_multiplier: float=12.0,
) -> ScheduleResult:
    """Proposed DWS-QAOA using qubit-budgeted conflict-aware decomposition (QBCD)."""
    start=time.perf_counter(); by_job=_group(candidates)
    base_residual={(n.id,t):n.capacity_units for n in instance.nodes
                   for t in range(int(instance.signals.slot.min()),int(instance.signals.slot.max())+1)}
    reduced=budget_safe_candidates(instance,candidates,qubit_budget,top_k,base_residual)
    plan=qubit_budgeted_conflict_batches(instance,reduced,qubit_budget=qubit_budget,top_k=top_k)
    residual=dict(base_residual)
    assignments=[]; meta=[]; qrt=0.0
    pending=[list(b) for b in plan.batches]
    batch_counter=0
    while pending:
        batch_ids=pending.pop(0)
        bi=batch_counter; batch_counter+=1
        feasible=[]
        for jid in batch_ids:
            opts=[c for c in by_job[jid] if residual[(c.node_id,c.slot)]>=c.demand_units]
            if not opts: raise RuntimeError(f'No residual feasible placement for {jid}')
            feasible.extend(opts)
        feasible=select_top_k_diverse(feasible,top_k)
        model=build_batch_qubo(instance,batch_ids,feasible,residual,penalty_multiplier)
        if len(model.variables)>qubit_budget:
            # Residual-capacity updates can make a previously non-binding inequality bind.
            # Split locally instead of recursively invoking the full-instance scheduler.
            if len(batch_ids)>1:
                mid=max(1,len(batch_ids)//2)
                pending=[batch_ids[:mid],batch_ids[mid:]]+pending
                continue
            # A singleton can always be encoded with one retained feasible candidate.
            feasible=select_top_k_diverse(feasible,1)
            model=build_batch_qubo(instance,batch_ids,feasible,residual,penalty_multiplier)
            if len(model.variables)>qubit_budget:
                raise RuntimeError(f'One-job QUBO exceeds qubit budget ({len(model.variables)}>{qubit_budget})')
        if method=='exact':
            bits,val=exact_qubo_solve(model,max_variables=min(22,qubit_budget)); qmeta={'qubo_value':val}
        else:
            warm=(method=='warm_qaoa')
            warm_values=_feasible_seed(model,batch_ids,by_job,residual) if warm else None
            bits,rt,qmeta=solve_numpy_qaoa(model,reps=reps,maxiter=maxiter,seed=seed+bi,warm_start=warm,
                                           shots=shots,restarts=2,max_qubits=max(14,qubit_budget),
                                           warm_values_override=warm_values)
            qrt+=rt
        decoded=decode_candidate_bits(model,bits)
        repaired=_repair(batch_ids,decoded,by_job,residual)
        decoded_by_job={jid:[c for c in decoded if c.job_id==jid] for jid in batch_ids}
        repair_changes=sum(1 for c in repaired if c.id not in {d.id for d in decoded_by_job.get(c.job_id,[])})
        onehot_decoded=sum(1 for jid in batch_ids if len(decoded_by_job.get(jid,[]))==1)
        for c in repaired: residual[(c.node_id,c.slot)]-=c.demand_units
        assignments.extend(repaired)
        meta.append({'batch':bi,'jobs':batch_ids,'n_qubits':len(model.variables),
                     'repair_changes':repair_changes,'decoded_onehot_jobs':onehot_decoded,**qmeta})
    name={'warm_qaoa':'DWS-QAOA','qaoa':'D-QAOA','exact':'QBCD-QUBO-Exact'}[method]
    total_repairs=sum(int(b.get('repair_changes',0)) for b in meta)
    total_decoded_onehot=sum(int(b.get('decoded_onehot_jobs',0)) for b in meta)
    return ScheduleResult(name,assignments,float(sum(c.score for c in assignments)),time.perf_counter()-start,
                          {'decomposition':'QBCD','qubit_budget':qubit_budget,'top_k':top_k,
                           'conflict_capture':plan.conflict_capture,'planned_max_qubits':plan.max_qubits,
                           'planned_mean_qubits':plan.mean_qubits,'quantum_runtime_s':qrt,'batches':meta,
                           'repair_changes_total':total_repairs,
                           'repair_rate':total_repairs/max(len(assignments),1),
                           'decoded_onehot_fraction':total_decoded_onehot/max(len(assignments),1)})
