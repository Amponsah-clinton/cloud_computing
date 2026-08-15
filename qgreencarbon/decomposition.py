from __future__ import annotations

"""Qubit-budgeted conflict-aware decomposition (QBCD).

The upstream Mastroianni implementation converts the full constrained assignment
problem to a penalty QUBO.  QGreenCloud instead measures job competition in the
candidate graph and groups the strongest interactions while enforcing a maximum
logical-variable budget for each quantum subproblem.
"""

from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from .models import Candidate, CloudInstance
from .candidates import select_top_k_diverse
from .qubo import count_qubo_variables


@dataclass
class DecompositionPlan:
    batches: list[list[str]]
    max_qubits: int
    mean_qubits: float
    conflict_capture: float
    total_conflict_weight: float
    captured_conflict_weight: float


def budget_safe_candidates(instance: CloudInstance, candidates: list[Candidate],
                           qubit_budget: int, top_k: int,
                           residual: dict[tuple[str, int], int] | None = None) -> list[Candidate]:
    """Retain diverse candidates while guaranteeing every one-job QUBO fits the budget.

    A single job can require extra slack bits when several retained placement options
    contend for the same resource/time capacity constraint.  The original top-K
    reduction did not explicitly guard this edge case.  We progressively remove the
    least-preferred retained option until each job's standalone encoding fits.  One
    feasible candidate always fits because its demand cannot exceed node capacity.
    """
    if qubit_budget < 1:
        raise ValueError("qubit_budget must be >= 1")
    if residual is None:
        residual = {(n.id, t): n.capacity_units for n in instance.nodes
                    for t in range(int(instance.signals.slot.min()), int(instance.signals.slot.max()) + 1)}
    reduced = select_top_k_diverse(candidates, max(1, min(int(top_k), int(qubit_budget))))
    by_job: dict[str, list[Candidate]] = defaultdict(list)
    for c in reduced:
        by_job[c.job_id].append(c)
    out: list[Candidate] = []
    for job in instance.jobs:
        opts = sorted(by_job.get(job.id, []), key=lambda c: (c.score, c.response_time_s, c.slot, c.node_id))
        if not opts:
            raise RuntimeError(f"No reduced quantum candidates for {job.id}")
        while len(opts) > 1 and count_qubo_variables([job.id], opts, residual)["n_qubits"] > qubit_budget:
            opts.pop()
        q = count_qubo_variables([job.id], opts, residual)["n_qubits"]
        if q > qubit_budget:
            raise RuntimeError(f"Standalone QUBO for {job.id} requires {q} qubits > budget {qubit_budget}")
        out.extend(opts)
    return out


def conflict_weights(instance: CloudInstance, candidates: list[Candidate]) -> dict[tuple[str, str], float]:
    """Weighted graph: jobs conflict when candidate placements compete for capacity."""
    by_job: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        by_job[c.job_id].append(c)
    jobs = sorted(by_job)
    cap = {n.id: n.capacity_units for n in instance.nodes}
    weights: dict[tuple[str, str], float] = {}
    for ia in range(len(jobs)):
        a = jobs[ia]
        for ib in range(ia + 1, len(jobs)):
            b = jobs[ib]
            oa, ob = by_job[a], by_job[b]
            comp = 0.0
            for x in oa:
                for y in ob:
                    if x.node_id == y.node_id and x.slot == y.slot:
                        # Always count shared contention; overweight combinations that cannot coexist.
                        comp += 1.0 + (2.0 if x.demand_units + y.demand_units > cap[x.node_id] else 0.0)
            denom = max(1, len(oa) * len(ob))
            w = comp / denom
            if w > 0:
                weights[(a, b)] = float(w)
    return weights


def _batch_qubits(batch: list[str], candidates: list[Candidate], residual: dict[tuple[str,int], int]) -> int:
    opts = [c for c in candidates if c.job_id in set(batch)]
    return int(count_qubo_variables(batch, opts, residual)["n_qubits"])


def qubit_budgeted_conflict_batches(instance: CloudInstance, candidates: list[Candidate],
                                    qubit_budget: int = 14, top_k: int = 3) -> DecompositionPlan:
    """Greedily packs strongly interacting jobs together without exceeding a qubit budget."""
    residual = {(n.id, t): n.capacity_units for n in instance.nodes
                for t in range(int(instance.signals.slot.min()), int(instance.signals.slot.max()) + 1)}
    reduced = budget_safe_candidates(instance, candidates, qubit_budget, top_k, residual)
    job_ids = [j.id for j in instance.jobs]
    weights = conflict_weights(instance, reduced)
    degree = {j: 0.0 for j in job_ids}
    for (a,b), w in weights.items():
        degree[a] += w; degree[b] += w
    unassigned = set(job_ids)
    batches: list[list[str]] = []
    while unassigned:
        seed = max(unassigned, key=lambda j: (degree.get(j,0.0), -next(x.deadline_slot for x in instance.jobs if x.id==j), j))
        batch = [seed]; unassigned.remove(seed)
        while unassigned:
            def affinity(j: str) -> tuple[float, float]:
                w = sum(weights.get(tuple(sorted((j,k))), 0.0) for k in batch)
                return (w, degree.get(j,0.0), j)
            ordered = sorted(unassigned, key=affinity, reverse=True)
            added = False
            for j in ordered:
                trial = batch + [j]
                if _batch_qubits(trial, reduced, residual) <= qubit_budget:
                    batch.append(j); unassigned.remove(j); added = True; break
            if not added:
                break
        batches.append(batch)

    qcounts = [_batch_qubits(b, reduced, residual) for b in batches]
    total_w = float(sum(weights.values()))
    captured = 0.0
    for batch in batches:
        bs = set(batch)
        captured += sum(w for (a,b),w in weights.items() if a in bs and b in bs)
    return DecompositionPlan(
        batches=batches,
        max_qubits=max(qcounts) if qcounts else 0,
        mean_qubits=float(np.mean(qcounts)) if qcounts else 0.0,
        conflict_capture=(captured/total_w if total_w > 0 else 1.0),
        total_conflict_weight=total_w,
        captured_conflict_weight=float(captured),
    )
