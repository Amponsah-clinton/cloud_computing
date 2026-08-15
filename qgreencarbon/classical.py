from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

from .models import Candidate, CloudInstance, ScheduleResult


def _group(candidates: list[Candidate]) -> dict[str, list[Candidate]]:
    d: dict[str, list[Candidate]] = {}
    for c in candidates:
        d.setdefault(c.job_id, []).append(c)
    return d


def greedy_schedule(instance: CloudInstance, candidates: list[Candidate], strategy: str = "score") -> ScheduleResult:
    start = time.perf_counter()
    by_job = _group(candidates)
    residual = {(n.id, t): n.capacity_units for n in instance.nodes for t in range(instance.signals.slot.min(), instance.signals.slot.max()+1)}
    jobs = sorted(instance.jobs, key=lambda j: (j.deadline_slot - j.release_slot, j.deadline_slot, -j.demand_units))
    assignments: list[Candidate] = []

    def key(c: Candidate):
        if strategy == "cost":
            return (c.robust_cost_usd, c.response_time_s)
        if strategy == "carbon":
            return (c.robust_carbon_kg, c.response_time_s)
        if strategy == "energy":
            return (c.energy_kwh, c.response_time_s)
        if strategy == "robust":
            return (0.65*c.robust_carbon_kg + 0.35*c.robust_cost_usd, c.response_time_s)
        return (c.score, c.response_time_s)

    for j in jobs:
        options = sorted(by_job[j.id], key=key)
        chosen = None
        for c in options:
            if residual[(c.node_id, c.slot)] >= c.demand_units:
                chosen = c
                break
        if chosen is not None:
            assignments.append(chosen)
            residual[(chosen.node_id, chosen.slot)] -= chosen.demand_units

    return ScheduleResult(
        algorithm=f"Greedy-{strategy}",
        assignments=assignments,
        objective_value=float(sum(c.score for c in assignments)),
        runtime_s=time.perf_counter() - start,
        metadata={"strategy": strategy},
    )


def solve_milp(instance: CloudInstance, candidates: list[Candidate], time_limit_s: float = 60.0) -> ScheduleResult:
    """Exact/reference MILP over the candidate assignment variables using SciPy/HiGHS."""
    start = time.perf_counter()
    n = len(candidates)
    index = {c.id: i for i, c in enumerate(candidates)}
    by_job = _group(candidates)

    resource_keys = sorted({(c.node_id, c.slot) for c in candidates})
    n_rows = len(instance.jobs) + len(resource_keys)
    A = lil_matrix((n_rows, n), dtype=float)
    lb = np.full(n_rows, -np.inf)
    ub = np.full(n_rows, np.inf)

    row = 0
    for job in instance.jobs:
        for c in by_job[job.id]:
            A[row, index[c.id]] = 1.0
        lb[row] = 1.0
        ub[row] = 1.0
        row += 1

    node_map = instance.node_map()
    for node_id, slot in resource_keys:
        for c in candidates:
            if c.node_id == node_id and c.slot == slot:
                A[row, index[c.id]] = c.demand_units
        ub[row] = node_map[node_id].capacity_units
        row += 1

    cvec = np.asarray([c.score for c in candidates], dtype=float)
    res = milp(
        c=cvec,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A.tocsr(), lb, ub),
        options={"time_limit": time_limit_s, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        raise RuntimeError(f"MILP failed: status={res.status}, message={res.message}")
    chosen = [candidates[i] for i, x in enumerate(res.x) if x > 0.5]
    return ScheduleResult(
        algorithm="MILP-Exact",
        assignments=chosen,
        objective_value=float(sum(c.score for c in chosen)),
        runtime_s=time.perf_counter() - start,
        metadata={"status": int(res.status), "message": str(res.message), "mip_gap": getattr(res, "mip_gap", None)},
    )


def genetic_schedule(
    instance: CloudInstance,
    candidates: list[Candidate],
    seed: int = 1,
    population: int = 80,
    generations: int = 120,
    mutation_rate: float = 0.08,
) -> ScheduleResult:
    """Dependency-free GA baseline with deterministic feasibility repair."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    by_job = _group(candidates)
    jobs = [j.id for j in instance.jobs]
    opts = [sorted(by_job[j], key=lambda c: c.score) for j in jobs]
    node_cap = {n.id: n.capacity_units for n in instance.nodes}

    def repair(chrom: np.ndarray) -> np.ndarray:
        chrom = chrom.copy()
        loads: dict[tuple[str, int], int] = {}
        order = np.argsort([opts[i][chrom[i]].score for i in range(len(jobs))])[::-1]
        for i in order:
            current = opts[i][chrom[i]]
            key = (current.node_id, current.slot)
            if loads.get(key, 0) + current.demand_units <= node_cap[current.node_id]:
                loads[key] = loads.get(key, 0) + current.demand_units
                continue
            feasible = []
            for k, cand in enumerate(opts[i]):
                kk = (cand.node_id, cand.slot)
                if loads.get(kk, 0) + cand.demand_units <= node_cap[cand.node_id]:
                    feasible.append((cand.score, k, cand))
            if feasible:
                _, k, cand = min(feasible)
                chrom[i] = k
                kk = (cand.node_id, cand.slot)
                loads[kk] = loads.get(kk, 0) + cand.demand_units
        return chrom

    def fitness(chrom: np.ndarray) -> float:
        loads: dict[tuple[str, int], int] = {}
        f = 0.0
        penalty = 0.0
        for i, gene in enumerate(chrom):
            cand = opts[i][int(gene)]
            f += cand.score
            key = (cand.node_id, cand.slot)
            loads[key] = loads.get(key, 0) + cand.demand_units
        for (node_id, _), load in loads.items():
            overflow = max(0, load - node_cap[node_id])
            penalty += 100.0 * overflow * overflow
        return f + penalty

    pop = []
    for _ in range(population):
        x = np.asarray([rng.integers(0, len(o)) for o in opts], dtype=int)
        pop.append(repair(x))

    elite_n = max(2, population // 10)
    for _ in range(generations):
        pop = sorted(pop, key=fitness)
        new = [p.copy() for p in pop[:elite_n]]
        while len(new) < population:
            a, b = rng.choice(pop[: max(elite_n * 3, 10)], size=2, replace=True)
            mask = rng.random(len(jobs)) < 0.5
            child = np.where(mask, a, b).astype(int)
            for i in range(len(jobs)):
                if rng.random() < mutation_rate:
                    child[i] = int(rng.integers(0, len(opts[i])))
            new.append(repair(child))
        pop = new

    best = min(pop, key=fitness)
    chosen = [opts[i][int(best[i])] for i in range(len(jobs))]
    return ScheduleResult(
        algorithm="Genetic",
        assignments=chosen,
        objective_value=float(sum(c.score for c in chosen)),
        runtime_s=time.perf_counter() - start,
        metadata={"population": population, "generations": generations, "seed": seed},
    )
