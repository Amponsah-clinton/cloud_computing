from __future__ import annotations

"""Structural reproduction of the public Mastroianni et al. Quantum-Edge code.

The authors' code defines binary process-node assignment variables, one-hot
assignment constraints, edge capacity constraints with binary slack, QUBO/Ising
conversion and QAOA/VQE solvers.  This port reproduces that QAOA path with the
repository's exact NumPy statevector engine so it remains executable without the
legacy Qiskit 0.45 stack used upstream.

Upstream files:
- edge_cloud_process_assignament_problems.py
- solvers.py
https://gitlab.com/eig-icar-cnr/quantum-edge
"""

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .qubo import QuboModel, _add_squared_equality, exact_qubo_solve
from .quantum_numpy import solve_numpy_qaoa, qubo_energy_vector, qaoa_statevector


@dataclass
class EdgeCloudProblem:
    n_processes: int
    n_nodes: int = 3
    n_cloud: int = 1
    weights: tuple[int, ...] = (2,1,1,2,2,1,2,1,2,1)
    capacities: tuple[int, ...] = (3,3)

    def values(self, i: int) -> tuple[float, ...]:
        base = [(2,1,0),(3,1,0),(2,1,0),(2,1,0)]
        return base[i] if i < len(base) else (1,0,0)


def build_mastroianni_qubo(problem: EdgeCloudProblem, penalty_multiplier: float = 10.0) -> QuboModel:
    m = QuboModel()
    P, N = problem.n_processes, problem.n_nodes
    # Linear assignment reward, matching the upstream minimization of -value*x.
    for i in range(P):
        vals = problem.values(i)
        for j in range(N):
            m.add_linear(f"x::{i}::{j}", -float(vals[j]))
    objective_bound = max(1.0, sum(abs(v) for v in m.linear.values()))
    penalty = penalty_multiplier * (1.0 + objective_bound)
    for i in range(P):
        _add_squared_equality(m, 1.0, {f"x::{i}::{j}": -1.0 for j in range(N)}, penalty)
    for j in range(N - problem.n_cloud):
        cap = int(problem.capacities[j])
        terms = {}
        for i in range(P):
            w = problem.weights[i % len(problem.weights)]
            terms[f"x::{i}::{j}"] = float(w)
        nslack = int(math.ceil(math.log2(cap + 1))) if cap > 0 else 0
        for k in range(nslack):
            terms[f"b::{j}::{k}"] = float(2**k)
        _add_squared_equality(m, -float(cap), terms, penalty)
    m.metadata.update({"n_processes":P,"n_nodes":N,"n_cloud":problem.n_cloud,"penalty":penalty})
    return m


def _feasible_probability(model: QuboModel, probs: np.ndarray, problem: EdgeCloudProblem) -> float:
    n = len(model.variables); pos={v:i for i,v in enumerate(model.variables)}
    total=0.0
    for state,p in enumerate(probs):
        ok=True
        # one-hot
        for i in range(problem.n_processes):
            if sum((state>>pos[f"x::{i}::{j}"])&1 for j in range(problem.n_nodes)) != 1:
                ok=False; break
        if not ok: continue
        for j in range(problem.n_nodes-problem.n_cloud):
            load=0
            for i in range(problem.n_processes):
                load += problem.weights[i % len(problem.weights)] * ((state>>pos[f"x::{i}::{j}"])&1)
            if load > problem.capacities[j]: ok=False; break
        if ok: total += p
    return float(total)


def run_mastroianni_reproduction(process_counts=(2,3,4), reps_values=(1,2,3), seeds=(17,29,41), maxiter=60) -> pd.DataFrame:
    rows=[]
    for P in process_counts:
        problem=EdgeCloudProblem(n_processes=P, capacities=((3,2) if P==3 else (3,3)))
        model=build_mastroianni_qubo(problem)
        if len(model.variables)>14:
            continue
        energies=qubo_energy_vector(model,max_qubits=14); exact=float(energies.min())
        for reps in reps_values:
            for seed in seeds:
                bits, runtime, meta=solve_numpy_qaoa(model,reps=reps,maxiter=maxiter,seed=seed,warm_start=False,shots=2048,restarts=2,max_qubits=14)
                params=np.asarray(meta["optimized_parameters"],float)
                sv=qaoa_statevector(energies,params,len(model.variables),reps,None)
                probs=np.abs(sv)**2
                rows.append({
                    "processes":P,"reps":reps,"seed":seed,"qubits":len(model.variables),
                    "p_opt":meta["best_solution_probability"],"p_feasible":_feasible_probability(model,probs,problem),
                    "expected_gap":meta["expected_qubo_energy"]-exact,"runtime_s":runtime,
                })
    return pd.DataFrame(rows)
