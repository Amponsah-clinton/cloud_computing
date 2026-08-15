from __future__ import annotations
from dataclasses import dataclass, field
from itertools import combinations
import math
import numpy as np

from .models import Candidate, CloudInstance


@dataclass
class QuboModel:
    variables: list[str] = field(default_factory=list)
    linear: dict[str, float] = field(default_factory=dict)
    quadratic: dict[tuple[str, str], float] = field(default_factory=dict)
    constant: float = 0.0
    candidate_by_var: dict[str, Candidate] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def add_var(self, name: str) -> None:
        if name not in self.variables:
            self.variables.append(name)
            self.linear.setdefault(name, 0.0)

    def add_linear(self, name: str, coeff: float) -> None:
        self.add_var(name)
        self.linear[name] = self.linear.get(name, 0.0) + float(coeff)

    def add_quadratic(self, a: str, b: str, coeff: float) -> None:
        if a == b:
            self.add_linear(a, coeff)  # x^2 = x for binary variables
            return
        self.add_var(a); self.add_var(b)
        key = tuple(sorted((a, b)))
        self.quadratic[key] = self.quadratic.get(key, 0.0) + float(coeff)

    def evaluate(self, bits: dict[str, int] | np.ndarray) -> float:
        if isinstance(bits, np.ndarray):
            vals = {v: int(bits[i]) for i, v in enumerate(self.variables)}
        else:
            vals = bits
        f = self.constant
        for v, c in self.linear.items():
            f += c * vals.get(v, 0)
        for (a, b), c in self.quadratic.items():
            f += c * vals.get(a, 0) * vals.get(b, 0)
        return float(f)


def _add_squared_equality(model: QuboModel, constant: float, terms: dict[str, float], penalty: float) -> None:
    """Add penalty * (constant + sum_i a_i x_i)^2 to a binary QUBO."""
    model.constant += penalty * constant * constant
    names = list(terms)
    for name, a in terms.items():
        model.add_linear(name, penalty * (a * a + 2.0 * constant * a))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            model.add_quadratic(a, b, penalty * 2.0 * terms[a] * terms[b])


def build_batch_qubo(
    instance: CloudInstance,
    batch_job_ids: list[str],
    candidates: list[Candidate],
    residual_capacity: dict[tuple[str, int], int],
    penalty_multiplier: float = 12.0,
) -> QuboModel:
    """Construct a Mastroianni-style penalty QUBO for one decomposed batch.

    Exact-one assignment is encoded as (1-sum x)^2. Potentially binding capacity
    inequalities are transformed into equalities with binary slack variables,
    exactly following the same penalty principle used in the quantum base paper.
    """
    model = QuboModel()
    options = [c for c in candidates if c.job_id in set(batch_job_ids)]
    by_job: dict[str, list[Candidate]] = {j: [] for j in batch_job_ids}
    for c in options:
        by_job[c.job_id].append(c)
        v = f"x::{c.id}"
        model.add_linear(v, c.score)
        model.candidate_by_var[v] = c

    for job_id in batch_job_ids:
        if not by_job[job_id]:
            raise RuntimeError(f"No QUBO candidates left for {job_id}")

    objective_bound = max(1.0, sum(abs(c.score) for c in options))
    penalty = penalty_multiplier * (1.0 + objective_bound)

    # Each job is assigned exactly once.
    for job_id, job_options in by_job.items():
        terms = {f"x::{c.id}": -1.0 for c in job_options}
        _add_squared_equality(model, constant=1.0, terms=terms, penalty=penalty)

    # Capacity: sum d*x + slack = residual capacity.
    by_resource: dict[tuple[str, int], list[Candidate]] = {}
    for c in options:
        by_resource.setdefault((c.node_id, c.slot), []).append(c)

    slack_count = 0
    for key, res_options in by_resource.items():
        cap = int(residual_capacity[key])
        if cap < 0:
            raise ValueError(f"Negative residual capacity for {key}")
        max_possible = sum(c.demand_units for c in res_options)
        # If all candidate variables could be 1 and still fit, no inequality can bind.
        if max_possible <= cap:
            continue
        terms: dict[str, float] = {f"x::{c.id}": -float(c.demand_units) for c in res_options}
        # cap - sum(d x) - slack = 0
        n_bits = int(math.ceil(math.log2(cap + 1))) if cap > 0 else 0
        for k in range(n_bits):
            s = f"s::{key[0]}::t{key[1]}::b{k}"
            terms[s] = -float(2**k)
            slack_count += 1
        _add_squared_equality(model, constant=float(cap), terms=terms, penalty=penalty)

    model.metadata.update({
        "penalty": penalty,
        "n_candidate_variables": len(model.candidate_by_var),
        "n_slack_variables": slack_count,
        "n_qubits": len(model.variables),
        "batch_jobs": list(batch_job_ids),
    })
    return model


def decode_candidate_bits(model: QuboModel, bits: dict[str, int]) -> list[Candidate]:
    return [model.candidate_by_var[v] for v, c in model.candidate_by_var.items() if int(bits.get(v, 0)) == 1]


def exact_qubo_solve(model: QuboModel, max_variables: int = 22) -> tuple[dict[str, int], float]:
    """Brute-force QUBO validator for tiny subproblems only."""
    n = len(model.variables)
    if n > max_variables:
        raise ValueError(f"Exact QUBO enumeration requires <= {max_variables} vars; got {n}.")
    best_value = float("inf")
    best_bits = None
    for state in range(1 << n):
        bits = {model.variables[i]: (state >> i) & 1 for i in range(n)}
        value = model.evaluate(bits)
        if value < best_value:
            best_value = value
            best_bits = bits
    assert best_bits is not None
    return best_bits, float(best_value)


def count_qubo_variables(
    batch_job_ids: list[str],
    candidates: list[Candidate],
    residual_capacity: dict[tuple[str, int], int],
) -> dict:
    """Count binary variables without constructing all quadratic coefficients.

    This exactly mirrors the variable accounting used by ``build_batch_qubo``:
    one binary variable per retained placement candidate plus binary slack bits
    only for potentially binding capacity inequalities.
    """
    job_set = set(batch_job_ids)
    options = [c for c in candidates if c.job_id in job_set]
    by_job = {j: 0 for j in batch_job_ids}
    for c in options:
        by_job[c.job_id] += 1
    missing = [j for j, n in by_job.items() if n == 0]
    if missing:
        raise RuntimeError(f"No QUBO candidates left for jobs: {missing}")

    by_resource: dict[tuple[str, int], list[Candidate]] = {}
    for c in options:
        by_resource.setdefault((c.node_id, c.slot), []).append(c)

    slack = 0
    binding = 0
    for key, res_options in by_resource.items():
        cap = int(residual_capacity[key])
        max_possible = sum(c.demand_units for c in res_options)
        if max_possible > cap:
            binding += 1
            slack += int(math.ceil(math.log2(cap + 1))) if cap > 0 else 0
    return {
        "n_candidate_variables": len(options),
        "n_slack_variables": slack,
        "n_qubits": len(options) + slack,
        "n_binding_capacity_constraints": binding,
    }
