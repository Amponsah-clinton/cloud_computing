from __future__ import annotations
import numpy as np
import pandas as pd

from .models import Candidate, CloudInstance, ScheduleResult


def cvar(values: np.ndarray, alpha: float = 0.90) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan")
    q = np.quantile(values, alpha)
    tail = values[values >= q]
    return float(tail.mean()) if tail.size else float(q)


def evaluate_schedule(instance: CloudInstance, result: ScheduleResult) -> dict:
    jobs = instance.job_map()
    nodes = instance.node_map()
    assignments = result.assignments
    assigned_jobs = {c.job_id for c in assignments}
    unscheduled = len(jobs) - len(assigned_jobs)

    loads: dict[tuple[str, int], int] = {}
    for c in assignments:
        loads[(c.node_id, c.slot)] = loads.get((c.node_id, c.slot), 0) + c.demand_units

    active_utils = []
    fleet_utils = []
    for node in instance.nodes:
        for t in range(instance.signals.slot.min(), instance.signals.slot.max() + 1):
            u = loads.get((node.id, t), 0) / node.capacity_units
            fleet_utils.append(u)
            if u > 0:
                active_utils.append(u)

    violations = 0
    for c in assignments:
        j = jobs[c.job_id]
        if not (j.release_slot <= c.slot <= j.deadline_slot):
            violations += 1
    violations += unscheduled

    total_energy = sum(c.energy_kwh for c in assignments)
    total_grid = sum(c.grid_energy_kwh for c in assignments)
    total_carbon = sum(c.carbon_kg for c in assignments)
    total_cost = sum(c.cost_usd for c in assignments)
    mean_response = np.mean([c.response_time_s for c in assignments]) if assignments else np.nan
    p95_response = np.quantile([c.response_time_s for c in assignments], 0.95) if assignments else np.nan
    makespan = max((c.slot for c in assignments), default=-1)
    avg_active_util = float(np.mean(active_utils)) if active_utils else 0.0
    avg_fleet_util = float(np.mean(fleet_utils)) if fleet_utils else 0.0

    return {
        "energy_kwh": float(total_energy),
        "grid_energy_kwh": float(total_grid),
        "carbon_kg": float(total_carbon),
        "cost_usd": float(total_cost),
        "mean_response_s": float(mean_response),
        "p95_response_s": float(p95_response),
        "makespan_slot": int(makespan),
        "sla_violation_rate": float(violations / max(len(jobs), 1)),
        "active_utilization": avg_active_util,
        "fleet_utilization": avg_fleet_util,
        "scheduled_fraction": float(len(assigned_jobs) / max(len(jobs), 1)),
        "capacity_violation": float(max([max(0.0, loads[(n, t)] / nodes[n].capacity_units - 1.0) for n, t in loads] or [0.0])),
    }


def stress_test_schedule(
    instance: CloudInstance,
    result: ScheduleResult,
    n_scenarios: int,
    alpha: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    carbon_values = []
    cost_values = []
    for _ in range(n_scenarios):
        total_carbon = 0.0
        total_cost = 0.0
        for c in result.assignments:
            sig = instance.signal(c.region, c.slot)
            ci = max(0.0, rng.normal(float(sig.carbon_kg_kwh), float(sig.carbon_std)))
            price = max(0.0, rng.normal(float(sig.price_usd_kwh), float(sig.price_std)))
            total_carbon += c.grid_energy_kwh * ci
            total_cost += c.grid_energy_kwh * price
        carbon_values.append(total_carbon)
        cost_values.append(total_cost)
    carbon_values = np.asarray(carbon_values)
    cost_values = np.asarray(cost_values)
    return {
        "scenario_carbon_mean_kg": float(carbon_values.mean()),
        "scenario_carbon_std_kg": float(carbon_values.std(ddof=1)) if n_scenarios > 1 else 0.0,
        "scenario_carbon_cvar_kg": cvar(carbon_values, alpha),
        "scenario_cost_mean_usd": float(cost_values.mean()),
        "scenario_cost_std_usd": float(cost_values.std(ddof=1)) if n_scenarios > 1 else 0.0,
        "scenario_cost_cvar_usd": cvar(cost_values, alpha),
    }


def assignments_to_frame(results: list[ScheduleResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        for c in r.assignments:
            rows.append({"algorithm": r.algorithm, **c.__dict__})
    return pd.DataFrame(rows)
