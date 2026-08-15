from __future__ import annotations
from dataclasses import replace
import numpy as np

from .config import ObjectiveWeights
from .models import Candidate, CloudInstance, Job, ResourceNode

_ENV_TIME = {"container": 1.02, "vm": 1.08}
_ENV_ENERGY = {"container": 1.015, "vm": 1.06}
_ENV_STARTUP_S = {"container": 0.20, "vm": 1.10}
_ENV_DEMAND = {"container": 1.00, "vm": 1.05}


def _allowed_envs(job: Job, node: ResourceNode) -> list[str]:
    supported = []
    if node.supports_container:
        supported.append("container")
    if node.supports_vm:
        supported.append("vm")
    if job.environment == "either":
        return supported
    return [job.environment] if job.environment in supported else []


def enumerate_candidates(instance: CloudInstance, risk_aversion: float = 1.0) -> list[Candidate]:
    candidates: list[Candidate] = []
    slot_s = instance.slot_minutes * 60.0

    for job in instance.jobs:
        for node in instance.nodes:
            if job.gpu_required and node.kind != "gpu":
                continue
            for env in _allowed_envs(job, node):
                demand = int(np.ceil(job.demand_units * _ENV_DEMAND[env]))
                if demand > node.capacity_units:
                    continue
                for t in range(job.release_slot, job.deadline_slot + 1):
                    signal = instance.signal(node.region, t)
                    compute_s = (job.work_units / node.throughput_units_per_s) * _ENV_TIME[env]
                    if compute_s > slot_s:
                        continue
                    latency_ms = instance.latency_ms[(job.home_region, node.region)] + 0.8 * job.data_gb
                    response_s = compute_s + latency_ms / 1000.0 + _ENV_STARTUP_S[env]
                    it_energy = node.active_power_kw * (compute_s / 3600.0) * _ENV_ENERGY[env]
                    facility_energy = it_energy * node.pue
                    renewable = float(signal.renewable_share)
                    grid_energy = facility_energy * max(0.0, 1.0 - renewable)
                    carbon_mean = float(signal.carbon_kg_kwh)
                    price_mean = float(signal.price_usd_kwh)
                    carbon_eff = carbon_mean + risk_aversion * float(signal.carbon_std)
                    price_eff = price_mean + risk_aversion * float(signal.price_std)
                    cid = f"{job.id}|{node.id}|t{t}|{env}"
                    candidates.append(
                        Candidate(
                            id=cid,
                            job_id=job.id,
                            node_id=node.id,
                            region=node.region,
                            slot=t,
                            environment=env,
                            demand_units=demand,
                            energy_kwh=float(facility_energy),
                            grid_energy_kwh=float(grid_energy),
                            cost_usd=float(grid_energy * price_mean),
                            carbon_kg=float(grid_energy * carbon_mean),
                            robust_carbon_kg=float(grid_energy * carbon_eff),
                            robust_cost_usd=float(grid_energy * price_eff),
                            response_time_s=float(response_s),
                            latency_ms=float(latency_ms),
                        )
                    )
    missing_jobs = {j.id for j in instance.jobs} - {c.job_id for c in candidates}
    if missing_jobs:
        raise RuntimeError(f"No feasible candidate for jobs: {sorted(missing_jobs)}")
    return candidates


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def score_candidates(candidates: list[Candidate], weights: ObjectiveWeights) -> list[Candidate]:
    w = weights.normalized()
    carbon = _minmax(np.asarray([c.robust_carbon_kg for c in candidates], dtype=float))
    cost = _minmax(np.asarray([c.robust_cost_usd for c in candidates], dtype=float))
    energy = _minmax(np.asarray([c.energy_kwh for c in candidates], dtype=float))
    response = _minmax(np.asarray([c.response_time_s for c in candidates], dtype=float))

    out = []
    for i, c in enumerate(candidates):
        score = w.carbon * carbon[i] + w.cost * cost[i] + w.energy * energy[i] + w.response_time * response[i]
        out.append(
            replace(
                c,
                score=float(score),
                carbon_norm=float(carbon[i]),
                cost_norm=float(cost[i]),
                energy_norm=float(energy[i]),
                response_norm=float(response[i]),
            )
        )
    return out


def select_top_k_diverse(candidates: list[Candidate], top_k: int) -> list[Candidate]:
    """Reduce quantum variables while preserving geographic diversity.

    For each job: reserve its best option in as many different regions as possible,
    then fill remaining slots by global score. This is the first level of the
    proposed decomposition and is intentionally absent from the two base papers.
    """
    by_job: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_job.setdefault(c.job_id, []).append(c)

    chosen: list[Candidate] = []
    for job_id, options in by_job.items():
        options = sorted(options, key=lambda x: (x.score, x.slot, x.node_id))
        selected: list[Candidate] = []
        used_regions: set[str] = set()
        for c in options:
            if c.region not in used_regions and len(selected) < top_k:
                selected.append(c)
                used_regions.add(c.region)
        selected_ids = {c.id for c in selected}
        for c in options:
            if len(selected) >= top_k:
                break
            if c.id not in selected_ids:
                selected.append(c)
                selected_ids.add(c.id)
        chosen.extend(selected)
    return chosen
