from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Optional
import pandas as pd


@dataclass(frozen=True)
class Job:
    id: str
    demand_units: int
    work_units: float
    release_slot: int
    deadline_slot: int
    home_region: str
    gpu_required: bool = False
    environment: str = "either"  # vm, container, either
    data_gb: float = 1.0


@dataclass(frozen=True)
class ResourceNode:
    id: str
    region: str
    kind: str  # cpu or gpu
    capacity_units: int
    throughput_units_per_s: float
    active_power_kw: float
    pue: float
    supports_vm: bool = True
    supports_container: bool = True


@dataclass(frozen=True)
class Candidate:
    id: str
    job_id: str
    node_id: str
    region: str
    slot: int
    environment: str
    demand_units: int
    energy_kwh: float
    grid_energy_kwh: float
    cost_usd: float
    carbon_kg: float
    robust_carbon_kg: float
    robust_cost_usd: float
    response_time_s: float
    latency_ms: float
    score: float = 0.0
    carbon_norm: float = 0.0
    cost_norm: float = 0.0
    energy_norm: float = 0.0
    response_norm: float = 0.0


@dataclass
class CloudInstance:
    jobs: list[Job]
    nodes: list[ResourceNode]
    signals: pd.DataFrame
    latency_ms: Dict[tuple[str, str], float]
    slot_minutes: int

    def node_map(self) -> dict[str, ResourceNode]:
        return {n.id: n for n in self.nodes}

    def job_map(self) -> dict[str, Job]:
        return {j.id: j for j in self.jobs}

    def signal(self, region: str, slot: int) -> pd.Series:
        row = self.signals[(self.signals.region == region) & (self.signals.slot == slot)]
        if row.empty:
            raise KeyError(f"Missing signal for region={region}, slot={slot}")
        return row.iloc[0]


@dataclass
class ScheduleResult:
    algorithm: str
    assignments: list[Candidate]
    objective_value: float
    runtime_s: float
    metadata: dict
    metrics: Optional[dict] = None

    def assignment_map(self) -> dict[str, Candidate]:
        return {c.job_id: c for c in self.assignments}
