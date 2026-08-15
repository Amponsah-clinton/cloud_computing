from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ObjectiveWeights:
    """Weights are applied after per-candidate min-max normalization.

    SLA is enforced as a hard release/deadline feasibility rule by default, while
    utilization is reported as a system metric rather than double-counted in the
    objective. This avoids treating correlated metrics as independent objectives.
    """

    carbon: float = 0.35
    cost: float = 0.25
    energy: float = 0.10
    response_time: float = 0.30

    def normalized(self) -> "ObjectiveWeights":
        total = self.carbon + self.cost + self.energy + self.response_time
        if total <= 0:
            raise ValueError("At least one objective weight must be positive.")
        return ObjectiveWeights(
            carbon=self.carbon / total,
            cost=self.cost / total,
            energy=self.energy / total,
            response_time=self.response_time / total,
        )


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    n_jobs: int = 18
    n_regions: int = 3
    n_slots: int = 12
    slot_minutes: int = 30
    top_k_candidates: int = 4
    batch_size: int = 3
    risk_aversion: float = 1.0
    stress_scenarios: int = 250
    cvar_alpha: float = 0.90
    objective: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    qubo_penalty_multiplier: float = 12.0
    qaoa_reps: int = 1
    qaoa_maxiter: int = 80
    qaoa_shots: int = 1024
    quantum_seed: int = 123
    noisy_two_qubit_error: float = 0.02
