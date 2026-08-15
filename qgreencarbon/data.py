from __future__ import annotations
import math
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .models import CloudInstance, Job, ResourceNode


def _region_profiles(n_regions: int, n_slots: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_regions):
        region = f"R{r+1}"
        phase = 2 * math.pi * r / max(n_regions, 1)
        carbon_base = [0.52, 0.27, 0.40, 0.34][r % 4]
        price_base = [0.15, 0.11, 0.13, 0.10][r % 4]
        for t in range(n_slots):
            angle = 2 * math.pi * t / n_slots
            solar = max(0.0, math.sin(angle - math.pi / 2))
            renewable = np.clip(0.08 + 0.50 * solar + 0.08 * math.sin(angle + phase), 0.02, 0.75)
            carbon = np.clip(
                carbon_base + 0.10 * math.sin(angle + phase) - 0.20 * renewable + rng.normal(0, 0.012),
                0.06,
                0.75,
            )
            price = np.clip(
                price_base + 0.035 * math.sin(angle - 0.4 + phase / 2) + rng.normal(0, 0.004),
                0.055,
                0.30,
            )
            rows.append(
                {
                    "region": region,
                    "slot": t,
                    "price_usd_kwh": float(price),
                    "carbon_kg_kwh": float(carbon),
                    "renewable_share": float(renewable),
                    "carbon_std": float(0.035 + 0.015 * abs(math.sin(angle + phase))),
                    "price_std": float(0.008 + 0.004 * abs(math.cos(angle))),
                }
            )
    return pd.DataFrame(rows)


def generate_demo_instance(config: ExperimentConfig | None = None) -> CloudInstance:
    """Generate a deterministic, heterogeneous research sanity-check instance.

    Synthetic data are intentionally used only to validate algorithms and plotting.
    Replace the signals/jobs with real traces for publishable experiments.
    """
    config = config or ExperimentConfig()
    rng = np.random.default_rng(config.seed)
    regions = [f"R{i+1}" for i in range(config.n_regions)]
    signals = _region_profiles(config.n_regions, config.n_slots, config.seed + 100)

    nodes: list[ResourceNode] = []
    for i, region in enumerate(regions):
        nodes.append(
            ResourceNode(
                id=f"{region}-CPU",
                region=region,
                kind="cpu",
                capacity_units=18 + (i % 2) * 2,
                throughput_units_per_s=780.0 + 80 * i,
                active_power_kw=0.32 + 0.025 * i,
                pue=1.18 + 0.03 * i,
            )
        )
        nodes.append(
            ResourceNode(
                id=f"{region}-GPU",
                region=region,
                kind="gpu",
                capacity_units=14 + (i % 2) * 2,
                throughput_units_per_s=2400.0 + 180 * i,
                active_power_kw=0.72 + 0.035 * i,
                pue=1.18 + 0.03 * i,
            )
        )

    latency = {}
    for a in regions:
        for b in regions:
            if a == b:
                latency[(a, b)] = 8.0
            else:
                ia, ib = regions.index(a), regions.index(b)
                latency[(a, b)] = 42.0 + 18.0 * abs(ia - ib)

    jobs: list[Job] = []
    for j in range(config.n_jobs):
        release = int(rng.integers(0, max(1, config.n_slots - 4)))
        slack = int(rng.integers(2, min(6, config.n_slots - release) + 1))
        deadline = min(config.n_slots - 1, release + slack)
        gpu_required = bool(rng.random() < 0.28)
        environment = rng.choice(["either", "container", "vm"], p=[0.50, 0.32, 0.18]).item()
        jobs.append(
            Job(
                id=f"J{j+1:03d}",
                demand_units=int(rng.integers(2, 8)),
                work_units=float(rng.uniform(7_500, 42_000)),
                release_slot=release,
                deadline_slot=deadline,
                home_region=rng.choice(regions).item(),
                gpu_required=gpu_required,
                environment=environment,
                data_gb=float(rng.uniform(0.2, 6.0)),
            )
        )

    return CloudInstance(
        jobs=jobs,
        nodes=nodes,
        signals=signals,
        latency_ms=latency,
        slot_minutes=config.slot_minutes,
    )


def load_signals_csv(path: str) -> pd.DataFrame:
    """Load real carbon/price/renewable traces.

    Required columns:
    region, slot, price_usd_kwh, carbon_kg_kwh, renewable_share,
    carbon_std, price_std
    """
    df = pd.read_csv(path)
    required = {
        "region", "slot", "price_usd_kwh", "carbon_kg_kwh", "renewable_share",
        "carbon_std", "price_std"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Signals CSV is missing columns: {sorted(missing)}")
    return df


def load_jobs_csv(path: str) -> list[Job]:
    """Load workload traces preprocessed into the QGreenCarbon job schema."""
    df = pd.read_csv(path)
    required = {
        "id", "demand_units", "work_units", "release_slot", "deadline_slot",
        "home_region", "gpu_required", "environment", "data_gb"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Jobs CSV is missing columns: {sorted(missing)}")
    return [Job(**row) for row in df.to_dict(orient="records")]
