from __future__ import annotations

"""Compatibility/reproduction layer derived from the public Ruparel (2026)
Carbon-Aware-Scheduler v4.2 implementation.

This module does not redistribute the upstream script.  It ports the specific
signal calibration, uncertainty, adaptive ambiguity, CVaR and OOD stress ideas
needed by QGreenCloud into the unified heterogeneous resource model used here.

Upstream implementation:
https://github.com/Hardik27/Carbon-Aware-Scheduler/blob/main/scheduler_v4_2.py
"""

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import generate_demo_instance
from .models import CloudInstance, ScheduleResult

# Embedded real-data profiles from the authors' v4.2 code (CAISO, 5 Aug 2025).
# Region mapping in this repository: R1=Bay Area, R2=Los Angeles, R3=Sacramento.
REAL_CARBON = np.array([
    [0.4269,0.4199,0.4172,0.4229,0.4267,0.4293,0.4305,0.4310,0.3786,0.4450,0.4286,0.4276,
     0.3938,0.4262,0.0500,0.4346,0.4499,0.4518,0.4428,0.4435,0.4277,0.4184,0.4172,0.4179],
    [0.4569,0.4499,0.4472,0.4529,0.4567,0.4593,0.4605,0.4610,0.4086,0.4750,0.4586,0.4576,
     0.4238,0.4562,0.0783,0.4646,0.4799,0.4818,0.4728,0.4735,0.4577,0.4484,0.4472,0.4479],
    [0.4069,0.3999,0.3972,0.4029,0.4067,0.4093,0.4105,0.4110,0.3586,0.4250,0.4086,0.4076,
     0.3738,0.4062,0.0500,0.4146,0.4299,0.4318,0.4228,0.4235,0.4077,0.3984,0.3972,0.3979],
], dtype=float)

REAL_PRICE = np.array([
    [0.0345,0.0417,0.0464,0.0480,0.0452,0.0443,0.0356,0.0424,0.0399,0.0393,0.0384,0.0389,
     0.0402,0.0415,0.0306,0.0269,0.0275,0.0249,0.0258,0.0258,0.0265,0.0272,0.0314,0.0314],
    [0.0358,0.0434,0.0483,0.0499,0.0470,0.0461,0.0370,0.0441,0.0415,0.0409,0.0399,0.0404,
     0.0418,0.0432,0.0318,0.0280,0.0286,0.0259,0.0268,0.0268,0.0276,0.0283,0.0327,0.0327],
    [0.0334,0.0405,0.0450,0.0466,0.0438,0.0430,0.0345,0.0411,0.0387,0.0381,0.0373,0.0377,
     0.0390,0.0403,0.0297,0.0261,0.0267,0.0241,0.0250,0.0250,0.0257,0.0264,0.0305,0.0305],
], dtype=float)

REAL_RENEW = np.array([
    [0.1889,0.1998,0.2040,0.1951,0.1892,0.1851,0.1833,0.1825,0.2643,0.1606,0.1862,0.1878,
     0.2406,0.1900,0.7800,0.1769,0.1530,0.1500,0.1641,0.1630,0.1876,0.2021,0.2040,0.2029],
    [0.1589,0.1698,0.1740,0.1651,0.1592,0.1551,0.1533,0.1525,0.2343,0.1306,0.1562,0.1578,
     0.2106,0.1600,0.7500,0.1469,0.1230,0.1200,0.1341,0.1330,0.1576,0.1721,0.1740,0.1729],
    [0.2089,0.2198,0.2240,0.2151,0.2092,0.2051,0.2033,0.2025,0.2843,0.1806,0.2062,0.2078,
     0.2606,0.2100,0.8000,0.1969,0.1730,0.1700,0.1841,0.1830,0.2076,0.2221,0.2240,0.2229],
], dtype=float)


@dataclass
class AdaptiveAmbiguity:
    mu: np.ndarray
    var: np.ndarray
    rho: float
    lambda_ewma: float = 0.15
    gamma_rho: float = 0.20

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> "AdaptiveAmbiguity":
        samples = np.asarray(samples, dtype=float)
        mu = samples.mean(axis=0)
        var = samples.var(axis=0) + 1e-10
        distances = np.linalg.norm(samples - mu, axis=1)
        rho = max(0.01, float(np.quantile(distances, 0.90)))
        return cls(mu=mu, var=var, rho=rho)

    def update(self, observation: np.ndarray, forecast: np.ndarray) -> None:
        self.mu = (1.0 - self.lambda_ewma) * self.mu + self.lambda_ewma * observation
        err = observation - self.mu
        self.var = (1.0 - self.lambda_ewma) * self.var + self.lambda_ewma * err**2
        ferr = float(np.linalg.norm(observation - forecast))
        self.rho = max(1e-4, (1.0 - self.gamma_rho) * self.rho + self.gamma_rho * ferr)


def build_ruparel_calibrated_instance(n_jobs: int = 36, seed: int = 42) -> CloudInstance:
    """Create the heterogeneous QGreenCloud model using Ruparel's embedded 24h profiles."""
    cfg = ExperimentConfig(seed=seed, n_jobs=n_jobs, n_regions=3, n_slots=24, slot_minutes=60)
    inst = generate_demo_instance(cfg)
    rows = []
    for r in range(3):
        for t in range(24):
            # Uncertainty bands match the scale of the v4.2 scenario perturbations.
            c = REAL_CARBON[r, t]
            p = REAL_PRICE[r, t]
            rows.append({
                "region": f"R{r+1}",
                "slot": t,
                "price_usd_kwh": float(p),
                "carbon_kg_kwh": float(c),
                "renewable_share": float(REAL_RENEW[r, t]),
                "carbon_std": float(0.020 + 0.10 * c),
                "price_std": float(0.004 + 0.08 * p),
            })
    inst.signals = pd.DataFrame(rows)
    return inst


def generate_signal_scenarios(instance: CloudInstance, n_scenarios: int = 100, seed: int = 7,
                              ood: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scenario cube aligned with Ruparel v4.2 uncertainty/OOD stress logic.

    Returns arrays of shape (S, R, T): price, carbon, renewable_share.
    """
    rng = np.random.default_rng(seed)
    regions = sorted(instance.signals.region.unique())
    slots = sorted(instance.signals.slot.unique())
    R, T = len(regions), len(slots)
    base_p = np.zeros((R, T)); base_c = np.zeros((R, T)); base_r = np.zeros((R, T))
    for i, region in enumerate(regions):
        sub = instance.signals[instance.signals.region == region].sort_values("slot")
        base_p[i] = sub.price_usd_kwh.to_numpy(float)
        base_c[i] = sub.carbon_kg_kwh.to_numpy(float)
        base_r[i] = sub.renewable_share.to_numpy(float)

    price = np.zeros((n_scenarios, R, T)); carbon = np.zeros_like(price); renew = np.zeros_like(price)
    for s in range(n_scenarios):
        sp = rng.normal(1.10 if ood else 1.0, 0.08 if ood else 0.06)
        sc = rng.normal(1.08 if ood else 1.0, 0.10 if ood else 0.08)
        sr = rng.normal(0.95 if ood else 1.0, 0.10 if ood else 0.08)
        for i in range(R):
            price[s, i] = np.clip(base_p[i] * sp + rng.normal(0, 0.004 if not ood else 0.010, T), 0.005, 0.65)
            carbon[s, i] = np.clip(base_c[i] * sc + rng.normal(0, 0.020 if not ood else 0.050, T), 0.03, 1.30)
            renew[s, i] = np.clip(base_r[i] * sr + rng.normal(0, 0.030 if not ood else 0.060, T), 0.0, 1.0)
        if ood:
            spike_slots = rng.choice(T, size=max(1, T // 6), replace=False)
            price[s, :, spike_slots] *= 1.25
            carbon[s, :, spike_slots] *= 1.30
            renew[s, :, spike_slots] *= 0.70
    return price, carbon, renew


def adaptive_ambiguity_trace(instance: CloudInstance, n_samples: int = 20, epochs: int = 8,
                             seed: int = 11) -> pd.DataFrame:
    p, c, r = generate_signal_scenarios(instance, n_samples, seed=seed, ood=False)
    pflat = p.reshape(n_samples, -1); cflat = c.reshape(n_samples, -1); rflat = r.reshape(n_samples, -1)
    ap = AdaptiveAmbiguity.from_samples(pflat)
    ac = AdaptiveAmbiguity.from_samples(cflat)
    ar = AdaptiveAmbiguity.from_samples(rflat)
    forecast_p = pflat.mean(axis=0); forecast_c = cflat.mean(axis=0); forecast_r = rflat.mean(axis=0)
    rng = np.random.default_rng(seed + 99)
    rows = []
    for e in range(epochs):
        s = int(rng.integers(0, n_samples))
        ap.update(pflat[s], forecast_p); ac.update(cflat[s], forecast_c); ar.update(rflat[s], forecast_r)
        rows.append({"epoch": e + 1, "rho_price": ap.rho, "rho_carbon": ac.rho, "rho_renew": ar.rho})
    return pd.DataFrame(rows)


def cvar(values: np.ndarray, alpha: float = 0.90) -> float:
    values = np.asarray(values, float)
    k = max(1, int(np.ceil((1.0 - alpha) * len(values))))
    return float(np.sort(values)[-k:].mean())


def evaluate_schedule_ood(instance: CloudInstance, result: ScheduleResult, n_scenarios: int = 300,
                          alpha: float = 0.90, seed: int = 1234, ood: bool = True) -> pd.DataFrame:
    price, carbon, renew = generate_signal_scenarios(instance, n_scenarios, seed, ood=ood)
    regions = sorted(instance.signals.region.unique()); rix = {r:i for i,r in enumerate(regions)}
    rows = []
    for s in range(n_scenarios):
        tc = 0.0; tp = 0.0
        for a in result.assignments:
            i = rix[a.region]; t = int(a.slot)
            # Recompute grid fraction with scenario renewable signal rather than freezing the nominal fraction.
            grid_energy = a.energy_kwh * max(0.0, 1.0 - renew[s, i, t])
            tc += grid_energy * carbon[s, i, t]
            tp += grid_energy * price[s, i, t]
        rows.append({"scenario": s, "algorithm": result.algorithm, "carbon_kg": tc, "cost_usd": tp})
    df = pd.DataFrame(rows)
    df.attrs["cvar_carbon"] = cvar(df.carbon_kg.to_numpy(), alpha)
    df.attrs["cvar_cost"] = cvar(df.cost_usd.to_numpy(), alpha)
    return df
