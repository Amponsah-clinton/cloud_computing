from __future__ import annotations
from dataclasses import replace
import numpy as np
import pandas as pd

from .models import Candidate, CloudInstance
from .config import ObjectiveWeights
from .candidates import score_candidates
from .ruparel_port import generate_signal_scenarios, cvar


def apply_scenario_cvar_scores(
    instance: CloudInstance,
    candidates: list[Candidate],
    weights: ObjectiveWeights,
    n_scenarios: int = 80,
    alpha: float = 0.90,
    risk_blend: float = 0.65,
    seed: int = 17,
) -> tuple[list[Candidate], pd.DataFrame]:
    """Replace simple mean+std risk with scenario expected/CVaR robustification.

    robust_metric = (1-risk_blend)*E[metric] + risk_blend*CVaR_alpha(metric).
    Renewable uncertainty is propagated into scenario grid energy before carbon/cost.
    """
    price, carbon, renew = generate_signal_scenarios(instance, n_scenarios, seed=seed, ood=False)
    regions=sorted(instance.signals.region.unique()); rix={r:i for i,r in enumerate(regions)}
    out=[]; rows=[]
    for cand in candidates:
        i=rix[cand.region]; t=int(cand.slot)
        grid = cand.energy_kwh * np.maximum(0.0, 1.0-renew[:,i,t])
        carb = grid*carbon[:,i,t]
        cost = grid*price[:,i,t]
        mc=float(carb.mean()); mp=float(cost.mean()); cc=cvar(carb,alpha); cp=cvar(cost,alpha)
        rc=(1-risk_blend)*mc+risk_blend*cc
        rp=(1-risk_blend)*mp+risk_blend*cp
        out.append(replace(cand, robust_carbon_kg=rc, robust_cost_usd=rp))
        rows.append({"candidate_id":cand.id,"job_id":cand.job_id,"mean_carbon_kg":mc,"cvar_carbon_kg":cc,
                     "mean_cost_usd":mp,"cvar_cost_usd":cp,"robust_carbon_kg":rc,"robust_cost_usd":rp})
    return score_candidates(out, weights), pd.DataFrame(rows)
