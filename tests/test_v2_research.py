import numpy as np

from qgreencarbon.config import ObjectiveWeights
from qgreencarbon.candidates import enumerate_candidates
from qgreencarbon.metrics import evaluate_schedule
from qgreencarbon.ruparel_port import (
    REAL_CARBON, REAL_PRICE, REAL_RENEW,
    build_ruparel_calibrated_instance, generate_signal_scenarios,
)
from qgreencarbon.risk_scoring import apply_scenario_cvar_scores
from qgreencarbon.decomposition import qubit_budgeted_conflict_batches, conflict_weights
from qgreencarbon.advanced_studies import run_decomposition_scaling
from qgreencarbon.hybrid_v2 import dws_qaoa_schedule
from qgreencarbon.mastroianni_port import EdgeCloudProblem, build_mastroianni_qubo, _feasible_probability
from qgreencarbon.quantum_numpy import qubo_energy_vector, solve_numpy_qaoa, qaoa_statevector


def test_ruparel_profiles_are_embedded_exactly():
    inst = build_ruparel_calibrated_instance(n_jobs=6, seed=42)
    for r in range(3):
        sub = inst.signals[inst.signals.region == f"R{r+1}"].sort_values("slot")
        assert np.allclose(sub.carbon_kg_kwh.to_numpy(), REAL_CARBON[r])
        assert np.allclose(sub.price_usd_kwh.to_numpy(), REAL_PRICE[r])
        assert np.allclose(sub.renewable_share.to_numpy(), REAL_RENEW[r])


def test_ood_signal_generator_is_mean_shifted_and_shape_correct():
    inst = build_ruparel_calibrated_instance(n_jobs=6, seed=42)
    pn, cn, rn = generate_signal_scenarios(inst, n_scenarios=300, seed=9, ood=False)
    po, co, ro = generate_signal_scenarios(inst, n_scenarios=300, seed=9, ood=True)
    assert pn.shape == cn.shape == rn.shape == (300, 3, 24)
    assert po.shape == co.shape == ro.shape == (300, 3, 24)
    assert co.mean() > cn.mean()
    assert po.mean() > pn.mean()
    assert ro.mean() < rn.mean()


def test_qbcd_respects_qubit_budget_and_beats_fixed_conflict_capture():
    factory = lambda n: build_ruparel_calibrated_instance(n_jobs=n, seed=42)
    df = run_decomposition_scaling(factory, job_counts=(6, 12, 24), top_k=3, qubit_budget=12)
    assert (df.qbcd_max_qubits <= 12).all()
    assert (df.qbcd_max_qubits < df.direct_qubits).all()
    assert (df.conflict_capture >= df.fixed_conflict_capture - 1e-12).all()
    assert (df.reduction_pct > 90.0).all()


def test_dws_qaoa_produces_feasible_schedule_with_budget_guarantee():
    inst = build_ruparel_calibrated_instance(n_jobs=6, seed=14)
    raw = enumerate_candidates(inst, 0.0)
    risk, _ = apply_scenario_cvar_scores(
        inst, raw,
        ObjectiveWeights(carbon=.50, cost=.30, energy=.05, response_time=.15),
        n_scenarios=30, alpha=.90, risk_blend=.70, seed=31,
    )
    result = dws_qaoa_schedule(
        inst, risk, method="warm_qaoa", qubit_budget=10, top_k=2,
        reps=1, maxiter=25, shots=1024, seed=13,
    )
    metrics = evaluate_schedule(inst, result)
    assert metrics["scheduled_fraction"] == 1.0
    assert metrics["sla_violation_rate"] == 0.0
    assert metrics["capacity_violation"] <= 1e-12
    assert max(b["n_qubits"] for b in result.metadata["batches"]) <= 10


def test_mastroianni_structural_qaoa_path_is_probabilistically_valid():
    problem = EdgeCloudProblem(n_processes=2, capacities=(3, 3))
    model = build_mastroianni_qubo(problem)
    energies = qubo_energy_vector(model, max_qubits=14)
    bits, runtime, meta = solve_numpy_qaoa(
        model, reps=1, maxiter=25, seed=17, warm_start=False,
        shots=1024, restarts=1, max_qubits=14,
    )
    params = np.asarray(meta["optimized_parameters"], float)
    sv = qaoa_statevector(energies, params, len(model.variables), 1, None)
    probs = np.abs(sv) ** 2
    pf = _feasible_probability(model, probs, problem)
    assert runtime > 0
    assert np.isclose(probs.sum(), 1.0, atol=1e-9)
    assert 0.0 <= meta["best_solution_probability"] <= 1.0
    assert 0.0 <= pf <= 1.0
    assert np.isfinite(meta["expected_qubo_energy"])


def test_dws_qaoa_tight_budget_fallback_is_feasible():
    """Regression for the residual-capacity over-budget fallback path."""
    inst = build_ruparel_calibrated_instance(n_jobs=5, seed=23)
    raw = enumerate_candidates(inst, 0.0)
    risk, _ = apply_scenario_cvar_scores(
        inst, raw,
        ObjectiveWeights(carbon=.50, cost=.30, energy=.05, response_time=.15),
        n_scenarios=12, alpha=.90, risk_blend=.70, seed=123,
    )
    result = dws_qaoa_schedule(
        inst, risk, method="exact", qubit_budget=1, top_k=3,
        reps=1, maxiter=10, shots=256, seed=23,
    )
    metrics = evaluate_schedule(inst, result)
    assert metrics["scheduled_fraction"] == 1.0
    assert metrics["sla_violation_rate"] == 0.0
    assert metrics["capacity_violation"] <= 1e-12
    assert max(b["n_qubits"] for b in result.metadata["batches"]) <= 1
