import numpy as np

from qgreencarbon.config import ObjectiveWeights
from qgreencarbon.ruparel_port import build_ruparel_calibrated_instance
from qgreencarbon.candidates import enumerate_candidates, score_candidates, select_top_k_diverse
from qgreencarbon.classical import solve_milp
from qgreencarbon.metrics import evaluate_schedule
from qgreencarbon.qubo import build_batch_qubo, exact_qubo_solve
from qgreencarbon.quantum_numpy import qubo_energy_vector, solve_numpy_qaoa
from qgreencarbon.advanced_studies import run_risk_pareto, run_decomposition_scaling


def _small_qubo(seed=7):
    inst = build_ruparel_calibrated_instance(n_jobs=5, seed=seed)
    scored = score_candidates(
        enumerate_candidates(inst, 0.0),
        ObjectiveWeights(carbon=.45, cost=.35, energy=.05, response_time=.15),
    )
    reduced = select_top_k_diverse(scored, 2)
    residual = {(n.id, t): n.capacity_units for n in inst.nodes for t in range(24)}
    jobs = [inst.jobs[0].id]
    model = build_batch_qubo(inst, jobs, [c for c in reduced if c.job_id in set(jobs)], residual, 12.0)
    return inst, model


def test_milp_feasible_across_multiple_seeds():
    for seed in range(5):
        inst = build_ruparel_calibrated_instance(n_jobs=8, seed=seed)
        scored = score_candidates(
            enumerate_candidates(inst, 0.0),
            ObjectiveWeights(carbon=.45, cost=.35, energy=.05, response_time=.15),
        )
        result = solve_milp(inst, scored)
        metrics = evaluate_schedule(inst, result)
        assert metrics["scheduled_fraction"] == 1.0
        assert metrics["sla_violation_rate"] == 0.0
        assert metrics["capacity_violation"] <= 1e-12


def test_energy_vector_matches_qubo_evaluator():
    _, model = _small_qubo()
    energies = qubo_energy_vector(model, max_qubits=14)
    for state in range(len(energies)):
        bits = {model.variables[i]: (state >> i) & 1 for i in range(len(model.variables))}
        assert np.isclose(energies[state], model.evaluate(bits), atol=1e-10)


def test_numpy_qaoa_executes_and_samples_exact_state():
    _, model = _small_qubo()
    _, exact_value = exact_qubo_solve(model, max_variables=18)
    bits, runtime, meta = solve_numpy_qaoa(
        model, reps=1, maxiter=35, seed=99, warm_start=True,
        shots=1024, restarts=2, max_qubits=14,
    )
    assert runtime > 0
    assert 0.0 <= meta["best_solution_probability"] <= 1.0
    assert np.isfinite(meta["expected_qubo_energy"])
    assert meta["sampled_optimum_seen"]
    assert np.isclose(model.evaluate(bits), exact_value, atol=1e-9)


def test_pareto_filter_returns_only_nondominated_points():
    inst = build_ruparel_calibrated_instance(n_jobs=7, seed=11)
    df = run_risk_pareto(inst, risk_blends=(0.0,), n_weights=9, n_scenarios=12, seed=101)
    p = df[df.pareto]
    assert len(p) >= 2
    for i, row in p.iterrows():
        other = p.drop(index=i)
        dominated = (
            (other.cost_usd <= row.cost_usd + 1e-12)
            & (other.carbon_kg <= row.carbon_kg + 1e-12)
            & ((other.cost_usd < row.cost_usd - 1e-12) | (other.carbon_kg < row.carbon_kg - 1e-12))
        )
        assert not dominated.any()


def test_qubo_decomposition_reduces_logical_variable_growth():
    factory = lambda n: build_ruparel_calibrated_instance(n_jobs=n, seed=13)
    df = run_decomposition_scaling(factory, job_counts=(6, 12, 18), top_k=3, qubit_budget=12)
    assert (df.direct_qubits >= df.topk_qubits).all()
    assert (df.topk_qubits >= df.qbcd_max_qubits).all()
    assert (df.qbcd_max_qubits <= 12).all()
    assert (df.reduction_pct > 0).all()
    assert df.direct_qubits.iloc[-1] > df.direct_qubits.iloc[0]
