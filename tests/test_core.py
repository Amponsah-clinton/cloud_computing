from qgreencarbon.config import ExperimentConfig
from qgreencarbon.data import generate_demo_instance
from qgreencarbon.candidates import enumerate_candidates, score_candidates, select_top_k_diverse
from qgreencarbon.classical import solve_milp, greedy_schedule
from qgreencarbon.metrics import evaluate_schedule
from qgreencarbon.qubo import build_batch_qubo, exact_qubo_solve, decode_candidate_bits


def tiny():
    cfg = ExperimentConfig(seed=3, n_jobs=4, n_regions=2, n_slots=6, top_k_candidates=2, batch_size=2, stress_scenarios=10)
    inst = generate_demo_instance(cfg)
    full = score_candidates(enumerate_candidates(inst, cfg.risk_aversion), cfg.objective)
    return cfg, inst, full


def test_every_job_has_candidates():
    cfg, inst, full = tiny()
    assert {j.id for j in inst.jobs} <= {c.job_id for c in full}


def test_milp_is_feasible():
    cfg, inst, full = tiny()
    res = solve_milp(inst, full)
    m = evaluate_schedule(inst, res)
    assert m["scheduled_fraction"] == 1.0
    assert m["sla_violation_rate"] == 0.0
    assert m["capacity_violation"] <= 1e-12


def test_milp_not_worse_than_greedy_score():
    cfg, inst, full = tiny()
    exact = solve_milp(inst, full)
    greedy = greedy_schedule(inst, full, "score")
    assert exact.objective_value <= greedy.objective_value + 1e-9


def test_qubo_penalty_solution_assigns_batch_once():
    cfg, inst, full = tiny()
    reduced = select_top_k_diverse(full, 2)
    batch = [j.id for j in inst.jobs[:2]]
    residual = {(n.id, t): n.capacity_units for n in inst.nodes for t in range(cfg.n_slots)}
    model = build_batch_qubo(inst, batch, reduced, residual, penalty_multiplier=20.0)
    bits, _ = exact_qubo_solve(model, max_variables=22)
    decoded = decode_candidate_bits(model, bits)
    counts = {j: 0 for j in batch}
    for c in decoded:
        counts[c.job_id] += 1
    assert all(v == 1 for v in counts.values())
