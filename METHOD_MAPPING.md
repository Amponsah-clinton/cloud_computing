# QGreenCloud v2 — Method-to-Code Mapping

| Research mechanism | Mastroianni base | Ruparel base | QGreenCloud v2 extension | Code |
|---|---|---|---|---|
| Binary job assignment | Binary process-node variables | Job-region-time scheduling | Job-node-time-environment candidate binary | `models.py`, `candidates.py` |
| Exactly-one placement | Yes | Scheduling allocation constraint | Exact-one penalty/QUBO and exact MILP | `qubo.py`, `classical.py` |
| Capacity | Edge capacity + slack bits | Region/time capacity | Node/time residual capacity + QUBO slack | `qubo.py`, `hybrid_v2.py` |
| QUBO/Ising | Core method | No | Risk-aware placement coefficient inside constrained QUBO | `mastroianni_port.py`, `qubo.py` |
| QAOA | Core quantum baseline | No | DWS-QAOA + standard/continuous/feasible warm ablation | `quantum_numpy.py`, `hybrid_v2.py` |
| Carbon intensity | No central carbon model | Region/time carbon | Scenario carbon propagated from uncertain renewables | `ruparel_port.py`, `risk_scoring.py` |
| Electricity price | No | Region/time price | Expected/CVaR robust price coefficient | `ruparel_port.py`, `risk_scoring.py` |
| Renewables | No | Region/time renewable availability | Scenario renewable share changes grid energy before emissions/cost | `ruparel_port.py`, `risk_scoring.py` |
| Tail risk | No | CVaR/DRO | Candidate-level expectation/CVaR blend and matched OOD evaluation | `risk_scoring.py`, `ruparel_port.py` |
| Adaptive ambiguity | No | EWMA/refined ambiguity set | Reproduced uncertainty-radius experiment | `ruparel_port.py` |
| Strict binary placement | Yes | CVXPY path is continuous then projected | Exact binary MILP/QUBO throughout | `classical.py`, `qubo.py` |
| Heterogeneous compute | Abstract nodes | Data-center capacity | CPU/GPU + VM/container execution compatibility | `data.py`, `candidates.py` |
| Scaling solution | Small quantum problems | Classical decomposition/optimization | **QBCD** under an explicit logical-qubit budget | `decomposition.py` |
| Warm start | Initialization heuristics | Classical convex solution | **Feasible one-hot + exact slack-bit quantum seed** | `hybrid_v2.py`, `quantum_numpy.py` |
| Global consistency after decomposition | Not the focus | Classical global solver | Residual-capacity propagation between quantum batches | `hybrid_v2.py` |
| Strong reference | Classical comparisons | Multiple classical policies | Exact risk-aware HiGHS MILP + GA + policies under same model | `classical.py`, `advanced_studies.py` |
| Quantum metrics | Pbest, Pfeas, runtime | No | P(optimal), P(feasible), energy gap, qubits, depth, runtime | `mastroianni_port.py`, `advanced_studies.py` |
| OOD robustness | No | 1,000 OOD scenarios in paper | Matched OOD distributions, CVaR and ECDF for all schedulers | `ruparel_port.py`, `advanced_studies.py` |
| Publication figures | Quantum performance figures | Pareto/OOD/sensitivity figures | Hypothesis-driven joint cloud+quantum figure suite | `advanced_plots.py` |
