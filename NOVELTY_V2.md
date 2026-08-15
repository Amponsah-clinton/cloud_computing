# QGreenCloud v2 — Clear Research Novelty

## Recommended title

**QGreenCloud: A Risk-Aware Decomposed Hybrid Quantum-Classical Framework for Carbon-Aware Workload Placement in Heterogeneous Cloud Data Centers**

## Proposed algorithm

**DWS-QAOA:** Decomposed Warm-Start Quantum Approximate Optimization Algorithm.

The decomposition mechanism is **QBCD:** Qubit-Budgeted Conflict-Aware Decomposition.

## The gap created by the two base papers

Mastroianni et al. demonstrate that constrained Cloud/Edge assignment can be encoded for QAOA/VQE, but their quantum experiments address small assignment problems and do not make time/location-varying carbon, electricity price, renewable availability, or carbon-tail risk central scheduling variables.

Ruparel models geo-distributed cost, carbon, renewables, SLA constraints, uncertainty, CVaR, and OOD stress, but the released CVXPY path uses a continuous assignment relaxation followed by one-hot projection and is entirely classical.

QGreenCloud targets the missing intersection: **strictly binary, risk-aware heterogeneous cloud placement that is decomposed into quantum-manageable QUBOs and solved through a classical-feasible warm-start QAOA workflow.**

## Five primary contributions

### C1. Scenario-CVaR carbon-aware binary placement

For candidate placement \(k\), uncertainty in renewable share is first propagated into scenario grid energy,

\[
E^{grid}_{k,s}=E_k\max(0,1-R_{r,t,s}),
\]

then into scenario carbon and cost,

\[
C_{k,s}=E^{grid}_{k,s}CI_{r,t,s},\qquad
P_{k,s}=E^{grid}_{k,s}\pi_{r,t,s}.
\]

The robust coefficient blends expectation and tail risk,

\[
\tilde C_k=(1-\rho)\mathbb E[C_k]+\rho\operatorname{CVaR}_{\alpha}(C_k),
\]

with the analogous expression for cost. This risk-adjusted coefficient enters the binary placement objective before QUBO construction.

### C2. Qubit-Budgeted Conflict-Aware Decomposition (QBCD)

A direct geo-temporal cloud QUBO grows too quickly for present quantum devices. QBCD constructs a weighted job graph where edge weights quantify competition for the same node/time capacity. It then places strongly interacting jobs in the same quantum subproblem subject to a hard logical-qubit budget.

This differs from simple fixed batching: it deliberately preserves the interactions that matter most to global feasibility and objective quality.

### C3. Feasible-seed warm-start QAOA

Instead of seeding QAOA only from an unconstrained/continuous relaxation, QGreenCloud constructs an actually feasible one-hot schedule for the current residual-capacity state and sets the capacity slack bits consistently. The warm state is therefore already close to the feasible scheduling manifold.

The experiment explicitly compares:

- Standard QAOA;
- continuous-relaxation warm start;
- proposed feasible-seed warm start.

### C4. Residual-capacity-coupled hybrid scheduling

After each decomposed QUBO is solved, the remaining node/time capacity is updated before the next batch is built. This makes the quantum subproblems components of one global scheduler rather than unrelated toy optimization calls.

### C5. Exact + quantum + OOD evaluation under one model

The same candidate model is used for risk-aware MILP, GA, classical policies and DWS-QAOA. Small QUBOs are also solved exactly. Results therefore support objective-gap and tail-risk comparisons instead of claiming quantum superiority from unrelated baselines.

## Main research question

**To what extent can DWS-QAOA preserve the solution quality and out-of-distribution carbon robustness of exact risk-aware scheduling while reducing a realistic carbon-aware placement problem to quantum-manageable subproblems?**

## Secondary research questions

1. How much logical-variable growth can QBCD remove, and how much capacity-conflict information does it preserve compared with fixed batching?
2. Does a feasibility-preserving quantum warm start improve optimal-state probability and expected QUBO energy relative to standard and continuous-relaxation QAOA?
3. How close does DWS-QAOA remain to risk-aware MILP in objective value, expected carbon and CVaR carbon under matched OOD scenarios?
4. How sensitive are the Pareto set and tail-risk behavior to the CVaR blend \(\rho\), QAOA depth \(p\), candidate count \(K\), qubit budget and quantum noise?

## Claims that must NOT be made

- Do not claim universal quantum advantage.
- Do not call statevector validation real quantum hardware.
- Do not describe one validation workload seed as final statistical evidence.
- Do not claim carbon savings without stating the carbon accounting boundary.
- Do not compare QAOA and MILP runtime as if simulator runtime equalled QPU execution time.

## Strongest eventual contribution statement

> QGreenCloud introduces a risk-aware binary cloud scheduling formulation and a qubit-budgeted conflict-aware decomposition that converts geo-temporal heterogeneous workload placement into capacity-coupled QUBO subproblems. Its DWS-QAOA scheduler combines a feasibility-preserving classical seed with QAOA refinement and is evaluated against exact and classical schedulers under matched out-of-distribution carbon/price/renewable scenarios, thereby quantifying both sustainability performance and the practical quantum-resource boundary.
