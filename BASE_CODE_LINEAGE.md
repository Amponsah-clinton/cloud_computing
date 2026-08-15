# Base-Code Lineage and Reproduction Boundary

## Purpose

QGreenCloud v2 is an attributed research extension of two public author implementations. The repository does not silently copy either project. It ports the specific mathematical/experimental mechanisms needed for one unified cloud model and records where each mechanism came from.

## Base A — Mastroianni et al. (2024)

**Paper:** C. Mastroianni, F. Plastina, J. Settino, and A. Vinci, “Variational Quantum Algorithms for the Allocation of Resources in a Cloud/Edge Architecture,” *IEEE Transactions on Quantum Engineering*, vol. 5, pp. 1–18, 2024. DOI: 10.1109/TQE.2024.3398410.

**Author code:** `https://gitlab.com/eig-icar-cnr/quantum-edge`

The paper itself points to this repository in its Results section. The author implementation establishes the following baseline ideas used here:

- process-to-node binary assignment variables;
- exactly-one assignment constraints;
- Edge-node capacity inequalities represented with slack bits;
- penalty conversion to QUBO/Ising form;
- QAOA/VQE experimental solvers;
- success probability and feasible-solution probability as quantum metrics;
- ideal/noisy simulator and real-hardware experimental structure.

### QGreenCloud port

`qgreencarbon/mastroianni_port.py` reproduces the constrained assignment/QUBO/QAOA structure using the repository's exact NumPy statevector engine. This allows deterministic validation without requiring the legacy Qiskit 0.45 environment used by the upstream code.

The port is structural rather than a claim of bit-for-bit reproduction. It is used as a reference experiment and a foundation for the new carbon-aware formulation.

## Base B — Ruparel (2026)

**Paper:** H. Ruparel, “Carbon-aware scheduling and distributionally robust optimization for cloud systems: forecasting, battery storage, and adaptive ambiguity refinement,” *Journal of Cloud Computing*, vol. 15, article 84, 2026. DOI: 10.1186/s13677-026-00904-7.

**Author code:** `https://github.com/Hardik27/Carbon-Aware-Scheduler`

**Primary audited script:** `scheduler_v4_2.py`

The published article explicitly states that the code used to generate its results is available in this repository. The v4.2 implementation provides the following baseline ideas used here:

- geo-distributed and time-indexed job placement;
- region/time electricity price, grid carbon intensity, and renewable availability;
- adaptive ambiguity-set refinement;
- CVaR-based tail-risk evaluation;
- cost/carbon multi-objective sweeps and Pareto analysis;
- matched out-of-distribution stress scenarios;
- embedded CAISO/WattTime-calibrated 24-hour signal profiles.

The upstream CVXPY scheduler uses a continuous assignment relaxation followed by one-hot projection. QGreenCloud retains its uncertainty/risk logic but replaces that placement layer with intrinsically binary MILP/QUBO scheduling.

### QGreenCloud port

`qgreencarbon/ruparel_port.py` contains the unified signal/scenario/ambiguity model. The 24-hour regional profiles embedded in the upstream v4.2 script are preserved with explicit attribution so that the validation experiments can be compared under the same signal structure.

`qgreencarbon/risk_scoring.py` propagates price/carbon/renewable uncertainty through each candidate's grid-energy use and forms scenario mean/CVaR robust coefficients before optimization.

## New QGreenCloud layer

The following mechanisms are not taken directly from either base implementation:

1. **Intrinsically binary heterogeneous placement:** CPU/GPU nodes and VM/container execution modes are represented in one job-resource-time candidate model.
2. **Scenario-CVaR candidate coefficients:** renewable uncertainty is propagated into grid energy before carbon and price risk are computed.
3. **Qubit-Budgeted Conflict-Aware Decomposition (QBCD):** a weighted job-conflict graph groups the most capacity-coupled jobs while respecting a prescribed logical-qubit budget.
4. **Feasible-seed warm start:** a one-hot, residual-capacity-feasible schedule plus exact slack-bit seed initializes QAOA instead of relying only on a continuous relaxation.
5. **DWS-QAOA:** decomposed warm-start QAOA with residual-capacity propagation and post-measurement feasibility repair.
6. **Exact binary reference:** HiGHS MILP is run under the same risk-aware candidate objective, making optimality gaps meaningful.
7. **Joint cloud + quantum evaluation:** sustainability, SLA, objective quality, logical-qubit growth, probability of optimum, feasible probability and tail risk are evaluated in the same experiment stack.

## Reproducibility rule

Do not describe the Mastroianni reproduction as the authors' original runtime result, because this repository uses a clean NumPy statevector reimplementation rather than their exact legacy software stack. Likewise, do not describe QGreenCloud's validation outputs as Ruparel's results; the common signal/risk structure is inherited, but the job model and optimizer are different.
