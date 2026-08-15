# QGreenCloud v2

**Research title:** **QGreenCloud: A Risk-Aware Decomposed Hybrid Quantum-Classical Framework for Carbon-Aware Workload Placement in Heterogeneous Cloud Data Centers**

**Proposed scheduler:** **DWS-QAOA — Decomposed Warm-Start QAOA**

**New decomposition:** **QBCD — Qubit-Budgeted Conflict-Aware Decomposition**

QGreenCloud v2 was rebuilt after auditing the public author code for the two base papers rather than reconstructing the papers from prose alone.

## Base-code foundations

### Mastroianni et al. (2024)

Author repository: `https://gitlab.com/eig-icar-cnr/quantum-edge`

Used as the quantum-resource-allocation foundation: binary process/node assignment, exactly-one constraints, capacity slack bits, penalty QUBO/Ising conversion, QAOA/VQE, and optimum/feasible probability metrics.

### Ruparel (2026)

Author repository: `https://github.com/Hardik27/Carbon-Aware-Scheduler`

Used as the carbon/cloud-risk foundation: geo-temporal scheduling, price/carbon/renewable signals, adaptive ambiguity refinement, CVaR tail risk, Pareto sweeps and OOD stress experiments. The published paper explicitly identifies this repository as the code used to generate its results.

See `BASE_CODE_LINEAGE.md` for the exact inheritance boundary and `NOVELTY_V2.md` for the contribution logic.

## What is new in QGreenCloud

QGreenCloud does not merely add carbon to QAOA. It introduces:

- **intrinsically binary heterogeneous placement** across CPU/GPU nodes and VM/container modes;
- **scenario-CVaR carbon and price coefficients** that propagate renewable uncertainty into grid-energy emissions/cost;
- **QBCD**, which groups the strongest capacity-conflicting jobs while enforcing a hard logical-qubit budget;
- **feasible-seed warm-start QAOA**, which initializes job assignment and capacity slack bits from a capacity-feasible classical seed;
- **DWS-QAOA**, which solves QBCD batches sequentially with residual-capacity propagation and feasibility repair;
- **exact risk-aware MILP** under the same candidate objective for meaningful gap measurement;
- **matched OOD evaluation** of expected and CVaR carbon/cost;
- **cloud + quantum metric families** in one reproducible experiment pipeline.

## Model boundary

The project optimizes robust carbon, robust electricity cost, energy and response time. SLA release/deadline constraints and resource capacity are hard feasibility conditions. Utilization is evaluated as an outcome rather than added as another raw objective, avoiding unnecessary double-counting.

## Install

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements-core.txt
```

## Validate

```bash
pytest -q
```

Current validated status:

```text
15 passed
```

Post-run result/figure integrity can also be checked with:

```bash
python validate_artifacts.py results_v2
```

This validates the nine core result tables and all eight figure bundles (PNG/PDF/SVG), including probability ranges, matched OOD scenario counts and the QBCD qubit-budget condition.

## Run the full v2 research-validation pipeline

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python run_research_v2.py --outdir results_v2 --jobs 12 --ood 200
```

This produces the Mastroianni structural QAOA reproduction, adaptive uncertainty trace, risk-aware Pareto sweep, matched OOD benchmark, QBCD scaling study, warm-start ablation, and all publication figures.

The integrated pipeline can be computationally heavy because it runs many optimization/statevector solves and writes 300-dpi PNG plus vector PDF/SVG. If a constrained environment imposes a short command timeout, run the study stages separately or reduce `--ood` only for debugging. Do not reduce the final publication protocol simply to make a plot finish faster.


## Multi-workload publication protocol

A separate heavier driver is included for final repeated-workload statistics:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python run_publication_protocol.py --outdir publication_results --jobs 12 --seeds 10 --ood 1000
```

It writes per-workload results, aggregate mean/SD/95% CI, and paired DWS-QAOA versus Risk-MILP gaps. The script has been smoke-tested; its default calibrated workload generator should be replaced by the selected production cloud-trace adapter for the final paper.

## Quantum execution status

The repository contains an exact NumPy statevector QAOA implementation for small decomposed QUBOs. This path has been executed and tested.

Optional Qiskit/Aer dependencies are listed in:

```bash
pip install -r requirements-quantum.txt
```

Do not claim noisy-hardware or QPU findings until those experiments have actually been executed in an environment with the required Qiskit/Aer/IBM Runtime stack.

## Main modules

```text
qgreencarbon/
  ruparel_port.py          # audited signal/uncertainty/CVaR/OOD port
  mastroianni_port.py      # constrained assignment/QUBO/QAOA reproduction
  risk_scoring.py          # scenario expectation + CVaR robust coefficients
  decomposition.py         # proposed QBCD
  hybrid_v2.py             # proposed DWS-QAOA
  quantum_numpy.py         # executable statevector QAOA
  classical.py             # greedy / GA / exact MILP baselines
  advanced_studies.py      # Pareto, OOD, scaling, warm-start studies
  advanced_plots.py        # publication plotting only from numeric results
```

## Headline figures

All headline figures are generated from CSV outputs; no generative image system is used. Each is saved as **300-dpi PNG plus vector PDF and SVG**. The plotting module intentionally uses ordinary scientific Matplotlib conventions (visible axes, simple lines/markers, light grids and standard heatmaps) rather than infographic styling.

1. **Mastroianni-style QAOA reproduction** — optimal and feasible probability versus QAOA depth.
2. **Risk-aware cost–carbon Pareto frontiers** — non-dominated operating points over objective/risk sweeps.
3. **OOD carbon distributions** — matched-scenario violin distributions plus CVaR90.
4. **QBCD scalability and decomposition quality** — direct/Top-K/fixed/QBCD qubit growth plus capacity-conflict capture.
5. **Warm-start ablation** — standard, continuous-relaxation and proposed feasible-seed QAOA.
6. **Spatiotemporal DWS-QAOA placements** — actual scheduled jobs over region/hour carbon signals.
7. **OOD carbon ECDF** — full distribution/tail separation rather than only means.
8. **Adaptive ambiguity refinement** — carbon/price/renewable uncertainty-radius evolution.

The current validated outputs are under `results_v2/`. `results_v2/tables/figure_provenance.csv` maps every headline figure to the numerical table(s) and plotting function that generated it; see also `FIGURE_PROVENANCE.md`.

## Current validation result — not a paper claim

On the deterministic 12-job validation instance with 200 matched OOD scenarios, DWS-QAOA reached the same objective and matched-OOD carbon/cost values as the exact Risk-MILP schedule to numerical precision. This is a **single validation instance**, so it must not be reported as quantum advantage or general superiority. At 40 jobs, QBCD reduced the maximum quantum subproblem from a 2,207-variable direct penalty QUBO to 12 variables while retaining substantially more weighted capacity-conflict structure than fixed 3-job batching.

Two independent executions of the full validation pipeline produced identical numerical CSV outputs (excluding wall-clock runtime), after deterministic tie-breaking was added to QBCD. These are engineering/reproducibility checks, not final paper findings. The final paper requires a prespecified multi-seed experiment over real cloud workload traces before statistical claims are made.

## Publication protocol still required

Before submission, run:

- real Google/Alibaba/Azure workload traces or another justified production trace;
- multiple independent workload seeds/slices;
- at least 1,000 matched OOD scenarios for the main robustness table;
- QAOA depth and qubit-budget ablations;
- Top-K and risk-blend sensitivity;
- ideal versus noisy Aer experiments;
- selected real-QPU validation on small QBCD subproblems;
- statistical confidence intervals/tests across repeated workload instances.

## References

C. Mastroianni, F. Plastina, J. Settino, and A. Vinci, “Variational Quantum Algorithms for the Allocation of Resources in a Cloud/Edge Architecture,” *IEEE Transactions on Quantum Engineering*, 5, 1–18, 2024. DOI: 10.1109/TQE.2024.3398410.

H. Ruparel, “Carbon-aware scheduling and distributionally robust optimization for cloud systems: forecasting, battery storage, and adaptive ambiguity refinement,” *Journal of Cloud Computing*, 15, 84, 2026. DOI: 10.1186/s13677-026-00904-7.
