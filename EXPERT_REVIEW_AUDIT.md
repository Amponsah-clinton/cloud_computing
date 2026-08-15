# QGreenCloud Final Expert/Reviewer Audit

## Verification status
- Regression tests: 15/15 passed.
- Artifact validator: PASS for 8 figures in PNG/PDF/SVG and 9 primary tables.
- Deterministic rerun: all numerical CSV outputs reproduced exactly, excluding wall-clock runtime.
- Feasibility stress check: 60 schedules across 10 workload seeds; 0 unscheduled jobs, 0 SLA violations, 0 capacity violations.
- DWS-QAOA repair audit: repair rate = 0.0 across all 10 workload seeds; decoded one-hot fraction = 1.0.
- Qubit-budget enforcement: DWS-QAOA maximum batch size remained within the configured 10-qubit budget for the 12-job benchmark.

## Multi-workload reviewer check
The 10-seed / 1,000-OOD-scenario protocol avoids relying on one favorable validation instance. DWS-QAOA does not equal the exact Risk-MILP on every seed. The paired objective gap averaged approximately 0.269%, with a maximum observed gap of approximately 1.526%. This is more credible than a universally perfect match and shows that the hybrid method remains near the exact reference without claiming quantum advantage.

## Statistical reporting
- Workload-level summaries report mean, standard deviation, and 95% confidence intervals.
- Because the workload replication count is 10, confidence intervals use Student's t critical values rather than the large-sample 1.96 normal approximation.
- OOD carbon and cost are evaluated on matched scenarios so algorithm comparisons are paired under identical perturbations.

## Figure review
Figures 3-6 were revised so their legends/color scales match the restrained code-generated style used elsewhere in the package. Large infographic-like legends were removed. All headline figures are generated directly by Matplotlib from CSV/model outputs and are exported as PNG, PDF, and SVG.

## Claims that are safe
- QBCD substantially reduces direct QUBO logical-variable growth under a fixed qubit budget.
- QBCD preserves more weighted resource-conflict interaction than naïve fixed batching in the tested scaling study.
- Feasible-seed warm starts improve small-statevector QAOA optimal-state sampling probability on the reported validation QUBO.
- DWS-QAOA remains close to the exact Risk-MILP reference over the 10-seed synthetic/calibrated workload protocol.

## Claims that should NOT yet be made
- No claim of quantum advantage.
- No claim that current IBM hardware outperforms classical optimization.
- No claim that the present calibrated/synthetic workload study alone proves production-cloud effectiveness.
- No claim that statevector results equal noisy-hardware performance.

## Remaining publication-stage validation
For the journal manuscript, repeat the protocol on a real production workload trace, retain >=10 independent workload slices/seeds, use >=1,000 matched OOD scenarios, and add ideal Aer, noisy Aer, and selected real-QPU runs for quantum-manageable subproblems.
