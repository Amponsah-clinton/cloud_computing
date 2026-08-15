from __future__ import annotations

"""Small exact-statevector QAOA simulator used for validation.

This module is deliberately limited to small QUBOs.  It gives the project a
fully testable quantum-circuit path even when Qiskit is not installed.  It is
not a replacement for Qiskit Aer or real hardware; it is a deterministic
reference simulator for algorithm development and unit/integration tests.
"""

import time
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .qubo import QuboModel


@dataclass
class NumpyQAOAResult:
    bits: dict[str, int]
    runtime_s: float
    metadata: dict


def qubo_energy_vector(model: QuboModel, max_qubits: int = 18) -> np.ndarray:
    """Return the exact diagonal cost-Hamiltonian energy for every basis state."""
    n = len(model.variables)
    if n > max_qubits:
        raise ValueError(
            f"NumPy statevector QAOA is intentionally limited to <= {max_qubits} qubits; got {n}."
        )
    states = np.arange(1 << n, dtype=np.uint64)
    energies = np.full(states.size, float(model.constant), dtype=np.float64)
    pos = {v: i for i, v in enumerate(model.variables)}
    for v, coeff in model.linear.items():
        i = pos[v]
        energies += float(coeff) * ((states >> np.uint64(i)) & np.uint64(1))
    for (a, b), coeff in model.quadratic.items():
        ia, ib = pos[a], pos[b]
        ba = (states >> np.uint64(ia)) & np.uint64(1)
        bb = (states >> np.uint64(ib)) & np.uint64(1)
        energies += float(coeff) * (ba * bb)
    return energies


def _apply_single_qubit(state: np.ndarray, unitary: np.ndarray, qubit: int) -> None:
    """In-place single-qubit unitary using little-endian state indexing."""
    half = 1 << qubit
    view = state.reshape(-1, 2, half)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    view[:, 0, :] = unitary[0, 0] * a + unitary[0, 1] * b
    view[:, 1, :] = unitary[1, 0] * a + unitary[1, 1] * b


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.asarray([[c, -s], [s, c]], dtype=np.complex128)


def _rz(theta: float) -> np.ndarray:
    return np.asarray(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]],
        dtype=np.complex128,
    )


def _standard_mixer(beta: float) -> np.ndarray:
    c, s = np.cos(beta), np.sin(beta)
    return np.asarray([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _continuous_qubo(model: QuboModel, x: np.ndarray) -> float:
    pos = {v: i for i, v in enumerate(model.variables)}
    value = float(model.constant)
    for v, coeff in model.linear.items():
        value += float(coeff) * float(x[pos[v]])
    for (a, b), coeff in model.quadratic.items():
        value += float(coeff) * float(x[pos[a]]) * float(x[pos[b]])
    return float(value)


def continuous_relaxation(model: QuboModel, epsilon: float = 0.25, maxiter: int = 150) -> tuple[np.ndarray, dict]:
    """SLSQP relaxation used to construct a warm-start initial product state."""
    n = len(model.variables)
    x0 = np.full(n, 0.5, dtype=float)
    res = minimize(
        lambda x: _continuous_qubo(model, x),
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        options={"maxiter": maxiter, "ftol": 1e-10, "disp": False},
    )
    x = np.clip(np.asarray(res.x, dtype=float), epsilon, 1.0 - epsilon)
    return x, {
        "relaxation_success": bool(res.success),
        "relaxation_fun": float(res.fun),
        "relaxation_nit": int(getattr(res, "nit", -1)),
    }


def _initial_state(n: int, warm_values: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    state = np.zeros(1 << n, dtype=np.complex128)
    state[0] = 1.0
    if warm_values is None:
        # H|0> on every qubit.
        h = np.asarray([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
        for q in range(n):
            _apply_single_qubit(state, h, q)
        return state, None

    thetas = 2.0 * np.arcsin(np.sqrt(warm_values))
    for q, theta in enumerate(thetas):
        _apply_single_qubit(state, _ry(float(theta)), q)
    return state, thetas


def qaoa_statevector(
    energies: np.ndarray,
    params: np.ndarray,
    n_qubits: int,
    reps: int,
    warm_values: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a standard or warm-start QAOA statevector."""
    params = np.asarray(params, dtype=float)
    if params.size != 2 * reps:
        raise ValueError(f"Expected {2 * reps} QAOA parameters, got {params.size}.")
    gammas = params[:reps]
    betas = params[reps:]
    state, thetas = _initial_state(n_qubits, warm_values)

    for layer in range(reps):
        state *= np.exp(-1j * float(gammas[layer]) * energies)
        beta = float(betas[layer])
        if thetas is None:
            u = _standard_mixer(beta)
            for q in range(n_qubits):
                _apply_single_qubit(state, u, q)
        else:
            # Qiskit's warm-start mixer: Ry(-theta) -> Rz(-2 beta) -> Ry(theta).
            for q, theta in enumerate(thetas):
                u = _ry(float(theta)) @ _rz(-2.0 * beta) @ _ry(-float(theta))
                _apply_single_qubit(state, u, q)
    return state


def solve_numpy_qaoa(
    model: QuboModel,
    reps: int = 1,
    maxiter: int = 100,
    seed: int = 123,
    warm_start: bool = False,
    shots: int = 1024,
    restarts: int = 3,
    max_qubits: int = 18,
    warm_values_override: np.ndarray | None = None,
) -> tuple[dict[str, int], float, dict]:
    """Optimize and sample a small QUBO using an exact NumPy statevector QAOA.

    The returned bitstring is the lowest-QUBO-energy state observed in ``shots``
    samples from the optimized statevector.  Metadata includes the exact
    optimum probability, which is useful for reproducing the style of quantum
    success-probability experiments in the Mastroianni base paper.
    """
    start = time.perf_counter()
    n = len(model.variables)
    energies = qubo_energy_vector(model, max_qubits=max_qubits)
    warm_values = None
    relax_meta: dict = {}
    if warm_start:
        if warm_values_override is not None:
            warm_values = np.clip(np.asarray(warm_values_override, dtype=float), 0.02, 0.98)
            if warm_values.size != n:
                raise ValueError(f"warm_values_override has {warm_values.size} values for {n} qubits")
            relax_meta = {"warm_start_source": "feasible_seed"}
        else:
            warm_values, relax_meta = continuous_relaxation(model, maxiter=maxiter)
            relax_meta["warm_start_source"] = "continuous_relaxation"

    rng = np.random.default_rng(seed)
    best_opt = None
    best_state = None
    total_evals = 0

    def objective(params: np.ndarray) -> float:
        sv = qaoa_statevector(energies, params, n, reps, warm_values)
        probs = np.abs(sv) ** 2
        return float(np.dot(probs, energies))

    for restart in range(max(1, restarts)):
        if restart == 0:
            x0 = np.concatenate([
                np.full(reps, 0.35, dtype=float),
                np.full(reps, 0.70, dtype=float),
            ])
        else:
            x0 = np.concatenate([
                rng.uniform(0.0, 2.0 * np.pi, reps),
                rng.uniform(0.0, np.pi, reps),
            ])
        opt = minimize(
            objective,
            x0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.6, "tol": 1e-7, "catol": 1e-7},
        )
        total_evals += int(getattr(opt, "nfev", 0))
        if best_opt is None or float(opt.fun) < float(best_opt.fun):
            best_opt = opt
            best_state = qaoa_statevector(energies, opt.x, n, reps, warm_values)

    assert best_opt is not None and best_state is not None
    probs = np.abs(best_state) ** 2
    probs = probs / probs.sum()
    exact_best = float(energies.min())
    optimal_mask = np.isclose(energies, exact_best, atol=1e-9, rtol=1e-9)
    p_opt = float(probs[optimal_mask].sum())
    most_likely_state = int(np.argmax(probs))

    if shots > 0:
        sampled = rng.choice(len(probs), size=int(shots), p=probs)
        sampled_energies = energies[sampled]
        selected_state = int(sampled[int(np.argmin(sampled_energies))])
        sampled_optimum_seen = bool(np.any(np.isclose(sampled_energies, exact_best, atol=1e-9, rtol=1e-9)))
    else:
        selected_state = most_likely_state
        sampled_optimum_seen = bool(optimal_mask[selected_state])

    bits = {model.variables[i]: (selected_state >> i) & 1 for i in range(n)}
    runtime = time.perf_counter() - start
    meta = {
        "backend": "numpy_statevector",
        "warm_start": warm_start,
        "reps": reps,
        "maxiter": maxiter,
        "shots": shots,
        "restarts": restarts,
        "n_qubits": n,
        "expected_qubo_energy": float(best_opt.fun),
        "exact_qubo_energy": exact_best,
        "approximation_gap": float(best_opt.fun - exact_best),
        "best_solution_probability": p_opt,
        "most_likely_probability": float(probs[most_likely_state]),
        "sampled_optimum_seen": sampled_optimum_seen,
        "optimizer_success": bool(best_opt.success),
        "optimizer_message": str(best_opt.message),
        "optimizer_nfev": total_evals,
        "optimized_parameters": [float(x) for x in best_opt.x],
        **relax_meta,
    }
    return bits, runtime, meta
