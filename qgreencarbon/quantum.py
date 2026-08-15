from __future__ import annotations
import time
import numpy as np

from .qubo import QuboModel


class QuantumDependencyError(RuntimeError):
    pass


def qiskit_available() -> bool:
    try:
        import qiskit  # noqa: F401
        import qiskit_optimization  # noqa: F401
        return True
    except Exception:
        return False


def to_quadratic_program(model: QuboModel):
    if not qiskit_available():
        raise QuantumDependencyError(
            "Qiskit is not installed. Install requirements-quantum.txt to run QAOA."
        )
    from qiskit_optimization import QuadraticProgram

    qp = QuadraticProgram(name="QGreenCarbon_batch")
    for v in model.variables:
        qp.binary_var(v)
    linear = {v: float(c) for v, c in model.linear.items() if abs(c) > 1e-15}
    quadratic = {(a, b): float(c) for (a, b), c in model.quadratic.items() if abs(c) > 1e-15}
    qp.minimize(constant=float(model.constant), linear=linear, quadratic=quadratic)
    return qp


def _extract_result(result, model: QuboModel, qaoa_obj=None) -> tuple[dict[str, int], dict]:
    var_names = [v.name for v in result.variables]
    bits = {name: int(round(float(result.x[i]))) for i, name in enumerate(var_names)}
    samples = []
    best_probability = None
    if getattr(result, "samples", None):
        for s in result.samples:
            row = {
                "bitstring": "".join(str(int(round(v))) for v in s.x),
                "fval": float(s.fval),
                "probability": float(s.probability),
                "status": str(s.status),
            }
            samples.append(row)
        if samples:
            target = min(samples, key=lambda d: d["fval"])
            best_probability = target["probability"]
    metadata = {
        "qiskit_fval": float(result.fval),
        "best_sample_probability": best_probability,
        "samples": samples,
        "n_qubits": len(model.variables),
    }
    if qaoa_obj is not None:
        ansatz = getattr(qaoa_obj, "ansatz", None)
        if ansatz is not None:
            try:
                metadata["circuit_depth"] = int(ansatz.decompose().depth())
                metadata["circuit_size"] = int(ansatz.decompose().size())
            except Exception:
                pass
    mer = getattr(result, "min_eigen_solver_result", None)
    if mer is not None and hasattr(mer, "optimizer_time"):
        metadata["optimizer_time_s"] = float(mer.optimizer_time)
    return bits, metadata


def solve_qaoa(
    model: QuboModel,
    reps: int = 1,
    maxiter: int = 80,
    seed: int = 123,
    warm_start: bool = False,
    noisy: bool = False,
    shots: int = 1024,
) -> tuple[dict[str, int], float, dict]:
    """Solve QUBO with current Qiskit Optimization primitives.

    Modes:
      - statevector QAOA
      - warm-start QAOA using continuous SLSQP relaxation
      - Aer shot-based QAOA (when noisy=True; noise model configured separately below)
    """
    if not qiskit_available():
        raise QuantumDependencyError(
            "Install qiskit, qiskit-optimization and qiskit-aer using requirements-quantum.txt."
        )
    from qiskit.primitives import StatevectorSampler
    from qiskit_optimization.minimum_eigensolvers import QAOA
    from qiskit_optimization.optimizers import COBYLA
    from qiskit_optimization.algorithms import MinimumEigenOptimizer, WarmStartQAOAOptimizer, SlsqpOptimizer
    from qiskit_optimization.utils import algorithm_globals

    algorithm_globals.random_seed = seed
    qp = to_quadratic_program(model)
    pass_manager = None

    if noisy:
        try:
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import SamplerV2
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        except Exception as exc:
            raise QuantumDependencyError("Noisy QAOA requires qiskit-aer.") from exc
        backend = AerSimulator()
        sampler = SamplerV2(seed=seed, default_shots=shots)
        pass_manager = generate_preset_pass_manager(optimization_level=2, backend=backend)
    else:
        sampler = StatevectorSampler(seed=seed)

    qaoa = QAOA(
        sampler=sampler,
        optimizer=COBYLA(maxiter=maxiter),
        reps=reps,
        pass_manager=pass_manager,
    )
    start = time.perf_counter()
    if warm_start:
        optimizer = WarmStartQAOAOptimizer(
            pre_solver=SlsqpOptimizer(iter=maxiter, iprint=-1),
            relax_for_pre_solver=True,
            qaoa=qaoa,
            epsilon=0.25,
        )
    else:
        optimizer = MinimumEigenOptimizer(qaoa)
    result = optimizer.solve(qp)
    runtime = time.perf_counter() - start
    bits, metadata = _extract_result(result, model, qaoa)
    metadata.update({"warm_start": warm_start, "noisy": noisy, "reps": reps, "maxiter": maxiter, "shots": shots})
    return bits, runtime, metadata


def solve_qaoa_with_depolarizing_noise(
    model: QuboModel,
    reps: int = 1,
    maxiter: int = 80,
    seed: int = 123,
    shots: int = 1024,
    two_qubit_error: float = 0.02,
) -> tuple[dict[str, int], float, dict]:
    """Aer QAOA with an explicit two-qubit depolarizing noise model.

    This follows IBM's documented Aer noise-model pattern. Warm-start is omitted
    here to isolate the effect of noise from the initialization change.
    """
    if not qiskit_available():
        raise QuantumDependencyError("Install requirements-quantum.txt first.")
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_optimization.minimum_eigensolvers import QAOA
    from qiskit_optimization.optimizers import COBYLA
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    from qiskit_optimization.utils import algorithm_globals

    algorithm_globals.random_seed = seed
    noise_model = NoiseModel()
    error = depolarizing_error(two_qubit_error, 2)
    # QAOA transpilation may express entanglers using cx or ecr; attach to both when supported.
    for gate in ("cx", "ecr"):
        try:
            noise_model.add_all_qubit_quantum_error(error, [gate])
        except Exception:
            pass
    backend = AerSimulator(noise_model=noise_model)
    sampler = SamplerV2(seed=seed, default_shots=shots, options={"backend_options": {"noise_model": noise_model}})
    pm = generate_preset_pass_manager(optimization_level=2, backend=backend)
    qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps, pass_manager=pm)
    qp = to_quadratic_program(model)
    start = time.perf_counter()
    result = MinimumEigenOptimizer(qaoa).solve(qp)
    runtime = time.perf_counter() - start
    bits, metadata = _extract_result(result, model, qaoa)
    metadata.update({"noisy": True, "two_qubit_error": two_qubit_error, "shots": shots, "reps": reps})
    return bits, runtime, metadata
