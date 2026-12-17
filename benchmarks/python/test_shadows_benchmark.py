"""End-to-end release benchmarks for native classical-shadow snapshots."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

import tencirpauli as tcp
from tencirpauli import advanced


@pytest.mark.parametrize("n, depth", [(16, 4), (64, 4), (129, 2)])
def test_clifford_tape_tableau(benchmark: BenchmarkFixture, n: int, depth: int) -> None:
    def build():
        tape = advanced.GateTape(n)
        gates = (tape.h, tape.s, tape.sdg)
        for layer in range(depth):
            for q in range(n):
                gates[(q + layer) % 3](q)
            for q in range(layer % 2, n - 1, 2):
                tape.cnot(q, q + 1)
        return tcp.StabilizerState.from_clifford_tape(tape).to_tableau()

    x, z, signs = benchmark(build)
    ref_x, ref_z, ref_signs = build()
    np.testing.assert_array_equal(x, ref_x)
    np.testing.assert_array_equal(z, ref_z)
    np.testing.assert_array_equal(signs, ref_signs)


def _state(nqubits: int) -> np.ndarray[object, object]:
    values = np.zeros(1 << nqubits, dtype=np.complex128)
    values[0] = 1.0
    return values


def _dense_target(nqubits: int) -> np.ndarray[object, object]:
    rng = np.random.default_rng(20260820 + nqubits)
    values = rng.normal(size=1 << nqubits) + 1j * rng.normal(size=1 << nqubits)
    values = values.astype(np.complex128, copy=False)
    values /= np.linalg.norm(values)
    return np.ascontiguousarray(values, dtype=np.complex128)


@pytest.mark.parametrize("protocol", ("pauli", "clifford"))
@pytest.mark.parametrize("nqubits", (4, 8, 10, 16))
def test_dense_sampling(
    benchmark: BenchmarkFixture, protocol: str, nqubits: int
) -> None:
    state = _state(nqubits)
    expected = tcp.Snapshots.sample(
        state, nsettings=16, repeats=1, protocol=protocol, seed=17
    )
    result = benchmark(
        tcp.Snapshots.sample,
        state,
        nsettings=16,
        repeats=1,
        protocol=protocol,
        seed=17,
    )
    assert result.to_arrays().outcomes.shape == expected.to_arrays().outcomes.shape
    benchmark.extra_info.update(
        {
            "protocol": protocol,
            "nqubits": nqubits,
            "nsettings": 16,
            "repeats": 1,
            "state_bytes": state.nbytes,
            "thread_count": int(os.environ.get("RAYON_NUM_THREADS", "1")),
        }
    )


@pytest.mark.parametrize("nqubits", (8, 32, 64))
def test_stabilizer_sampling_and_estimation(
    benchmark: BenchmarkFixture, nqubits: int
) -> None:
    state = tcp.StabilizerState.zero_state(nqubits)
    observable = tcp.PauliWord.from_codes([3] * nqubits)
    snapshots = tcp.Snapshots.sample(
        state, nsettings=128, repeats=1, protocol="clifford", seed=23
    )
    expected = snapshots.expectation(observable)
    result = benchmark(snapshots.expectation, observable)
    assert result == expected
    benchmark.extra_info.update(
        {
            "protocol": "clifford",
            "nqubits": nqubits,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
            "thread_count": int(os.environ.get("RAYON_NUM_THREADS", "1")),
        }
    )


@pytest.mark.parametrize(
    "nqubits, nsettings, repeats",
    ((16, 2048, 1), (64, 16, 1), (256, 8, 1), (64, 8, 8)),
)
def test_stabilizer_sampling(
    benchmark: BenchmarkFixture, nqubits: int, nsettings: int, repeats: int
) -> None:
    state = tcp.StabilizerState.zero_state(nqubits)
    expected = tcp.Snapshots.sample(
        state, nsettings=nsettings, repeats=repeats, protocol="clifford", seed=23
    )
    result = benchmark(
        tcp.Snapshots.sample,
        state,
        nsettings=nsettings,
        repeats=repeats,
        protocol="clifford",
        seed=23,
    )
    expected_arrays = expected.to_arrays()
    result_arrays = result.to_arrays()
    np.testing.assert_array_equal(result_arrays.outcomes, expected_arrays.outcomes)
    np.testing.assert_array_equal(
        result_arrays.frame_x_words, expected_arrays.frame_x_words
    )
    benchmark.extra_info.update(
        {
            "protocol": "clifford",
            "estimator": "sampling",
            "nqubits": nqubits,
            "nsettings": nsettings,
            "repeats": repeats,
            "thread_count": int(os.environ.get("RAYON_NUM_THREADS", "1")),
        }
    )


@pytest.mark.parametrize("nqubits", (64, 256))
def test_pauli_stabilizer_sampling(benchmark: BenchmarkFixture, nqubits: int) -> None:
    state = tcp.StabilizerState.zero_state(nqubits)
    expected = tcp.Snapshots.sample(
        state, nsettings=4, repeats=1, protocol="pauli", seed=29
    )
    result = benchmark(
        tcp.Snapshots.sample,
        state,
        nsettings=4,
        repeats=1,
        protocol="pauli",
        seed=29,
    )
    expected_arrays = expected.to_arrays()
    result_arrays = result.to_arrays()
    np.testing.assert_array_equal(result_arrays.bases, expected_arrays.bases)
    np.testing.assert_array_equal(result_arrays.outcomes, expected_arrays.outcomes)
    benchmark.extra_info.update(
        {
            "protocol": "pauli",
            "estimator": "sampling",
            "nqubits": nqubits,
            "nsettings": result.nsettings,
            "repeats": result.repeats,
            "thread_count": int(os.environ.get("RAYON_NUM_THREADS", "1")),
        }
    )


def _random_observables(nqubits: int, count: int) -> list[tcp.PauliWord]:
    rng = np.random.default_rng(20260820)
    return [
        tcp.PauliWord.from_codes(
            rng.integers(0, 4, size=nqubits, dtype=np.uint8).tolist()
        )
        for _ in range(count)
    ]


@pytest.mark.parametrize("term_count", (1, 16, 128, 512))
def test_clifford_estimate_many(benchmark: BenchmarkFixture, term_count: int) -> None:
    snapshots = tcp.Snapshots.sample(
        tcp.StabilizerState.zero_state(12),
        nsettings=64,
        repeats=1,
        protocol="clifford",
        seed=102,
    )
    observables = _random_observables(12, term_count)
    expected = snapshots.estimate_many(observables)
    result = benchmark(snapshots.estimate_many, observables)
    np.testing.assert_allclose(result, expected)
    benchmark.extra_info.update(
        {
            "protocol": "clifford",
            "estimator": "estimate_many",
            "nqubits": 12,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
            "term_count": term_count,
        }
    )


@pytest.mark.parametrize("subsystem_size", (4, 8, 10))
def test_clifford_rdm(benchmark: BenchmarkFixture, subsystem_size: int) -> None:
    snapshots = tcp.Snapshots.sample(
        tcp.StabilizerState.zero_state(12),
        nsettings=16,
        repeats=1,
        protocol="clifford",
        seed=113,
    )
    keep = list(range(subsystem_size))
    expected = snapshots.rdm(subsystem_to_keep=keep)
    result = benchmark(snapshots.rdm, subsystem_to_keep=keep)
    np.testing.assert_allclose(result, expected)
    benchmark.extra_info.update(
        {
            "protocol": "clifford",
            "estimator": "rdm",
            "nqubits": 12,
            "subsystem_size": subsystem_size,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
        }
    )


@pytest.mark.parametrize("method", ("shadow", "randomized_measurement"))
def test_renyi_entropy(benchmark: BenchmarkFixture, method: str) -> None:
    repeats = 2 if method == "randomized_measurement" else 1
    protocol = "pauli" if method == "randomized_measurement" else "clifford"
    snapshots = tcp.Snapshots.sample(
        _state(8),
        nsettings=16,
        repeats=repeats,
        protocol=protocol,
        seed=127,
    )
    expected = snapshots.renyi_entropy(subsystem_to_keep=list(range(4)), method=method)
    result = benchmark(
        snapshots.renyi_entropy,
        subsystem_to_keep=list(range(4)),
        method=method,
    )
    np.testing.assert_allclose(result, expected)
    benchmark.extra_info.update(
        {
            "estimator": "renyi_entropy",
            "method": method,
            "nqubits": 8,
            "subsystem_size": 4,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
        }
    )


def test_stabilizer_fidelity(benchmark: BenchmarkFixture) -> None:
    target = tcp.StabilizerState.zero_state(64)
    snapshots = tcp.Snapshots.sample(
        target, nsettings=16, repeats=1, protocol="clifford", seed=131
    )
    expected = snapshots.fidelity(target)
    result = benchmark(snapshots.fidelity, target)
    np.testing.assert_allclose(result, expected)
    benchmark.extra_info.update(
        {
            "estimator": "stabilizer_fidelity",
            "nqubits": 64,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
        }
    )


@pytest.mark.parametrize("nqubits", (8, 10, 12, 16))
def test_dense_target_fidelity(benchmark: BenchmarkFixture, nqubits: int) -> None:
    state = _state(nqubits)
    target = _dense_target(nqubits)
    snapshots = tcp.Snapshots.sample(
        state, nsettings=64, repeats=1, protocol="clifford", seed=29
    )
    expected = snapshots.fidelity_statevector(target)
    result = benchmark(snapshots.fidelity_statevector, target)
    np.testing.assert_allclose(result, expected)
    benchmark.extra_info.update(
        {
            "protocol": "clifford",
            "estimator": "dense_target_fidelity",
            "nqubits": nqubits,
            "nsettings": snapshots.nsettings,
            "repeats": snapshots.repeats,
            "target_bytes": target.nbytes,
            "thread_count": int(os.environ.get("RAYON_NUM_THREADS", "1")),
        }
    )


def test_shadow_bound_code_matrix(benchmark: BenchmarkFixture) -> None:
    rows = np.zeros((1024, 65), dtype=np.int64)
    rows[:, ::9] = 3
    expected_blocks = math.ceil(2 * math.log(2 * len(rows) / 0.01))
    assert benchmark(tcp.shadow_bound, rows, 0.5) == (
        expected_blocks * 136 * 3**8,
        expected_blocks,
    )


@pytest.mark.parametrize("repeats", [1, 32])
def test_clifford_expectation_repeated_outcomes(
    benchmark: BenchmarkFixture, repeats: int
) -> None:
    n, settings = 12, 32
    frames = np.tile(1 << np.arange(n, dtype=np.uint64), settings)[:, None]
    signs = np.ones((settings, n), dtype=np.int8)
    outcomes = np.zeros((settings, repeats, n), dtype=np.uint8)
    outcomes[:, 1::2, 0] = 1
    shots = tcp.Snapshots.from_clifford_measurements(
        np.zeros_like(frames), frames, signs, outcomes, nqubits=n
    )
    op = tcp.PauliOperator.from_terms(n, [("Z" + "I" * (n - 1), 1), ("I" * n, 0.25)])
    expected = (2**n + 1 if repeats == 1 else 0) + 0.25
    assert benchmark(shots.expectation, op) == pytest.approx(expected)


@pytest.mark.parametrize("n, terms, repeats", [(4, 1, 1), (32, 32, 1), (32, 32, 32)])
def test_local_pauli_repeated_observables(
    benchmark: BenchmarkFixture, n: int, terms: int, repeats: int
) -> None:
    rows = np.full((32, n), 3, dtype=np.uint8)
    outcomes = np.zeros((32, repeats, n), dtype=np.uint8)
    outcomes[:, 1::2, 0] = 1
    snapshots = tcp.Snapshots.from_pauli_measurements(rows, outcomes)
    operator = tcp.PauliOperator.from_terms(
        n, [("I" * q + "Z" + "I" * (n - q - 1), 1.0) for q in range(terms)]
    )
    expected = 3 * terms if repeats == 1 else 3 * (terms - 1)
    assert benchmark(snapshots.expectation, operator) == pytest.approx(expected)


def test_export_pauli_snapshot_arrays(benchmark: BenchmarkFixture) -> None:
    outcomes = np.zeros((64, 256, 64), dtype=np.uint8)
    shots = tcp.Snapshots.from_pauli_measurements(
        np.full((64, 64), 3, dtype=np.uint8), outcomes
    )
    arrays = benchmark(shots.to_arrays)
    np.testing.assert_array_equal(arrays.outcomes, outcomes)
