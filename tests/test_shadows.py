"""Numerical and interchange contracts for classical-shadow snapshots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import tencirpauli as tcp
from tencirpauli import advanced


def test_pauli_import_and_readback_are_numeric_and_immutable() -> None:
    bases = np.array([[3], [3]], dtype=np.uint8)
    outcomes = np.zeros((2, 2, 1), dtype=np.uint8)
    snapshots = tcp.Snapshots.from_pauli_measurements(bases, outcomes)
    arrays = snapshots.to_arrays()
    assert isinstance(arrays, tcp.PauliSnapshotArrays)
    assert arrays.bases.dtype == np.uint8
    assert arrays.outcomes.shape == (2, 2, 1)
    assert not arrays.outcomes.flags.writeable
    np.testing.assert_allclose(
        snapshots.expectation(tcp.PauliWord.from_string("Z")), 3.0
    )
    np.testing.assert_allclose(
        snapshots.rdm(), np.diag([2.0, -1.0]).astype(np.complex128)
    )


def test_clifford_frame_import_and_numeric_estimators() -> None:
    snapshots = tcp.Snapshots.from_clifford_measurements(
        np.array([[1]], dtype=np.uint64),
        np.array([[0]], dtype=np.uint64),
        np.array([[1]], dtype=np.int8),
        np.array([[[0]]], dtype=np.uint8),
        nqubits=1,
    )
    arrays = snapshots.to_arrays()
    assert isinstance(arrays, tcp.CliffordSnapshotArrays)
    assert arrays.frame_signs.shape == (1, 1)
    np.testing.assert_allclose(
        snapshots.expectation(tcp.PauliWord.from_string("X")), 3.0
    )
    np.testing.assert_allclose(
        snapshots.rdm(),
        np.array([[0.5, 1.5], [1.5, 0.5]], dtype=np.complex128),
    )
    np.testing.assert_allclose(
        snapshots.estimate_many(
            [tcp.PauliWord.from_string("X"), tcp.PauliWord.from_string("Z")]
        ),
        [3.0, 0.0],
    )


@pytest.mark.parametrize(("dagger", "sign"), [(False, 1), (True, -1)])
def test_stabilizer_forward_phase_gates(dagger: bool, sign: int) -> None:
    tape = advanced.GateTape(1)
    tape.h(0)
    (tape.sdg if dagger else tape.s)(0)
    x, z, signs = tcp.StabilizerState.from_clifford_tape(tape).to_tableau()
    # H followed by S (Sdg) prepares the +1 (-1) eigenstate of Y.
    np.testing.assert_array_equal(x, [[1]])
    np.testing.assert_array_equal(z, [[1]])
    np.testing.assert_array_equal(signs, [sign])


def test_stabilizer_forward_phase_through_cnot() -> None:
    tape = advanced.GateTape(2)
    tape.h(0)
    tape.s(0)
    tape.cnot(0, 1)
    x, z, signs = tcp.StabilizerState.from_clifford_tape(tape).to_tableau()
    # (|00> + i|11>) / sqrt(2) is stabilized by +Y0 X1 and +Z0 Z1.
    np.testing.assert_array_equal(x, [[3], [0]])
    np.testing.assert_array_equal(z, [[1], [3]])
    np.testing.assert_array_equal(signs, [1, 1])


@pytest.mark.parametrize("n", [2, 64, 65, 129])
def test_clifford_tape_keeps_packed_signs_across_limbs(n: int) -> None:
    tape = advanced.GateTape(n)
    tape.h(0)
    tape.sdg(0)
    tape.cnot(0, n - 1)
    x, z, signs = tcp.StabilizerState.from_clifford_tape(tape).to_tableau()
    # The endpoint generators are -Y_0 X_last and +Z_0 Z_last.
    expected_z = np.zeros_like(z)
    for q in range(n):
        expected_z[q, q // 64] = 1 << (q % 64)
    expected_z[-1, 0] |= np.uint64(1)
    expected_x = np.zeros_like(x)
    expected_x[0] = expected_z[-1]
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(z, expected_z)
    np.testing.assert_array_equal(signs, [-1] + [1] * (n - 1))


def test_seeded_sampling_roundtrips_and_stabilizer_fidelity() -> None:
    state = tcp.StabilizerState.zero_state(1)
    snapshots = tcp.Snapshots.sample(
        state, nsettings=32, repeats=1, protocol="clifford", seed=11
    )
    arrays = snapshots.to_arrays()
    replay = tcp.Snapshots.from_clifford_measurements(
        arrays.frame_x_words,
        arrays.frame_z_words,
        arrays.frame_signs,
        arrays.outcomes,
        nqubits=1,
    )
    assert replay.nsettings == snapshots.nsettings
    np.testing.assert_array_equal(replay.to_arrays().outcomes, arrays.outcomes)
    assert replay.fidelity(state) == snapshots.fidelity(state)


def test_dense_target_fidelity_handles_arbitrary_target_states() -> None:
    plus_snapshot = tcp.Snapshots.from_clifford_measurements(
        np.array([[1]], dtype=np.uint64),
        np.array([[0]], dtype=np.uint64),
        np.array([[1]], dtype=np.int8),
        np.array([[[0]]], dtype=np.uint8),
        nqubits=1,
    )
    plus_i = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
    np.testing.assert_allclose(plus_snapshot.fidelity_statevector(plus_i), 0.5)

    one_snapshot = tcp.Snapshots.from_clifford_measurements(
        np.array([[0]], dtype=np.uint64),
        np.array([[1]], dtype=np.uint64),
        np.array([[-1]], dtype=np.int8),
        np.array([[[0]]], dtype=np.uint8),
        nqubits=1,
    )
    np.testing.assert_allclose(
        one_snapshot.fidelity_statevector(np.array([0.0, 1.0], dtype=np.complex128)),
        2.0,
    )
    np.testing.assert_allclose(
        one_snapshot.fidelity_statevector(np.array([1.0, 0.0], dtype=np.complex128)),
        -1.0,
    )

    graph_snapshot = tcp.Snapshots.from_clifford_measurements(
        np.array([[1], [2]], dtype=np.uint64),
        np.array([[2], [1]], dtype=np.uint64),
        np.ones((1, 2), dtype=np.int8),
        np.zeros((1, 1, 2), dtype=np.uint8),
        nqubits=2,
    )
    graph_state = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.complex128) / 2.0
    np.testing.assert_allclose(graph_snapshot.fidelity_statevector(graph_state), 4.0)

    with pytest.raises(ValueError, match="norm"):
        plus_snapshot.fidelity_statevector(np.array([1.0, 1.0], dtype=np.complex128))
    with pytest.raises(ValueError, match="width"):
        plus_snapshot.fidelity_statevector(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        )


@pytest.mark.parametrize("n", [50, 51, 65])
@pytest.mark.parametrize("repeats", [1, 2])
def test_clifford_constants_survive_balanced_signs(n: int, repeats: int) -> None:
    x, z, signs = tcp.StabilizerState.zero_state(n).to_tableau()
    outcomes = np.zeros((4, repeats, n), dtype=np.uint8)
    if repeats == 1:
        outcomes[1::2, :, 0] = 1
    else:
        outcomes[:, 1, 0] = 1
    shots = tcp.Snapshots.from_clifford_measurements(
        np.tile(x, (4, 1)),
        np.tile(z, (4, 1)),
        np.tile(signs, (4, 1)),
        outcomes,
        nqubits=n,
    )
    ident = tcp.PauliOperator.from_terms(n, [("I" * n, 0.25)])
    spin = tcp.PauliOperator.from_terms(n, [("Z" + "I" * (n - 1), 1)])
    shifted = spin + ident
    assert shots.expectation(shifted) == 0.25
    assert shots.expectation(shifted, blocks=4) == 0.25
    np.testing.assert_array_equal(
        shots.estimate_many([shifted, spin, ident], blocks=2, return_blocks=True),
        [[0.25, 0.0, 0.25], [0.25, 0.0, 0.25]],
    )
    if repeats == 2:
        # The per-setting mean spin vanishes and Z squared is the identity.
        assert shots.energy_variance(shifted) == 1.0
    assert shots.energy_variance(ident) == 0.0


@pytest.mark.parametrize("n", [33, 34, 65])
@pytest.mark.parametrize("repeats", [1, 2])
def test_pauli_constants_survive_balanced_signs(n: int, repeats: int) -> None:
    bases = np.full((4, n), 3, dtype=np.uint8)
    outcomes = np.zeros((4, repeats, n), dtype=np.uint8)
    if repeats == 1:
        outcomes[1::2, :, 0] = 1
    else:
        outcomes[:, 1, 0] = 1
    shots = tcp.Snapshots.from_pauli_measurements(bases, outcomes)
    spin = tcp.PauliOperator.from_terms(n, [("Z" * n, 1)])
    shifted = tcp.PauliOperator.from_terms(n, [("I" * n, 1)]) + spin
    assert shots.expectation(shifted) == 1.0
    assert shots.expectation(shifted, blocks=4) == 1.0
    np.testing.assert_array_equal(
        shots.estimate_many([spin, shifted], blocks=2, return_blocks=True),
        [[0.0, 1.0], [0.0, 1.0]],
    )


def test_pauli_variance_ignores_constant_before_squaring() -> None:
    shots = tcp.Snapshots.from_pauli_measurements([[3], [3]], [[[0]], [[1]]])
    for scale, offset in [(1.0, 1e8), (1e-6, 1000.0)]:
        spin = tcp.PauliOperator.from_terms(1, [("Z", scale)])
        shifted = tcp.PauliOperator.from_terms(1, [("I", offset), ("Z", scale)])
        # The two first moments are ±3s, and the second moment is s².
        variance = shots.energy_variance(spin)
        assert variance == pytest.approx(10 * scale**2, rel=1e-14, abs=0)
        assert shots.energy_variance(shifted) == variance


def test_energy_variance_preserves_cross_setting_product_across_scales() -> None:
    n = 36
    bases = np.array([[3] * n, [1] * n], dtype=np.uint8)
    outcomes = np.zeros((2, 1, n), dtype=np.uint8)
    hamiltonian = tcp.PauliOperator.from_terms(
        n, [("Z" + "I" * (n - 1), 1.0), ("X" * n, 1.0)]
    )
    # The anticommuting terms square to 2I and produce setting estimates 3 and 3^36.
    expected = 2.0 - 3.0**37
    for order in ([0, 1], [1, 0]):
        shots = tcp.Snapshots.from_pauli_measurements(bases[order], outcomes)
        assert shots.energy_variance(hamiltonian) == pytest.approx(
            expected, rel=1e-14, abs=0
        )


def test_blocks_and_shadow_bound_contracts() -> None:
    bases = np.full((4, 1), 3, dtype=np.uint8)
    outcomes = np.zeros((4, 1, 1), dtype=np.uint8)
    snapshots = tcp.Snapshots.from_pauli_measurements(bases, outcomes)
    blocks = snapshots.expectation(
        tcp.PauliWord.from_string("Z"), blocks=2, return_blocks=True
    )
    np.testing.assert_allclose(blocks, [3.0, 3.0])
    nsettings, block_count = tcp.shadow_bound(
        np.array([[3], [1]], dtype=np.uint8), epsilon=0.5
    )
    assert block_count > 0 and nsettings % block_count == 0


def test_renyi_methods_and_energy_variance_have_fixed_values() -> None:
    bases = np.full((2, 1), 3, dtype=np.uint8)
    outcomes = np.zeros((2, 1, 1), dtype=np.uint8)
    snapshots = tcp.Snapshots.from_pauli_measurements(bases, outcomes)
    np.testing.assert_allclose(
        snapshots.renyi_entropy(subsystem_to_keep=[0], method="shadow"), -np.log(5.0)
    )
    hamiltonian = tcp.PauliOperator.from_terms(1, [("Z", 1.0)])
    np.testing.assert_allclose(snapshots.energy_variance(hamiltonian), -8.0)

    repeated = tcp.Snapshots.from_pauli_measurements(
        np.array([[3]], dtype=np.uint8), np.zeros((1, 2, 1), dtype=np.uint8)
    )
    np.testing.assert_allclose(
        repeated.renyi_entropy(subsystem_to_keep=[0], method="randomized_measurement"),
        -np.log(2.0),
    )


def test_energy_variance_accepts_hermitian_square_roundoff() -> None:
    snapshots = tcp.Snapshots.from_pauli_measurements(
        np.full((2, 2), 3, dtype=np.uint8), np.zeros((2, 1, 2), dtype=np.uint8)
    )
    hamiltonian = tcp.PauliOperator.from_terms(
        2, [("ZX", 0.4), ("IX", 0.3), ("ZY", 0.4), ("IY", 0.5)]
    )
    # H^2 = 0.66 II + 0.64 ZI; both Z settings estimate <ZI> = 3.
    np.testing.assert_allclose(
        snapshots.energy_variance(hamiltonian), 2.58, atol=0.0, rtol=1e-12
    )


@pytest.mark.parametrize("n", [52, 53, 64, 129])
@pytest.mark.parametrize("bell", [False, True])
def test_wide_clifford_marginal_retains_identity(n: int, bell: bool) -> None:
    tape = advanced.GateTape(n)
    if bell:
        tape.h(0)
        tape.cnot(0, 1)
    x, z, signs = tcp.StabilizerState.from_clifford_tape(tape).to_tableau()
    outcomes = np.zeros((2, 2, n), dtype=np.uint8)
    if not bell:
        # Opposite Z eigenvalues within each setting must cancel before scaling.
        outcomes[:, 1, 0] = 1
    shots = tcp.Snapshots.from_clifford_measurements(
        np.tile(x, (2, 1)),
        np.tile(z, (2, 1)),
        np.tile(signs, (2, 1)),
        outcomes,
        nqubits=n,
    )
    np.testing.assert_array_equal(shots.rdm(subsystem_to_keep=[0]), np.eye(2) / 2)
    np.testing.assert_array_equal(shots.rdm(subsystem_to_keep=[]), [[1]])
    assert shots.renyi_entropy(subsystem_to_keep=[0]) == pytest.approx(np.log(2))


def test_shadow_renyi_workspace_guard_precedes_large_materialization() -> None:
    snapshots = tcp.Snapshots.from_pauli_measurements(
        np.full((2, 16), 3, dtype=np.uint8),
        np.zeros((2, 1, 16), dtype=np.uint8),
    )
    with pytest.raises(MemoryError):
        snapshots.renyi_entropy(subsystem_to_keep=list(range(16)), max_bytes=1 << 30)


def test_shadow_seeded_calls_are_concurrent_and_replayable() -> None:
    state = np.zeros(64, dtype=np.complex128)
    state[0] = 1.0

    def sample() -> tcp.Snapshots:
        return tcp.Snapshots.sample(
            state, nsettings=8, repeats=1, protocol="clifford", seed=91
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(lambda _: sample(), range(2))
    first_arrays = first.to_arrays()
    second_arrays = second.to_arrays()
    np.testing.assert_array_equal(
        first_arrays.frame_x_words, second_arrays.frame_x_words
    )
    np.testing.assert_array_equal(
        first_arrays.frame_z_words, second_arrays.frame_z_words
    )
    np.testing.assert_array_equal(first_arrays.outcomes, second_arrays.outcomes)


def test_invalid_shadow_inputs_fail_at_the_boundary() -> None:
    with pytest.raises(TypeError):
        tcp.Snapshots.from_pauli_measurements(
            np.array([[1.0]], dtype=np.float64), np.zeros((1, 1, 1), dtype=np.uint8)
        )
    with pytest.raises(ValueError):
        tcp.Snapshots.sample(
            np.array([1.0, 0.0], dtype=np.float64),
            nsettings=1,
            protocol="clifford",
            seed=-1,
        )
    with pytest.raises(ValueError):
        tcp.Snapshots.from_clifford_measurements(
            np.array([[1]], dtype=np.uint64),
            np.array([[0]], dtype=np.uint64),
            np.array([[2]], dtype=np.int8),
            np.zeros((1, 1, 1), dtype=np.uint8),
            nqubits=1,
        )


def test_shadow_bound_strided_integer_codes_keep_range_and_width() -> None:
    rows = np.array([[0, 7, 1, 7], [2, 9, 3, 9]], dtype=np.int64)[:, ::2]
    words = (tcp.PauliWord.from_string("IX"), tcp.PauliWord.from_string("YZ"))
    assert tcp.shadow_bound(rows, 0.5) == tcp.shadow_bound(words, 0.5)
    assert tcp.shadow_bound(np.empty((2, 0), dtype=np.uint8), 0.5) == tcp.shadow_bound(
        (tcp.PauliWord(0, (), ()),) * 2, 0.5
    )
    for invalid in (-1, 256):
        with pytest.raises(ValueError):
            tcp.shadow_bound(np.array([[invalid]], dtype=np.int64), 0.5)


def test_clifford_repeats_keep_frame_phase_and_outcome_parity() -> None:
    # XX and ZZ multiply to -YY. The frame uses -XX and +ZZ.
    x = np.array([[3], [0]], dtype=np.uint64)
    z = np.array([[0], [3]], dtype=np.uint64)
    signs = np.array([[-1, 1]], dtype=np.int8)
    outcomes = np.array([[[0, 0], [0, 1], [1, 1]]], dtype=np.uint8)
    shots = tcp.Snapshots.from_clifford_measurements(x, z, signs, outcomes, nqubits=2)
    observable = tcp.PauliOperator.from_terms(2, [("YY", 3), ("II", 2), ("IZ", 7)])
    # The three YY eigenvalues are +1, -1, +1. IZ is outside this frame.
    assert shots.expectation(observable) == pytest.approx(7.0)


@pytest.mark.parametrize("copies", [1, 256])
def test_local_pauli_support_matches_each_setting_before_averaging(copies: int) -> None:
    bases = np.array([[3, 1, 3], [1, 1, 3]], dtype=np.uint8)
    outcomes = np.array(
        [[[0, 0, 0], [1, 0, 1]], [[0, 0, 0], [0, 1, 0]]], dtype=np.uint8
    )
    shots = tcp.Snapshots.from_pauli_measurements(
        bases.repeat(copies, axis=0), outcomes.repeat(copies, axis=0)
    )
    observable = tcp.PauliOperator.from_terms(
        3, [("III", 0.5), ("ZIZ", 2), ("IXI", -1)]
    )
    values = shots.expectation(observable, blocks=2, return_blocks=True)
    np.testing.assert_array_equal(values, [15.5, 0.5])
    constant = tcp.PauliOperator.from_terms(3, [("III", -2.0)])
    np.testing.assert_array_equal(
        shots.estimate_many([constant, observable], blocks=2, return_blocks=True),
        [[-2.0, 15.5], [-2.0, 0.5]],
    )


def test_exported_snapshots_have_independent_readonly_storage() -> None:
    outcomes = np.array([[[0], [1]]], dtype=np.uint8)
    shots = tcp.Snapshots.from_pauli_measurements(
        np.array([[3]], dtype=np.uint8), outcomes
    )
    first = shots.to_arrays()
    second = shots.to_arrays()
    for a, b in ((first.bases, second.bases), (first.outcomes, second.outcomes)):
        assert a.flags.c_contiguous and not a.flags.writeable
        assert not np.shares_memory(a, b)
    np.testing.assert_array_equal(first.outcomes, outcomes)


def test_numpy_owns_each_snapshot_and_tableau_export() -> None:
    pauli = tcp.Snapshots.from_pauli_measurements(
        np.asarray([[3]], dtype=np.uint8), np.asarray([[[1]]], dtype=np.uint8)
    ).to_arrays()
    clifford = tcp.Snapshots.from_clifford_measurements(
        np.asarray([[0]], dtype=np.uint64),
        np.asarray([[1]], dtype=np.uint64),
        np.asarray([[1]], dtype=np.int8),
        np.asarray([[[1]]], dtype=np.uint8),
        nqubits=1,
    ).to_arrays()
    tableau = tcp.StabilizerState.zero_state(1).to_tableau()
    arrays = [
        pauli.bases,
        pauli.outcomes,
        clifford.frame_x_words,
        clifford.frame_z_words,
        clifford.frame_signs,
        clifford.outcomes,
        *tableau,
    ]
    assert all(
        value.flags.owndata and value.flags.c_contiguous and not value.flags.writeable
        for value in arrays
    )
    assert [value.item() for value in arrays] == [3, 1, 0, 1, 1, 1, 0, 1, 1]
