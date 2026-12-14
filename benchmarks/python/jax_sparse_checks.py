"""Numerical checks for TensorCircuit JAX sparse benchmarks, outside timed calls."""

from __future__ import annotations

from typing import Any

import numpy as np
from pytest_benchmark.fixture import BenchmarkFixture

from tencirpauli import PauliOperator


def check_jax_sparse(
    benchmark: BenchmarkFixture,
    matrix: Any,
    operator: PauliOperator,
    state: np.ndarray,
    *,
    canonical: bool,
) -> None:
    """Record physical storage and verify the represented operator."""
    assert matrix.shape == (state.size, state.size)
    nse = int(matrix.nse)
    assert matrix.data.shape == (nse,)
    assert matrix.indices.shape == (nse, 2)
    benchmark.extra_info.update(
        nse=nse,
        nonzero_data=int(np.count_nonzero(np.asarray(matrix.data))),
        unique_indices=bool(matrix.unique_indices),
        indices_sorted=bool(matrix.indices_sorted),
        storage_bytes=int(matrix.data.nbytes + matrix.indices.nbytes),
    )
    if canonical:
        assert matrix.unique_indices and matrix.indices_sorted
        # JAX may retain explicit zeros or pad the canonical storage.
        significant = np.count_nonzero(np.abs(np.asarray(matrix.data)) > 1e-12)
        assert significant == np.count_nonzero(np.abs(operator.coo().data) > 1e-12)
    np.testing.assert_allclose(
        np.asarray(matrix @ state), operator.mvp(state), rtol=1e-12, atol=1e-12
    )
