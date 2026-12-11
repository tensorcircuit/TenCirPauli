"""Exact additive charges, finite charge sectors, and restricted execution."""

from __future__ import annotations

import cmath
import math
import threading
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np

from . import _native
from ._native_mvp import (
    NativePlanMetadata,
    _build_native_plan_metadata,
    _NativeMvpFacade,
    _read_coo_arrays,
    _read_csr_arrays,
)
from ._validation import validate_nonnegative_int
from .hamiltonian import (
    DEFAULT_MAX_BYTES,
    MIXED_RADIX_BASIS_ORDERING,
    COOMatrix,
    CSRMatrix,
    _check_allocation,
    _effective_max_bytes,
    _enforced_max_bytes,
    _validate_apply_into_buffers,
    _validate_max_bytes,
)
from .pauli import PauliOperator
from .structured import (
    BosonWord,
    FermionWord,
    OperatorSpace,
    QuditWeylWord,
    _make_operator,
    _StructuredOperator,
    _Term,
)


ChargeStorage = Literal["eager", "lazy"]


def _validate_storage(value: object) -> ChargeStorage:
    if value == "eager":
        return "eager"
    if value == "lazy":
        return "lazy"
    raise ValueError("storage must be either 'eager' or 'lazy'")


def _charge_materialization_bytes(
    dimension: int, transition_count: int, target: str
) -> int:
    if target == "dense":
        return dimension * dimension * 16
    if target == "coo":
        return transition_count * 32
    if target == "csr":
        return (dimension + 1) * 8 + transition_count * 24
    raise ValueError(f"unsupported charge materialization target: {target}")


def _checked_float(value: Union[int, float], name: str) -> float:
    """Convert a public charge scalar to the ordinary binary64 representation."""
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be representable as a finite float64") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _exact_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _exact_nonnegative(value: object, name: str) -> int:
    return validate_nonnegative_int(value, name)


def _sparse_vector(
    values: Optional[Mapping[object, object]], count: int, name: str
) -> Tuple[int, ...]:
    result = [0] * count
    if values is None:
        return tuple(result)
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    for key, value in values.items():
        index = _exact_nonnegative(key, f"{name} index")
        if index >= count:
            raise ValueError(f"{name} index {index} is outside the operator space")
        result[index] = _exact_int(value, f"{name} weight")
    return tuple(result)


def _qubit_levels(
    values: Optional[Mapping[object, object]], count: int
) -> Tuple[Tuple[int, int], ...]:
    result = [(0, 0) for _ in range(count)]
    if values is None:
        return tuple(result)
    if not isinstance(values, Mapping):
        raise TypeError("qubits must be a mapping")
    for key, value in values.items():
        index = _exact_nonnegative(key, "qubit index")
        if index >= count:
            raise ValueError(f"qubit index {index} is outside the operator space")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("each qubit charge must be a (level0, level1) pair")
        result[index] = (
            _exact_int(value[0], "qubit level"),
            _exact_int(value[1], "qubit level"),
        )
    return tuple(result)


def _qudit_spin_max(dimension: int) -> int:
    if dimension < 3:
        raise ValueError("qudit dimension must be at least 3")
    return (dimension - 1) // 2 if dimension % 2 else dimension - 1


def _qudit_spectrum(dimension: int) -> Tuple[int, ...]:
    """Return the exact integer-normalized local spin-z spectrum."""
    maximum = _qudit_spin_max(dimension)
    step = 1 if dimension % 2 else 2
    return tuple(maximum - step * level for level in range(dimension))


def _qudit_vector(
    values: Optional[Mapping[object, object]], count: int, name: str
) -> Tuple[int, ...]:
    result = [0] * count
    if values is None:
        return tuple(result)
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    for key, value in values.items():
        index = _exact_nonnegative(key, f"{name} index")
        if index >= count:
            raise ValueError(f"{name} index {index} is outside the operator space")
        result[index] = _exact_int(value, f"{name} weight")
    return tuple(result)


class AdditiveCharge:
    """Immutable exact integer-valued diagonal charge on an ``OperatorSpace``.

    The mapping arguments use local-axis indices as dictionary keys. Their
    values define the contribution of that axis to the charge on an
    occupation-basis state::

        Q = offset + sum(fermion_weight[m] * n_m)
                    + sum(boson_weight[m] * n_m)
                    + sum(qubit_level_charge[j, level_j])
                    + sum(qudit_weight[j] * spin_z_level[j])

    ``fermions={mode: weight}`` assigns ``weight * n_mode`` with
    ``n_mode`` in ``{0, 1}``. ``bosons={mode: weight}`` assigns
    ``weight * n_mode`` with an arbitrary non-negative boson occupation.
    ``qubits={index: (level_0, level_1)}`` explicitly assigns the two charge
    values for the computational basis levels ``|0>`` and ``|1>``. Unlisted
    axes have zero weight. ``offset`` is added once to every basis-state
    eigenvalue, so ``bosons={0: -1}, offset=1`` represents ``1 - n_0``.

    ``qudits={site: weight}`` multiplies the canonical integer-normalized
    spin-z spectrum: for odd dimension ``d`` it is
    ``(d - 1) / 2, ..., -(d - 1) / 2``; for even ``d`` it is
    ``d - 1, d - 3, ..., -(d - 1)``. Arbitrary per-level boson or qudit
    lookup tables are not part of this API.

    This class represents an exact additive charge and the condition
    ``[operator, Q] = 0``. It is not a modular occupation-parity constraint
    and it is not a Pauli ``Z2SymmetryAnalysis``. Charges are the input to
    :meth:`sector` and :func:`analyze_charge`.
    """

    __slots__ = (
        "_locked",
        "boson_weights",
        "fermion_weights",
        "name",
        "offset",
        "qubit_levels",
        "qudit_weights",
        "space",
    )
    space: OperatorSpace
    name: str
    offset: int
    fermion_weights: Tuple[int, ...]
    boson_weights: Tuple[int, ...]
    qubit_levels: Tuple[Tuple[int, int], ...]
    qudit_weights: Tuple[int, ...]
    _locked: bool

    def __init__(
        self,
        space: OperatorSpace,
        *,
        name: str = "",
        fermions: Optional[Mapping[object, object]] = None,
        bosons: Optional[Mapping[object, object]] = None,
        qubits: Optional[Mapping[object, object]] = None,
        qudits: Optional[Mapping[object, object]] = None,
        offset: int = 0,
    ) -> None:
        if not isinstance(space, OperatorSpace):
            raise TypeError("space must be an OperatorSpace")
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "offset", _exact_int(offset, "offset"))
        object.__setattr__(
            self,
            "fermion_weights",
            _sparse_vector(fermions, space.fermions, "fermions"),
        )
        object.__setattr__(
            self, "boson_weights", _sparse_vector(bosons, space.bosons, "bosons")
        )
        object.__setattr__(self, "qubit_levels", _qubit_levels(qubits, space.qubits))
        object.__setattr__(
            self,
            "qudit_weights",
            _qudit_vector(qudits, len(space.qudits), "qudits"),
        )
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("AdditiveCharge is immutable")
        object.__setattr__(self, name, value)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AdditiveCharge)
            and self.space == other.space
            and self.offset == other.offset
            and self.fermion_weights == other.fermion_weights
            and self.boson_weights == other.boson_weights
            and self.qubit_levels == other.qubit_levels
            and self.qudit_weights == other.qudit_weights
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.space,
                self.offset,
                self.fermion_weights,
                self.boson_weights,
                self.qubit_levels,
                self.qudit_weights,
            )
        )

    @property
    def layout_fingerprint(self) -> Tuple[Tuple[str, int, int], ...]:
        """Return the axis layout required by operators using this charge.

        The fingerprint is deterministic and can be compared with another
        operator-space fingerprint before constructing a sector.
        """
        return self.space.layout_fingerprint

    def as_operator(
        self, *, max_bytes: Optional[int] = DEFAULT_MAX_BYTES
    ) -> _StructuredOperator:
        """Materialize the charge generator as a structured operator.

        Returns:
            A canonical operator whose diagonal eigenvalue on each basis state
            is the charge value. The result preserves the charge's operator
            space and deterministic term ordering.

        Raises:
            MemoryError: If the estimated operator workspace exceeds
                ``max_bytes``.
        """
        identity_qubits = (0,) * self.space.qubits
        identity_qudit = (
            QuditWeylWord(self.space.qudits[0])
            if self.space.qudits
            and not (self.space.fermions or self.space.bosons or self.space.qubits)
            else None
        )
        terms: List[_Term] = []
        if self.offset:
            terms.append(
                _Term(
                    None,
                    None,
                    identity_qubits,
                    identity_qudit,
                    None,
                    complex(_checked_float(self.offset, "charge offset")),
                )
            )
        for mode, weight in enumerate(self.fermion_weights):
            if weight:
                terms.append(
                    _Term(
                        FermionWord(self.space.fermions, (mode,), (mode,)),
                        None,
                        identity_qubits,
                        identity_qudit,
                        None,
                        complex(_checked_float(weight, "fermion charge weight")),
                    )
                )
        for mode, weight in enumerate(self.boson_weights):
            if weight:
                terms.append(
                    _Term(
                        None,
                        BosonWord(self.space.bosons, ((mode, 1, 1),)),
                        identity_qubits,
                        identity_qudit,
                        None,
                        complex(_checked_float(weight, "boson charge weight")),
                    )
                )
        for index, (level_zero, level_one) in enumerate(self.qubit_levels):
            identity_coefficient = (level_zero + level_one) / 2.0
            z_coefficient = (level_zero - level_one) / 2.0
            if identity_coefficient:
                terms.append(
                    _Term(
                        None,
                        None,
                        identity_qubits,
                        identity_qudit,
                        None,
                        complex(
                            _checked_float(
                                identity_coefficient, "qubit charge identity"
                            )
                        ),
                    )
                )
            if z_coefficient:
                codes = [0] * self.space.qubits
                codes[index] = 3
                terms.append(
                    _Term(
                        None,
                        None,
                        tuple(codes),
                        identity_qudit,
                        None,
                        complex(
                            _checked_float(z_coefficient, "qubit charge Z coefficient")
                        ),
                    )
                )
        if self.space.qudits:
            dimension = self.space.qudits[0]
            spectrum = _qudit_spectrum(dimension)
            for site, weight in enumerate(self.qudit_weights):
                if not weight:
                    continue
                scale = _checked_float(weight, "qudit charge weight")
                for exponent in range(1, dimension):
                    coefficient = (
                        scale
                        * sum(
                            spectrum[level]
                            * cmath.exp(-2j * math.pi * exponent * level / dimension)
                            for level in range(dimension)
                        )
                        / dimension
                    )
                    if coefficient.real == 0.0 and coefficient.imag == 0.0:
                        continue
                    triples = [(site, 0, exponent)]
                    terms.append(
                        _Term(
                            None,
                            None,
                            identity_qubits,
                            QuditWeylWord(dimension, tuple(triples)),
                            None,
                            coefficient,
                        )
                    )
        return _make_operator(self.space, terms, max_bytes)

    def as_pauli(self) -> PauliOperator:
        """Materialize a pure-qubit charge as a Pauli operator.

        The qubit level pair ``(level_0, level_1)`` is decomposed into an
        identity coefficient and a ``Z`` coefficient. Fermion, boson, and
        qudit charges are rejected because they are not Pauli operators.
        """
        if self.space.fermions or self.space.bosons or self.space.qudits:
            raise ValueError("as_pauli requires a pure qubit charge space")
        terms: List[Tuple[Tuple[int, ...], complex]] = []
        if self.offset:
            terms.append(
                (
                    (0,) * self.space.qubits,
                    complex(_checked_float(self.offset, "charge offset")),
                )
            )
        for index, (level_zero, level_one) in enumerate(self.qubit_levels):
            identity_coefficient = (level_zero + level_one) / 2.0
            z_coefficient = (level_zero - level_one) / 2.0
            if identity_coefficient:
                terms.append(
                    (
                        (0,) * self.space.qubits,
                        complex(
                            _checked_float(
                                identity_coefficient, "qubit charge identity"
                            )
                        ),
                    )
                )
            if z_coefficient:
                codes = [0] * self.space.qubits
                codes[index] = 3
                terms.append(
                    (
                        tuple(codes),
                        complex(
                            _checked_float(z_coefficient, "qubit charge Z coefficient")
                        ),
                    )
                )
        return PauliOperator.from_terms(self.space.qubits, terms)

    def sector(
        self,
        value: int,
        *,
        boson_cutoffs: Optional[Mapping[object, object]] = None,
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> "ChargeSector":
        """Select one exact charge value as a reusable finite sector plan.

        Args:
            value: Required charge eigenvalue.
            boson_cutoffs: Optional inclusive upper occupation bound for each
                boson mode. Every boson mode must have a finite cutoff when a
                finite sector basis is needed.
            max_bytes: Best-effort bound for the rank/unrank plan workspace.

        Returns:
            A :class:`ChargeSector` with deterministic mixed-radix ordering.

        Examples:
            >>> import tencirpauli as tcp
            >>> space = tcp.OperatorSpace(qubits=2)
            >>> charge = tcp.AdditiveCharge(space, qubits={0: (0, 1), 1: (0, 1)})
            >>> charge.sector(1).dimension
            2
        """
        return ChargeSector(
            ((self, _exact_int(value, "sector value")),),
            boson_cutoffs=boson_cutoffs,
            max_bytes=max_bytes,
        )

    def __repr__(self) -> str:
        return f"AdditiveCharge(name={self.name!r}, space={self.space.axes!r})"


class AdditiveSymmetryAnalysis:
    """Lightweight exact commutator result for one additive charge.

    ``is_conserved`` is true exactly when the analyzed operator commutes with
    the diagonal charge, ``[operator, charge] = 0``, after native
    canonicalization and aggregation. ``commutator_term_count`` is the number
    of surviving canonical terms in that commutator; zero therefore means
    exact cancellation, not merely a small numerical residual. This result
    describes additive-charge conservation only and does not discover Pauli
    ``Z2`` generators or occupation-parity sectors.
    """

    __slots__ = ("charge", "commutator_term_count", "is_conserved", "method")
    charge: AdditiveCharge
    is_conserved: bool
    commutator_term_count: int
    method: str

    def __init__(
        self,
        charge: AdditiveCharge,
        is_conserved: bool,
        commutator_term_count: int,
        method: str = "canonical_commutator",
    ) -> None:
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "is_conserved", bool(is_conserved))
        object.__setattr__(self, "commutator_term_count", int(commutator_term_count))
        object.__setattr__(self, "method", method)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("AdditiveSymmetryAnalysis is immutable")

    def __repr__(self) -> str:
        return (
            "AdditiveSymmetryAnalysis("
            f"is_conserved={self.is_conserved}, "
            f"commutator_term_count={self.commutator_term_count})"
        )


def _validate_constraint_layout(
    constraints: Sequence[Tuple[AdditiveCharge, int]],
) -> Tuple[Tuple[AdditiveCharge, int], ...]:
    if not constraints:
        raise ValueError("ChargeSector requires at least one charge constraint")
    normalized: List[Tuple[AdditiveCharge, int]] = []
    for item in constraints:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("constraints must contain (AdditiveCharge, value) pairs")
        charge, value = item
        if not isinstance(charge, AdditiveCharge):
            raise TypeError("constraints must contain AdditiveCharge values")
        normalized_value = _exact_int(value, "sector value")
        if any(existing == charge for existing, _ in normalized):
            raise ValueError("ChargeSector constraints must not repeat a charge")
        normalized.append((charge, normalized_value))
    return tuple(normalized)


def _resolve_boson_cutoffs(
    constraints: Tuple[Tuple[AdditiveCharge, int], ...],
    supplied: Optional[Mapping[object, object]],
) -> Dict[int, int]:
    boson_count = constraints[0][0].space.bosons
    result: Dict[int, int] = {}
    if supplied is not None:
        if not isinstance(supplied, Mapping):
            raise TypeError("boson_cutoffs must be a mapping")
        for key, value in supplied.items():
            mode = _exact_nonnegative(key, "boson cutoff index")
            if mode >= boson_count:
                raise ValueError("boson cutoff index is outside the operator space")
            result[mode] = _exact_nonnegative(value, "boson cutoff")
    if len(result) == boson_count:
        return result
    inferred: Dict[int, int] = {}
    for charge, value in constraints:
        # A signed boson row cannot bound each mode independently. Other
        # constraints may still supply a finite upper bound.
        if any(weight < 0 for weight in charge.boson_weights):
            continue
        minimum = sum(min(0, weight) for weight in charge.fermion_weights)
        minimum += sum(min(levels) for levels in charge.qubit_levels)
        minimum -= sum(
            abs(weight) * _qudit_spin_max(dimension)
            for weight, dimension in zip(
                charge.qudit_weights, charge.space.qudits, strict=True
            )
        )
        # Below the finite minimum the sector is empty. A zero cutoff lets
        # the rank plan represent that empty sector without a negative bound.
        residual = max(0, value - charge.offset - minimum)
        for mode, weight in enumerate(charge.boson_weights):
            if weight > 0 and mode not in result:
                upper = residual // weight
                inferred[mode] = min(inferred.get(mode, upper), upper)
    result.update(inferred)
    if len(result) != boson_count:
        raise ValueError(
            "boson sector finiteness cannot be proved; provide an inclusive "
            "cutoff for every unresolved boson mode"
        )
    return result


def _local_dimensions(
    space: OperatorSpace, cutoffs: Mapping[int, int]
) -> Tuple[int, ...]:
    """Return finite local dimensions without multiplying the full space.

    A selected charge sector can be small even when the Cartesian product of
    all local axes is wider than a platform index (for example, one fermion
    in 65 modes).  The selected dimension is checked by the rank/unrank plan
    after its suffix counts are built; this helper must not impose a full
    Hilbert-space ceiling of its own.
    """
    return tuple(
        cutoffs[axis.index] + 1 if axis.domain == "boson" else axis.dimension
        for axis in space._axes
    )


class ChargeSector:
    """Immutable rank/unrank plan for simultaneous additive charge constraints.

    Each constraint is a ``(AdditiveCharge, target_value)`` pair. The sector
    enumerates only finite occupation-basis states of the common
    :class:`~tencirpauli.OperatorSpace` whose additive charge eigenvalues
    equal all requested targets. The basis rows contain one local occupation
    per operator-space axis, ordered as fermions, bosons, qubits, then
    qudits; boson axes require inclusive finite cutoffs.

    The ordering is ``operator_space_axis0_msb_mixed_radix`` and is shared by
    ``rank``, ``unrank``, ``basis_states`` and restricted matrix targets.
    ``ChargeSector`` is an occupation-space restriction, not Pauli
    ``Z2`` tapering: it does not accept Pauli generators, remove qubits, or
    transform a non-diagonal stabilizer. An operator passed to
    ``restrict_charge`` must preserve every selected charge sector.
    """

    __slots__ = (
        "_locked",
        "_native_plan",
        "basis_ordering",
        "boson_cutoffs",
        "constraints",
        "dimension",
        "estimated_bytes",
        "local_dimensions",
        "space",
    )
    constraints: Tuple[Tuple[AdditiveCharge, int], ...]
    space: OperatorSpace
    boson_cutoffs: Tuple[Tuple[int, int], ...]
    local_dimensions: Tuple[int, ...]
    basis_ordering: str
    dimension: int
    estimated_bytes: int
    _native_plan: Any
    _locked: bool

    def __init__(
        self,
        constraints: Sequence[Tuple[AdditiveCharge, int]],
        *,
        boson_cutoffs: Optional[Mapping[object, object]] = None,
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> None:
        _validate_max_bytes(max_bytes)
        normalized = _validate_constraint_layout(constraints)
        space = normalized[0][0].space
        if any(charge.space != space for charge, _ in normalized):
            raise ValueError("all charge constraints require the same OperatorSpace")
        cutoffs = _resolve_boson_cutoffs(normalized, boson_cutoffs)
        dimensions = _local_dimensions(space, cutoffs)
        target = tuple(value - charge.offset for charge, value in normalized)
        contribution_entries = sum(dimensions)
        contribution_upper_bound = (
            contribution_entries * len(normalized) * 16
            + len(dimensions) * 64
            + len(normalized) * 16
        )
        _check_allocation(
            contribution_upper_bound,
            max_bytes,
            "charge-sector contribution preflight",
        )
        axis_kinds = {
            "fermion": 0,
            "boson": 1,
            "qubit": 2,
            "qudit": 3,
        }
        compact_values = (
            tuple(
                value
                for charge, _ in normalized
                for value in (
                    *charge.fermion_weights,
                    *charge.boson_weights,
                    *(level for levels in charge.qubit_levels for level in levels),
                    *charge.qudit_weights,
                )
            )
            + target
        )
        if any(value < -(1 << 127) or value >= (1 << 127) for value in compact_values):
            raise OverflowError(
                "charge weights and targets must fit the bounded native i128 representation"
            )
        native_plan = _native.charge_sector_plan_compact(
            list(dimensions),
            [axis_kinds[axis.domain] for axis in space._axes],
            [axis.index for axis in space._axes],
            [list(charge.fermion_weights) for charge, _ in normalized],
            [list(charge.boson_weights) for charge, _ in normalized],
            [list(charge.qubit_levels) for charge, _ in normalized],
            [list(charge.qudit_weights) for charge, _ in normalized],
            list(target),
            _effective_max_bytes(max_bytes),
        )
        dimension = int(native_plan.dimension)
        estimated_bytes = int(native_plan.estimated_bytes)
        object.__setattr__(self, "constraints", normalized)
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "boson_cutoffs", tuple(sorted(cutoffs.items())))
        object.__setattr__(self, "local_dimensions", dimensions)
        object.__setattr__(self, "basis_ordering", MIXED_RADIX_BASIS_ORDERING)
        object.__setattr__(self, "dimension", int(dimension))
        object.__setattr__(self, "estimated_bytes", int(estimated_bytes))
        object.__setattr__(self, "_native_plan", native_plan)
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("ChargeSector is immutable")
        object.__setattr__(self, name, value)

    def _validate_occupations(self, occupations: Sequence[object]) -> Tuple[int, ...]:
        values = tuple(_exact_nonnegative(value, "occupation") for value in occupations)
        if len(values) != len(self.local_dimensions):
            raise ValueError("occupations must match OperatorSpace.axes length")
        if any(
            value >= dimension
            for value, dimension in zip(values, self.local_dimensions, strict=True)
        ):
            raise ValueError("occupation is outside the finite sector layout")
        return values

    def rank(self, occupations: Sequence[object]) -> int:
        """Return the deterministic rank of a selected basis occupation.

        Args:
            occupations: One non-negative occupation per ``OperatorSpace``
                axis, in ``local_dimensions`` order.

        Returns:
            An integer in ``[0, dimension)``. No basis array is materialized.

        Raises:
            ValueError: If the occupations have the wrong length, exceed a
                local dimension, or violate any charge constraint.
        """
        values = self._validate_occupations(occupations)
        return int(self._native_plan.rank(values))

    def unrank(self, index: int) -> Tuple[int, ...]:
        """Return the occupation tuple at a deterministic sector index.

        Args:
            index: Zero-based index in the restricted sector ordering.

        Returns:
            One occupation per operator-space axis. This operation does not
            materialize any preceding basis state.

        Raises:
            IndexError: If ``index`` is outside ``[0, dimension)``.
        """
        index = _exact_nonnegative(index, "sector index")
        if index >= self.dimension:
            raise IndexError("sector index is out of range")
        return tuple(int(value) for value in self._native_plan.unrank(index))

    def basis_states(
        self, *, max_bytes: Optional[int] = DEFAULT_MAX_BYTES
    ) -> np.ndarray[Any, Any]:
        """Materialize all selected occupations as a read-only ``uint64`` array.

        The result has shape ``(dimension, len(local_dimensions))`` and follows
        the same ordering as :meth:`rank` and :meth:`unrank`. This is an
        explicit potentially large allocation; use ``max_bytes`` to guard it.
        """
        _validate_max_bytes(max_bytes)
        axis_count = len(self.local_dimensions)
        _check_allocation(
            self.dimension * max(axis_count, 1) * 8,
            max_bytes,
            "charge-sector basis states",
        )
        native_values: np.ndarray[Any, Any] = np.asarray(
            self._native_plan.basis_states(_effective_max_bytes(max_bytes)),
            dtype=np.uint64,
        ).reshape((self.dimension, axis_count))
        native_values.setflags(write=False)
        return native_values

    def __repr__(self) -> str:
        return f"ChargeSector(dimension={self.dimension}, constraints={len(self.constraints)})"


class ChargeMvpPlan(_NativeMvpFacade):
    """Reusable matrix-free transition plan in a finite charge-sector basis.

    The native handle owns validated destination-major CSR storage and can
    apply the same restricted operator to many state vectors without
    materializing a dense matrix. Public COO row indices are derived only when
    requested.
    """

    __slots__ = (
        "_execution",
        "_locked",
        "_metadata",
    )
    _execution: Any
    _metadata: NativePlanMetadata
    _locked: bool

    def __init__(
        self,
        dimension: int,
        term_count: int,
        *,
        native_plan: Any,
        storage: ChargeStorage = "eager",
        execution_family: str = "generic",
    ) -> None:
        normalized_storage = _validate_storage(storage)
        retained_bytes = int(native_plan.estimated_bytes)
        object.__setattr__(self, "_execution", native_plan)
        object.__setattr__(
            self,
            "_metadata",
            _build_native_plan_metadata(
                dimension=int(dimension),
                term_count=int(term_count),
                storage=normalized_storage,
                basis_ordering=MIXED_RADIX_BASIS_ORDERING,
                execution_family=execution_family,
                native_variant=str(native_plan.native_variant),
                retained_format="csr",
                source_term_count=int(term_count),
                schedule_count=int(native_plan.schedule_count),
                estimated_retained_bytes=retained_bytes,
                estimated_construction_peak_bytes=int(
                    native_plan.estimated_construction_peak_bytes
                ),
                transition_count=int(native_plan.transition_count),
            ),
        )
        object.__setattr__(self, "_locked", True)

    @property
    def _native_plan(self) -> Any:
        """Compatibility access to the single retained native execution handle."""
        return self._execution

    def _csr_arrays(
        self,
        *,
        max_bytes: Optional[int] = None,
    ) -> Tuple[
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
    ]:
        return _read_csr_arrays(self._execution, max_bytes)

    def _coo_arrays(
        self,
        *,
        max_bytes: Optional[int] = None,
    ) -> Tuple[
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
    ]:
        return _read_coo_arrays(self._execution, max_bytes)

    @property
    def indptr(self) -> np.ndarray[Any, Any]:
        """Return a read-only CSR pointer array generated from the native handle."""
        return self._csr_arrays()[0]

    @property
    def columns(self) -> np.ndarray[Any, Any]:
        """Return read-only CSR column indices generated from the native handle."""
        return self._csr_arrays()[1]

    @property
    def coefficients(self) -> np.ndarray[Any, Any]:
        """Return read-only CSR values generated from the native handle."""
        return self._csr_arrays()[2]

    @property
    def rows(self) -> np.ndarray[Any, Any]:
        """Return read-only COO row indices generated from the native handle."""
        return self._coo_arrays()[0]

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("ChargeMvpPlan is immutable")
        object.__setattr__(self, name, value)


def _compile_charge_eager_native(
    sector: ChargeSector,
    operator: Union[_StructuredOperator, PauliOperator],
    max_bytes: Optional[int],
) -> Any:
    """Lower shared schedules straight into native CSR for eager storage."""
    native_handle = operator._native_handle
    if native_handle is None:
        raise RuntimeError("charge restriction requires a native operator handle")
    level_rows = [
        tuple((float(zero), float(one)) for zero, one in charge.qubit_levels)
        for charge, _ in sector.constraints
    ]
    qudit_rows = [
        tuple(float(value) for value in charge.qudit_weights)
        for charge, _ in sector.constraints
    ]
    if isinstance(operator, PauliOperator):
        if not isinstance(native_handle, _native.NativePauliOperatorHandle):
            raise RuntimeError("Pauli restriction received an invalid handle")
        termwise_conserved = all(
            native_handle.termwise_conserves_charge(levels) for levels in level_rows
        )
        return sector._native_plan.compile_eager_pauli_handle(
            native_handle,
            termwise_conserved,
            _effective_max_bytes(max_bytes),
        )
    if isinstance(
        native_handle,
        (_native.NativeFermionOperatorHandle, _native.NativeBosonOperatorHandle),
    ):
        native_handle = native_handle.to_hybrid()
    if not isinstance(native_handle, _native.NativeHybridOperatorHandle):
        raise RuntimeError("charge restriction received an invalid handle")
    termwise_conserved = all(
        native_handle.termwise_conserves_charge(
            tuple(float(value) for value in charge.fermion_weights),
            tuple(float(value) for value in charge.boson_weights),
            levels,
            qudit_weights,
        )
        for (charge, _), levels, qudit_weights in zip(
            sector.constraints, level_rows, qudit_rows, strict=True
        )
    )
    return sector._native_plan.compile_eager_hybrid_handle(
        native_handle,
        termwise_conserved,
        _effective_max_bytes(max_bytes),
    )


class ChargeLazyMvpPlan(_NativeMvpFacade):
    """Explicitly lazy native MVP plan for a finite charge sector.

    Unlike :class:`ChargeMvpPlan`, this plan does not retain the complete
    restricted transition graph. The native implementation enumerates source
    basis states and aggregates destinations for one source column at a time.
    Dense and sparse materialization are intentionally unavailable for this
    storage strategy.
    """

    __slots__ = (
        "_execution",
        "_locked",
        "_metadata",
        "_sector_plan",
    )
    _locked: bool
    _sector_plan: Any
    _execution: Any
    _metadata: NativePlanMetadata

    def __init__(
        self,
        sector: ChargeSector,
        term_count: int,
        operator: Union[_StructuredOperator, PauliOperator],
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> None:
        native_handle = operator._native_handle
        if native_handle is None:
            raise RuntimeError("charge restriction requires a native operator handle")
        level_rows = [
            tuple(
                (float(level_zero), float(level_one))
                for level_zero, level_one in charge.qubit_levels
            )
            for charge, _ in sector.constraints
        ]
        qudit_rows = [
            tuple(float(value) for value in charge.qudit_weights)
            for charge, _ in sector.constraints
        ]
        termwise_conserved = False
        if isinstance(operator, PauliOperator):
            if not isinstance(native_handle, _native.NativePauliOperatorHandle):
                raise RuntimeError("Pauli restriction received an invalid handle")
            termwise_conserved = all(
                native_handle.termwise_conserves_charge(levels) for levels in level_rows
            )
            native_execution = sector._native_plan.compile_mvp_pauli_handle(
                native_handle,
                termwise_conserved,
                _effective_max_bytes(max_bytes),
            )
        else:
            if isinstance(
                native_handle,
                (
                    _native.NativeFermionOperatorHandle,
                    _native.NativeBosonOperatorHandle,
                ),
            ):
                native_handle = native_handle.to_hybrid()
            if not isinstance(native_handle, _native.NativeHybridOperatorHandle):
                raise RuntimeError("charge restriction received an invalid handle")
            termwise_conserved = all(
                native_handle.termwise_conserves_charge(
                    tuple(float(value) for value in charge.fermion_weights),
                    tuple(float(value) for value in charge.boson_weights),
                    levels,
                    qudit_weights,
                )
                for (charge, _), levels, qudit_weights in zip(
                    sector.constraints, level_rows, qudit_rows, strict=True
                )
            )
            native_execution = sector._native_plan.compile_mvp_hybrid_handle(
                native_handle,
                termwise_conserved,
                _effective_max_bytes(max_bytes),
            )
        retained_bytes = int(native_execution.estimated_bytes)
        object.__setattr__(self, "_sector_plan", sector._native_plan)
        object.__setattr__(self, "_execution", native_execution)
        object.__setattr__(
            self,
            "_metadata",
            _build_native_plan_metadata(
                dimension=sector.dimension,
                term_count=int(term_count),
                storage="lazy",
                basis_ordering=MIXED_RADIX_BASIS_ORDERING,
                execution_family=str(native_execution.execution_family),
                native_variant=str(native_execution.native_variant),
                retained_format="compiled_actions",
                source_term_count=int(term_count),
                schedule_count=int(native_execution.schedule_count),
                estimated_retained_bytes=retained_bytes,
                estimated_construction_peak_bytes=retained_bytes,
                transition_count=None,
            ),
        )
        object.__setattr__(self, "_locked", True)

    @property
    def _native_plan(self) -> Any:
        """Compatibility access to the sector-plan lifetime owner."""
        return self._sector_plan

    @property
    def _native_execution(self) -> Any:
        """Compatibility access to the single numerical execution handle."""
        return self._execution

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("ChargeLazyMvpPlan is immutable")
        object.__setattr__(self, name, value)


class ChargeRestrictedOperator:
    """Exact action of a conserved structured or Pauli operator in one sector.

    Construction validates exact charge conservation and retains a compact
    lazy plan. Explicit sparse/dense materialization or an eager MVP request
    installs one immutable transition-graph cache on this mathematical facade.
    The result is a numerical operator on the selected occupation basis, not a
    new ``FermionOperator`` or ``PauliOperator``. Apply fermion-to-qubit
    mapping, Pauli algebra, or Pauli ``Z2`` tapering to the source operator
    before restriction; a ``ChargeRestrictedOperator`` does not define a
    Jordan--Wigner map for its generally non-power-of-two sector dimension.
    """

    __slots__ = (
        "_eager_plan",
        "_lazy_plan",
        "_lock",
        "_locked",
        "dimension",
        "operator",
        "sector",
        "storage",
    )
    operator: Union[_StructuredOperator, PauliOperator]
    sector: ChargeSector
    dimension: int
    _lazy_plan: Optional[ChargeLazyMvpPlan]
    _eager_plan: Optional[ChargeMvpPlan]
    _lock: threading.Lock
    storage: ChargeStorage
    _locked: bool

    def __init__(
        self,
        operator: Union[_StructuredOperator, PauliOperator],
        sector: ChargeSector,
        *,
        storage: ChargeStorage = "lazy",
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> None:
        storage = _validate_storage(storage)
        if not isinstance(sector, ChargeSector):
            raise TypeError("sector must be a ChargeSector")
        if isinstance(operator, PauliOperator):
            if sector.space != OperatorSpace(qubits=operator.nqubits):
                raise ValueError(
                    "Pauli operator and charge sector layouts are incompatible"
                )
        elif isinstance(operator, _StructuredOperator):
            if operator.space != sector.space:
                raise ValueError("operator and charge sector layouts are incompatible")
        else:
            raise TypeError("operator must be a structured or Pauli operator")
        for charge, _ in sector.constraints:
            if not analyze_charge(operator, charge, max_bytes=max_bytes).is_conserved:
                raise ValueError(
                    "selected charge sector requires an exactly conserved operator"
                )
        term_count = operator.term_count
        if storage == "eager":
            native = _compile_charge_eager_native(sector, operator, max_bytes)
            execution_family = (
                "factorized"
                if str(native.native_variant) == "factorized"
                else "generic"
            )
            eager_plan = ChargeMvpPlan(
                sector.dimension,
                term_count,
                native_plan=native,
                execution_family=execution_family,
            )
            object.__setattr__(self, "operator", operator)
            object.__setattr__(self, "sector", sector)
            object.__setattr__(self, "dimension", sector.dimension)
            object.__setattr__(self, "storage", storage)
            object.__setattr__(self, "_lazy_plan", None)
            object.__setattr__(self, "_eager_plan", eager_plan)
            object.__setattr__(self, "_lock", threading.Lock())
            object.__setattr__(self, "_locked", True)
            return
        _check_allocation(
            int(sector.estimated_bytes), max_bytes, "lazy charge MVP plan"
        )
        lazy_plan = ChargeLazyMvpPlan(sector, term_count, operator, max_bytes)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "dimension", sector.dimension)
        object.__setattr__(self, "storage", storage)
        object.__setattr__(self, "_lazy_plan", lazy_plan)
        object.__setattr__(self, "_eager_plan", None)
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("ChargeRestrictedOperator is immutable")
        object.__setattr__(self, name, value)

    def apply(
        self,
        state: Sequence[complex],
        *,
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> np.ndarray[Any, Any]:
        """Apply the restricted operator to one sector-state vector.

        Args:
            state: Complex vector with shape ``(dimension,)`` in sector order.
            max_bytes: Best-effort bound for the output allocation.

        Returns:
            A new ``complex128`` vector with the same restricted dimension.

        Raises:
            ValueError: If ``state`` is not one-dimensional or has the wrong
                length.
        """
        plan = self._eager_plan or self._lazy_plan
        if plan is None:
            raise RuntimeError("charge restriction has no executable native plan")
        return plan.apply(state, max_bytes=max_bytes)

    def apply_into(
        self,
        input_state: np.ndarray[Any, Any],
        output_state: np.ndarray[Any, Any],
        *,
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> None:
        """Apply into strict caller-owned buffers using the retained strategy."""
        _validate_apply_into_buffers(input_state, output_state, self.dimension)
        plan = self._eager_plan or self._lazy_plan
        if plan is None:
            raise RuntimeError("charge restriction has no executable native plan")
        plan.apply_into(input_state, output_state, max_bytes=max_bytes)

    @property
    def estimated_bytes(self) -> int:
        """Return the current best-effort retained-byte estimate."""
        value = 0 if self._lazy_plan is None else self._lazy_plan.estimated_bytes
        if self._eager_plan is not None:
            value += self._eager_plan.estimated_bytes
        return value

    def mvp_plan(
        self,
        *,
        storage: ChargeStorage = "lazy",
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> Union[ChargeMvpPlan, ChargeLazyMvpPlan]:
        """Return the reusable MVP plan for this restricted operator.

        The returned plan is immutable and its storage estimate is checked
        against ``max_bytes`` before returning. Eager plans retain all
        transitions; lazy plans retain only the sector plan and term metadata.
        """
        _validate_max_bytes(max_bytes)
        storage = _validate_storage(storage)
        if storage == "eager":
            return self._ensure_eager(max_bytes)
        lazy = self._lazy_plan
        if lazy is None:
            lazy = ChargeLazyMvpPlan(
                self.sector, self.operator.term_count, self.operator, max_bytes
            )
            object.__setattr__(self, "_lazy_plan", lazy)
        _check_allocation(lazy.estimated_bytes, max_bytes, "charge MVP plan")
        return lazy

    def _ensure_eager(self, max_bytes: Optional[int]) -> ChargeMvpPlan:
        return self._ensure_eager_for_target(max_bytes, None)

    def _ensure_eager_for_target(
        self, max_bytes: Optional[int], target: Optional[str]
    ) -> ChargeMvpPlan:
        cached = self._eager_plan
        if cached is not None:
            if target is None:
                _check_allocation(cached.estimated_bytes, max_bytes, "charge MVP plan")
            else:
                _check_allocation(
                    _charge_materialization_bytes(
                        self.dimension, cast(int, cached.transition_count), target
                    ),
                    max_bytes,
                    f"charge {target} materialization",
                )
            return cached
        with self._lock:
            cached = self._eager_plan
            if cached is not None:
                if target is None:
                    _check_allocation(
                        cached.estimated_bytes, max_bytes, "charge MVP plan"
                    )
                else:
                    _check_allocation(
                        _charge_materialization_bytes(
                            self.dimension, cast(int, cached.transition_count), target
                        ),
                        max_bytes,
                        f"charge {target} materialization",
                    )
                return cached
            lazy = self._lazy_plan
            if lazy is None:
                lazy = ChargeLazyMvpPlan(
                    self.sector, self.operator.term_count, self.operator, max_bytes
                )
                object.__setattr__(self, "_lazy_plan", lazy)
            _check_allocation(lazy.estimated_bytes, max_bytes, "charge lazy MVP plan")
            enforced_max_bytes = _enforced_max_bytes(max_bytes)
            if enforced_max_bytes is None:
                remaining = None
            else:
                remaining = enforced_max_bytes - lazy.estimated_bytes
            target_floor = (
                0
                if target is None
                else _charge_materialization_bytes(self.dimension, 0, target)
            )
            if remaining is not None:
                _check_allocation(
                    target_floor,
                    remaining,
                    (
                        f"charge {target} materialization preflight"
                        if target is not None
                        else "charge eager MVP plan"
                    ),
                )
                construction_budget = remaining - target_floor
            else:
                construction_budget = None
            native = lazy._native_execution.compile_eager(
                _effective_max_bytes(construction_budget)
            )
            target_bytes = (
                0
                if target is None
                else _charge_materialization_bytes(
                    self.dimension, native.transition_count, target
                )
            )
            _check_allocation(
                native.estimated_bytes + target_bytes,
                remaining,
                "charge eager cache and materialization",
            )
            cached = ChargeMvpPlan(
                self.sector.dimension,
                lazy.term_count,
                native_plan=native,
                execution_family=lazy.execution_family,
            )
            object.__setattr__(self, "_eager_plan", cached)
            return cached

    def dense(
        self, *, max_bytes: Optional[int] = DEFAULT_MAX_BYTES
    ) -> np.ndarray[Any, Any]:
        """Materialize the restricted operator as a bounded dense matrix.

        The matrix has shape ``(dimension, dimension)`` and follows sector
        ordering. Use :meth:`mvp_plan` or :meth:`apply` when dense materialization
        is not required.
        """
        _validate_max_bytes(max_bytes)
        plan = self._ensure_eager_for_target(max_bytes, "dense")
        values = plan._native_plan.dense(_effective_max_bytes(max_bytes))
        return cast(
            np.ndarray[Any, Any],
            np.asarray(values, dtype=np.complex128).reshape(
                (self.dimension, self.dimension)
            ),
        )

    def coo(self, *, max_bytes: Optional[int] = DEFAULT_MAX_BYTES) -> COOMatrix:
        """Materialize deterministic duplicate-aggregated COO arrays.

        The returned :class:`COOMatrix` uses restricted-sector row and column
        indices and can be converted to SciPy with ``to_scipy()``.
        """
        _validate_max_bytes(max_bytes)
        plan = self._ensure_eager_for_target(max_bytes, "coo")
        rows, columns, coefficients = _read_coo_arrays(plan._execution, max_bytes)
        return COOMatrix(
            rows,
            columns,
            coefficients,
            (self.dimension, self.dimension),
        )

    def csr(self, *, max_bytes: Optional[int] = DEFAULT_MAX_BYTES) -> CSRMatrix:
        """Materialize deterministic CSR arrays in sector ordering.

        ``indptr``, ``indices`` and ``data`` are returned in the public
        :class:`CSRMatrix` container. The operation allocates only the CSR
        arrays and is guarded by ``max_bytes``.
        """
        _validate_max_bytes(max_bytes)
        plan = self._ensure_eager_for_target(max_bytes, "csr")
        indptr, columns, coefficients = _read_csr_arrays(plan._execution, max_bytes)
        return CSRMatrix(
            indptr,
            columns,
            coefficients,
            (self.dimension, self.dimension),
        )

    def compile(
        self,
        target: str,
        *,
        storage: ChargeStorage = "lazy",
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
    ) -> Union[
        np.ndarray[Any, Any],
        COOMatrix,
        CSRMatrix,
        ChargeMvpPlan,
        ChargeLazyMvpPlan,
    ]:
        """Compile one supported restricted-operator target.

        Restricted operators support dense/COO/CSR materialization and native
        MVP plans. Backend MVP is intentionally unavailable for this family.
        """
        if target == "dense":
            return self.dense(max_bytes=max_bytes)
        if target == "coo":
            return self.coo(max_bytes=max_bytes)
        if target == "csr":
            return self.csr(max_bytes=max_bytes)
        if target == "native_mvp":
            return self.mvp_plan(storage=storage, max_bytes=max_bytes)
        raise ValueError("target must be one of 'dense', 'coo', 'csr', or 'native_mvp'")


def analyze_charge(
    operator: Union[_StructuredOperator, PauliOperator],
    charge: AdditiveCharge,
    *,
    max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
) -> AdditiveSymmetryAnalysis:
    """Analyze exact additive-charge conservation through a native commutator.

    The charge must use the same operator-space layout as ``operator``. For a
    structured fermion, boson, or hybrid operator, the charge is evaluated in
    its occupation basis. For a ``PauliOperator``, the charge must be a pure
    qubit-space charge with matching width. This method checks ``[operator,
    Q] = 0``; it does not search for Pauli ``Z2`` symmetries or interpret a
    modular occupation parity as an additive charge.
    """
    if not isinstance(charge, AdditiveCharge):
        raise TypeError("charge must be an AdditiveCharge")
    _validate_max_bytes(max_bytes)
    if isinstance(operator, PauliOperator):
        if charge.space != OperatorSpace(qubits=operator.nqubits):
            raise ValueError("operator and charge layouts are incompatible")
        handle = operator._native_handle
        if handle is None:
            raise RuntimeError("Pauli charge analysis requires a native handle")
        conserved, term_count = _native.pauli_analyze_charge_handle(
            handle,
            tuple(
                (float(level_zero), float(level_one))
                for level_zero, level_one in charge.qubit_levels
            ),
            _effective_max_bytes(max_bytes),
        )
        return AdditiveSymmetryAnalysis(
            charge,
            bool(conserved),
            int(term_count),
            method="native_float_selection_rules",
        )
    native_handle = operator._native_handle
    if native_handle is None:
        raise RuntimeError("structured charge analysis requires a native handle")
    if isinstance(
        native_handle,
        (_native.NativeFermionOperatorHandle, _native.NativeBosonOperatorHandle),
    ):
        native_handle = native_handle.to_hybrid()
    if not isinstance(native_handle, _native.NativeHybridOperatorHandle):
        raise RuntimeError("structured charge analysis received an invalid handle")
    is_conserved, commutator_term_count = native_handle.analyze_charge(
        tuple(float(value) for value in charge.fermion_weights),
        tuple(float(value) for value in charge.boson_weights),
        tuple(
            (float(level_zero), float(level_one))
            for level_zero, level_one in charge.qubit_levels
        ),
        tuple(float(value) for value in charge.qudit_weights),
        _effective_max_bytes(max_bytes),
    )
    return AdditiveSymmetryAnalysis(
        charge,
        is_conserved,
        commutator_term_count,
        method="native_float_selection_rules",
    )


def restrict_charge(
    operator: Union[_StructuredOperator, PauliOperator],
    sector: ChargeSector,
    *,
    storage: ChargeStorage = "lazy",
    max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
) -> ChargeRestrictedOperator:
    """Validate exact conservation and build an occupation-space MVP plan.

    ``storage="lazy"`` is the compact default. ``storage="eager"`` is an
    explicit prewarm request; dense and sparse materialization also populate
    the eager transition cache on demand. The source operator must commute
    with every ``AdditiveCharge`` in ``sector.constraints``. This restriction
    keeps only basis states satisfying those charge values; it is distinct
    from Pauli Clifford ``Z2`` tapering, which changes the Pauli basis and
    removes qubits.
    """
    if not isinstance(sector, ChargeSector):
        raise TypeError("sector must be a ChargeSector")
    return ChargeRestrictedOperator(
        operator, sector, storage=storage, max_bytes=max_bytes
    )
