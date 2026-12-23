#!/usr/bin/env sage -python

r"""Gilmer genus obstructions for the supported Casson--Gordon family.

Theorem 2.9 of Marchwicka--Politarczyk [MP23]_, following Gilmer and
Florens--Gilmer, says that if a knot ``K`` bounds a locally flat surface of
genus ``g`` in the four-ball, its double-cover linking form splits as
``beta_1 + beta_2`` so that ``beta_1`` has a presentation of rank ``2*g`` and
``beta_2`` is metabolic.  On a metabolizer of ``beta_2`` one must have

.. math::

    |sigma(K, chi_x) + sigma_K| <= eta(K, chi_x) + 4g + 1.

For the GA-knots handled by :mod:`gaknot.invariants.casson_gordon`, every
connected-sum component contributes ``Z/qZ`` with prime ``q`` to the first
homology of the double branched cover.  Its linking form is diagonal, with
coefficient ``-sign/q`` in the distinguished generator.  This makes the
paper's computer-assisted argument both exact and reusable:

* split the form into prime-primary vector spaces;
* enumerate one canonical representative of every nonzero isotropic line;
* for each representative find a nonzero scalar multiple violating Gilmer's
  inequality;
* use a primary part requiring more than ``2*g`` generators to force a
  nonzero element in the hypothetical metabolizer.

The result is a *sufficient obstruction*.  Failure to find the required
violations is reported as ``inconclusive`` and is not evidence that a genus
``g`` surface exists.  Structured result objects retain the first unresolved
isotropic line or a sample successful witness, along with exact counts and
invariant values.
"""

from dataclasses import dataclass
from itertools import product
from math import gcd as integer_gcd
import os

from sage.all import GF, Integer, QQ, is_prime, matrix

from gaknot.core.gaknot import GeneralizedAlgebraicKnot
from gaknot.invariants.casson_gordon import casson_gordon_invariant


def _is_integer(value):
    """Return whether ``value`` is an integer but not a Python boolean."""
    return not isinstance(value, bool) and isinstance(value, (int, Integer))


class _GilmerComputationLog:
    r"""Optional deterministic text sink for a primary-isotropic search.

    The class deliberately avoids Python's process-global ``logging`` state.
    A notebook or library caller receives one self-contained UTF-8 file, and
    calls that do not request a path execute the same search through a no-op
    sink.  Lines are written as the search proceeds, so theorem-sized logs do
    not have to be retained in memory.  Within each primary block, the search
    logs every isotropic line examined up to and including the first
    unresolved line.

    In the terminology of Marchwicka--Politarczyk, the computer calculation
    enumerates projective isotropic elements, not metabolizers.  A
    hypothetical nonzero primary metabolizer must contain one of those lines,
    which is why checking all lines suffices.  The log states this distinction
    explicitly instead of perpetuating the legacy program's informal use of
    the word ``metabolizer`` for an isotropic vector.
    """

    def __init__(self, path, mode):
        if not isinstance(mode, str) or mode not in {"w", "a"}:
            raise ValueError("log_mode must be either 'w' or 'a'.")
        if path is None:
            normalized_path = None
        else:
            if not isinstance(path, (str, os.PathLike)):
                raise TypeError("log_path must be a string or path-like object.")
            normalized_path = os.fspath(path)
            if not isinstance(normalized_path, str):
                raise TypeError("log_path must resolve to a text path.")
            if not normalized_path.strip():
                raise ValueError("log_path must not be empty.")

        self.path = normalized_path
        self.mode = mode
        self._stream = None

    @property
    def enabled(self):
        """Return whether this sink writes to a file."""

        return self.path is not None

    def __enter__(self):
        if self.enabled:
            self._stream = open(
                self.path,
                self.mode,
                encoding="utf-8",
                newline="\n",
            )
        return self

    def __exit__(self, exception_type, exception, traceback):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        return False

    def write(self, line=""):
        """Write one already formatted line when logging is enabled."""

        if self._stream is not None:
            self._stream.write(f"{line}\n")


class PrimeDiagonalLinkingForm:
    r"""A diagonal linking form on a sum of prime-order cyclic groups.

    ``orders[i]`` is the prime order of coordinate ``i`` and
    ``coefficients[i]`` is the numerator of its self-pairing.  Thus

    .. math::

        lambda(x,y) = sum_i coefficients[i] x_i y_i / orders[i]
                       \quad\text{in } Q/Z.

    Coefficients must be units modulo their corresponding prime.  The class is
    intentionally restricted to this domain: it is exactly the linking-form
    structure supplied by :mod:`gaknot.invariants.casson_gordon`, and it permits
    metabolizer checks by finite-field linear algebra rather than subgroup
    enumeration.

    Args:
        orders: The prime order of each coordinate.
        coefficients: The self-pairing numerators, units modulo the orders.

    Raises:
        TypeError: If an argument is not a list or tuple, or an entry is not
            an integer.
        ValueError: If the form is empty, the lengths differ, an order is
            not prime, or a coefficient is not a unit.

    Examples:
        The form ``lambda ⊕ -lambda`` of ``K # -K`` for the ``(2,5)``-cable
        ``K`` of the trefoil, with its diagonal metabolizer::

            sage: from gaknot import GeneralizedAlgebraicKnot, PrimeDiagonalLinkingForm
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: form = PrimeDiagonalLinkingForm.from_knot(K - K)
            sage: form
            PrimeDiagonalLinkingForm(orders=(5, 5), coefficients=(-1, 1))
            sage: form.pairing((1, 0), (1, 0)), form.is_isotropic((1, 1))
            (4/5, True)
            sage: form.is_metabolizer([(1, 1)]), form.is_metabolizer([(1, 0)])
            (True, False)
            sage: list(form.projective_isotropic_elements(5))
            [(1, 1), (1, 4)]
    """

    def __init__(self, orders, coefficients):
        """Validate and store an immutable diagonal presentation."""
        if not isinstance(orders, (list, tuple)):
            raise TypeError("Linking-form orders must be a list or tuple.")
        if not isinstance(coefficients, (list, tuple)):
            raise TypeError(
                "Linking-form coefficients must be a list or tuple."
            )
        if len(orders) == 0:
            raise ValueError("A linking form must contain at least one coordinate.")
        if len(orders) != len(coefficients):
            raise ValueError(
                "Linking-form orders and coefficients must have equal length."
            )

        normalized_orders = []
        normalized_coefficients = []

        for index, (order, coefficient) in enumerate(zip(orders, coefficients)):
            if not _is_integer(order):
                raise TypeError(f"Order at index {index} must be an integer.")
            if not is_prime(order):
                raise ValueError(
                    f"Order at index {index} must be prime; got {order}."
                )
            if not _is_integer(coefficient):
                raise TypeError(
                    f"Coefficient at index {index} must be an integer."
                )
            if integer_gcd(int(coefficient), int(order)) != 1:
                raise ValueError(
                    f"Coefficient {coefficient} at index {index} is not a "
                    f"unit modulo {order}."
                )

            normalized_orders.append(Integer(order))
            # Retain the signed representative because +/-1 records the knot
            # orientation transparently, even though arithmetic is modulo q.
            normalized_coefficients.append(Integer(coefficient))

        self._orders = tuple(normalized_orders)
        self._coefficients = tuple(normalized_coefficients)

    @classmethod
    def from_knot(cls, knot):
        r"""Construct the double-cover linking form of a supported GA-knot.

        A positive ``(2,q)``-cable has distinguished self-pairing ``-1/q``;
        taking the concordance inverse reverses that sign.  Calling the public
        Casson--Gordon function with the zero character validates every
        component and supplies its prime ``q`` without duplicating
        ``casson_gordon``'s cabling-domain rules.

        Args:
            knot: A GA-knot supported by
                :func:`~gaknot.invariants.casson_gordon.casson_gordon_invariant`.

        Returns:
            PrimeDiagonalLinkingForm: One coordinate per summand, of order
            ``q`` and self-pairing ``-sign/q``.

        Raises:
            TypeError: If ``knot`` is not a GA-knot.
            ValueError: If a summand lies outside the supported domain.
        """
        if not isinstance(knot, GeneralizedAlgebraicKnot):
            raise TypeError(
                "Expected a GeneralizedAlgebraicKnot object, "
                f"got {type(knot)}."
            )

        zero_result = casson_gordon_invariant(knot, [0] * len(knot))
        orders = [summand.q for summand in zero_result.summands]
        coefficients = [-sign for sign, _ in knot.description]
        return cls(orders, coefficients)

    @property
    def orders(self):
        """Return the immutable tuple of cyclic coordinate orders."""
        return self._orders

    @property
    def coefficients(self):
        """Return the immutable tuple of diagonal numerators."""
        return self._coefficients

    @property
    def rank(self):
        """Return the number of diagonal cyclic coordinates."""
        return len(self._orders)

    @property
    def primary_primes(self):
        """Return the occurring primes in increasing order."""
        return tuple(sorted(set(self._orders)))

    def __repr__(self):
        """Return the complete diagonal data needed to recreate the form."""
        return (
            "PrimeDiagonalLinkingForm("
            f"orders={self._orders!r}, coefficients={self._coefficients!r})"
        )

    def __eq__(self, other):
        """Compare stored primary orders and diagonal coefficients."""
        if not isinstance(other, PrimeDiagonalLinkingForm):
            return NotImplemented
        return (
            self._orders == other._orders
            and self._coefficients == other._coefficients
        )

    def __hash__(self):
        """Return a hash consistent with ``__eq__``."""
        return hash((self._orders, self._coefficients))

    def primary_indices(self, prime):
        """Return the coordinate indices belonging to one prime order.

        Raises:
            TypeError: If ``prime`` is not an integer.
            ValueError: If ``prime`` is not prime.

        Args:
            prime: A prime.

        Returns:
            tuple: The indices ``i`` with ``orders[i] == prime``.
        """
        if not _is_integer(prime):
            raise TypeError("The primary order must be an integer.")
        prime = Integer(prime)
        if not is_prime(prime):
            raise ValueError(f"Primary order {prime} must be prime.")
        return tuple(
            index for index, order in enumerate(self._orders)
            if order == prime
        )

    def _normalize_element(self, element):
        """Validate and reduce one coordinate vector modulo its orders."""
        if not isinstance(element, (list, tuple)):
            raise TypeError("A linking-form element must be a list or tuple.")
        if len(element) != self.rank:
            raise ValueError(
                f"Expected {self.rank} element coordinates, "
                f"but received {len(element)}."
            )

        normalized = []
        for index, (coordinate, order) in enumerate(zip(element, self._orders)):
            if not _is_integer(coordinate):
                raise TypeError(
                    f"Element coordinate at index {index} must be an integer."
                )
            normalized.append(Integer(coordinate) % order)
        return tuple(normalized)

    def pairing(self, left, right):
        r"""Return ``lambda(left,right)`` in the representative interval ``[0,1)``.

        Args:
            left: A coordinate vector of length :attr:`rank`.
            right: A coordinate vector of length :attr:`rank`.

        Returns:
            The value as an exact rational.
        """
        left = self._normalize_element(left)
        right = self._normalize_element(right)

        value = sum(
            (
                QQ(coefficient * x_value * y_value) / order
                for coefficient, order, x_value, y_value in zip(
                    self._coefficients,
                    self._orders,
                    left,
                    right,
                )
            ),
            QQ(0),
        )
        return value - value.floor()

    def is_isotropic(self, element):
        """Return whether ``lambda(element,element)`` is zero in ``Q/Z``.

        Args:
            element: A coordinate vector of length :attr:`rank`.

        Returns:
            bool: Whether ``element`` is isotropic.
        """
        return self.pairing(element, element) == 0

    def is_metabolizer(self, generators):
        r"""Return whether the supplied vectors generate a metabolizer.

        On the ``p``-primary part, a metabolizer is a totally isotropic
        subspace of dimension half the ambient dimension.  Generator vectors
        may simultaneously have coordinates in several primary parts; their
        projections are checked independently, exactly as in the primary
        decomposition of a finite linking form.

        Args:
            generators: Coordinate vectors of length :attr:`rank`.

        Returns:
            bool: Whether they generate a metabolizer.
        """
        if not isinstance(generators, (list, tuple)):
            raise TypeError("Metabolizer generators must be a list or tuple.")

        normalized_generators = [
            self._normalize_element(generator) for generator in generators
        ]

        for prime in self.primary_primes:
            indices = self.primary_indices(prime)
            dimension = len(indices)
            field = GF(prime)
            rows = [
                [generator[index] for index in indices]
                for generator in normalized_generators
            ]
            generator_matrix = matrix(field, rows) if rows else matrix(
                field,
                0,
                dimension,
            )

            # A half-dimensional subspace is necessary for M=M^perp in a
            # nonsingular form.  This also rejects odd-dimensional blocks.
            if 2 * generator_matrix.rank() != dimension:
                return False

            diagonal = matrix.diagonal(
                field,
                [self._coefficients[index] for index in indices],
            )
            gram_matrix = (
                generator_matrix
                * diagonal
                * generator_matrix.transpose()
            )
            if not gram_matrix.is_zero():
                return False

        return True

    def projective_isotropic_elements(self, prime):
        r"""Yield one canonical representative of each isotropic line.

        A nonzero vector over ``F_p`` has a unique scalar multiple whose first
        nonzero coordinate is one.  Enumerating only those representatives
        removes the ``p-1`` redundant nonzero multiples while preserving the
        property tested by the genus obstruction.

        Returned vectors have the full coordinate length of this form and are
        zero outside the selected primary part.

        Args:
            prime: A prime occurring in :attr:`orders`.

        Yields:
            tuple: One normalized isotropic vector per line.
        """
        indices = self.primary_indices(prime)
        if not indices:
            raise ValueError(f"Prime {prime} does not occur in this linking form.")

        return self._iter_projective_isotropic_elements(Integer(prime), indices)

    def _iter_projective_isotropic_elements(self, prime, indices):
        local_dimension = len(indices)
        prime_as_int = int(prime)

        for pivot in range(local_dimension):
            tail_length = local_dimension - pivot - 1
            for tail in product(range(prime_as_int), repeat=tail_length):
                local_vector = (0,) * pivot + (1,) + tail
                local_self_pairing = sum(
                    self._coefficients[global_index]
                    * local_vector[local_index]
                    * local_vector[local_index]
                    for local_index, global_index in enumerate(indices)
                )
                if local_self_pairing % prime != 0:
                    continue

                full_vector = [Integer(0)] * self.rank
                for local_index, global_index in enumerate(indices):
                    full_vector[global_index] = Integer(
                        local_vector[local_index]
                    )
                yield tuple(full_vector)


@dataclass(frozen=True)
class GilmerViolationWitness:
    """One multiple of an isotropic element violating Gilmer's inequality.

    Attributes:
        prime: The prime of the primary part.
        isotropic_element: The normalized isotropic vector.
        multiple: The scalar multiple that violates the inequality.
        character_parameters: The resulting parameter on each summand.
        sigma: The Casson--Gordon signature.
        eta: The Casson--Gordon nullity.
        classical_signature: The knot signature ``sigma_K``.
        left_hand_side: ``|sigma + sigma_K|``.
        bound: ``eta + 4*g + 1``.

    Examples:
        See :func:`gilmer_genus_obstruction`.
    """

    prime: object
    isotropic_element: tuple
    multiple: object
    character_parameters: tuple
    sigma: object
    eta: object
    classical_signature: object
    left_hand_side: object
    bound: object


@dataclass(frozen=True)
class PrimaryGenusCheck:
    """Search summary for one prime-primary part of the linking form.

    Attributes:
        prime: The prime of the primary part.
        component_indices: The summands of order ``prime``.
        generator_count: The rank of the primary part.
        eligible: Whether the rank exceeds ``2 * genus``; smaller parts are
            not searched.
        projective_vectors_in_search_space: The number of lines searched.
        isotropic_lines_examined: The isotropic lines actually tested.
        violating_lines: How many of them violate the inequality.
        certified: Whether every isotropic line violates it.
        sample_witness: A :class:`GilmerViolationWitness`, or ``None``.
        unresolved_isotropic_element: The first line without a violation,
            or ``None``.
    """

    prime: object
    component_indices: tuple
    generator_count: int
    eligible: bool
    projective_vectors_in_search_space: int
    isotropic_lines_examined: int
    violating_lines: int
    certified: bool
    sample_witness: object = None
    unresolved_isotropic_element: object = None


@dataclass(frozen=True)
class GenusObstructionResult:
    r"""Auditable result of the supported Gilmer genus search.

    ``certified=True`` proves that the topological four-genus is greater than
    ``tested_genus``.  ``certified=False`` means only that this sufficient
    search did not prove that lower bound.

    Attributes:
        tested_genus: The genus ``g`` whose existence was tested.
        classical_signature: The knot signature ``sigma_K``.
        linking_form: The :class:`PrimeDiagonalLinkingForm` searched.
        primary_checks: One :class:`PrimaryGenusCheck` per prime.
        certified: Whether ``g_4^top > tested_genus`` is proved.

    Examples:
        See :func:`gilmer_genus_obstruction`.
    """

    tested_genus: object
    classical_signature: object
    linking_form: PrimeDiagonalLinkingForm
    primary_checks: tuple
    certified: bool

    @property
    def lower_bound(self):
        """Return the certified integral lower bound, or ``None``."""
        if not self.certified:
            return None
        return self.tested_genus + 1

    @property
    def successful_primes(self):
        """Return primary orders that individually certify the obstruction."""
        return tuple(
            check.prime for check in self.primary_checks if check.certified
        )


def _scaled_component_signature_tables(
    knot,
    prime,
    component_indices,
    computation_log,
):
    r"""Precompute and optionally log ``prime*sigma`` lookup tables.

    The optimized inner loop uses integral values ``prime*sigma``.  Recording
    the complete tables makes the exact Casson--Gordon input to every later
    sum independently auditable without expanding the same cable formula for
    every isotropic line.
    """
    tables = {}
    from gaknot.invariants.LT_signature import LT_signature_iterated_torus_knot
    from gaknot.invariants.signature import SignatureFunction

    prime_as_int = int(prime)
    knot_desc = knot.description

    computation_log.write("SIGNATURE_LOOKUP_TABLES_BEGIN")
    for component_index in component_indices:
        sign, cable_desc = knot_desc[component_index]
        companion_lt = (
            LT_signature_iterated_torus_knot(cable_desc[:-1])
            if len(cable_desc) > 1
            else SignatureFunction()
        )
        sigmas = [QQ(0)] * prime_as_int
        for parameter in range(1, prime_as_int // 2 + 1):
            pattern_sig = -prime + QQ(2 * parameter * (prime - parameter)) / prime
            companion_sig = companion_lt(QQ(parameter) / prime)
            sigma = sign * (pattern_sig + 2 * companion_sig)
            sigmas[parameter] = sigma
            sigmas[prime_as_int - parameter] = sigma

        table = []
        for parameter, sigma in enumerate(sigmas):
            scaled_sigma = sigma * prime
            if not scaled_sigma.is_integer():
                raise ArithmeticError(
                    "Casson--Gordon signature did not have the expected "
                    f"denominator {prime}."
                )
            table.append(int(scaled_sigma))
            computation_log.write(
                "  TABLE_ENTRY "
                f"component={component_index} "
                f"parameter={parameter} "
                f"sigma={sigma} "
                f"scaled_sigma={int(scaled_sigma)}"
            )
        tables[component_index] = tuple(table)
    computation_log.write("SIGNATURE_LOOKUP_TABLES_END")

    return tables


def _character_parameters_for_multiple(
    linking_form,
    component_indices,
    isotropic_element,
    prime,
    multiple,
):
    r"""Convert a homology element into parameters of ``chi_x``.

    In the distinguished diagonal basis, evaluation on generator ``i`` is
    ``coefficient_i*x_i/q``.  Components outside the selected primary part
    remain trivial.
    """
    parameters = [Integer(0)] * linking_form.rank
    for index in component_indices:
        parameters[index] = Integer(
            linking_form.coefficients[index]
            * multiple
            * isotropic_element[index]
        ) % prime
    return tuple(parameters)


def _check_primary_part(
    knot,
    linking_form,
    prime,
    genus,
    classical_signature,
    computation_log,
):
    r"""Run and optionally log the projective isotropic-line search."""
    component_indices = linking_form.primary_indices(prime)
    generator_count = len(component_indices)
    eligible = generator_count > 2 * genus

    computation_log.write()
    computation_log.write(f"PRIMARY_PART_BEGIN prime={int(prime)}")
    computation_log.write(f"component_indices={component_indices}")
    computation_log.write(f"generator_count={generator_count}")
    computation_log.write(
        f"eligibility_test={generator_count} > 2*{int(genus)}"
    )
    computation_log.write(f"eligible={eligible}")

    if not eligible:
        computation_log.write(
            "PRIMARY_PART_RESULT certified=False reason=rank_ineligible"
        )
        computation_log.write(f"PRIMARY_PART_END prime={int(prime)}")
        return PrimaryGenusCheck(
            prime=prime,
            component_indices=component_indices,
            generator_count=generator_count,
            eligible=False,
            projective_vectors_in_search_space=0,
            isotropic_lines_examined=0,
            violating_lines=0,
            certified=False,
        )

    signature_tables = _scaled_component_signature_tables(
        knot,
        prime,
        component_indices,
        computation_log,
    )
    isotropic_lines_examined = 0
    violating_lines = 0
    sample_witness = None
    prime_as_int = int(prime)

    # The generator yields isotropic canonical vectors only.  Count the number
    # of all projective vectors separately from the closed formula so the
    # summary makes the optimization visible without enumerating nonisotropic
    # vectors a second time.
    projective_vectors_in_search_space = sum(
        prime_as_int ** exponent for exponent in range(generator_count)
    )
    computation_log.write(
        "projective_vectors_in_search_space="
        f"{projective_vectors_in_search_space}"
    )
    computation_log.write(
        "MULTIPLIER_NOTE Only k=1,...,(p-1)/2 are evaluated because "
        "k and p-k simultaneously conjugate all character values and give "
        "the same Casson--Gordon signature."
    )
    computation_log.write("ISOTROPIC_LINE_SEARCH_BEGIN")

    for isotropic_element in linking_form.projective_isotropic_elements(prime):
        isotropic_lines_examined += 1
        nonzero_count = sum(
            1 for index in component_indices
            if isotropic_element[index] != 0
        )
        # Individual prime-order cable nullities vanish.  Connecting r
        # nontrivial restrictions adds r-1, as in CassonGordonInvariant.eta.
        eta = Integer(max(nonzero_count - 1, 0))
        bound = eta + 4 * genus + 1
        scaled_bound = prime_as_int * int(bound)
        line_witness = None

        if computation_log.enabled:
            self_pairing = linking_form.pairing(
                isotropic_element,
                isotropic_element,
            )
            computation_log.write(
                "ISOTROPIC_LINE_BEGIN "
                f"index={isotropic_lines_examined} "
                f"canonical_element={isotropic_element} "
                f"self_pairing={self_pairing}"
            )
            computation_log.write(
                f"  nonzero_primary_coordinates={nonzero_count} "
                f"eta={eta} gilmer_bound={bound} "
                f"scaled_bound={scaled_bound}"
            )

        # Multipliers k and p-k negate every character parameter.  The
        # Casson--Gordon formula is unchanged by this simultaneous conjugation,
        # so one representative from each pair suffices.
        for multiple in range(1, prime_as_int // 2 + 1):
            character_parameters = _character_parameters_for_multiple(
                linking_form,
                component_indices,
                isotropic_element,
                prime,
                multiple,
            )
            scaled_sigma = sum(
                signature_tables[index][int(character_parameters[index])]
                for index in component_indices
            )
            scaled_left_hand_side = abs(
                scaled_sigma + prime_as_int * int(classical_signature)
            )
            violates = scaled_left_hand_side > scaled_bound

            # Formatting a complete audit line is intentionally conditional.
            # With no log requested, preserve the optimized search's original
            # cost and construct exact rationals only for an actual witness.
            if computation_log.enabled:
                scaled_component_contributions = tuple(
                    (
                        index,
                        signature_tables[index][
                            int(character_parameters[index])
                        ],
                    )
                    for index in component_indices
                )
                sigma = QQ(scaled_sigma) / prime
                left_hand_side = QQ(scaled_left_hand_side) / prime
                computation_log.write(
                    "  MULTIPLE "
                    f"k={multiple} "
                    f"character_parameters={character_parameters} "
                    "scaled_component_sigmas="
                    f"{scaled_component_contributions} "
                    f"scaled_sigma={scaled_sigma} "
                    f"sigma={sigma} "
                    f"eta={eta} "
                    f"left_hand_side={left_hand_side} "
                    f"bound={bound} "
                    f"violates={violates}"
                )

            if violates:
                if not computation_log.enabled:
                    sigma = QQ(scaled_sigma) / prime
                    left_hand_side = QQ(scaled_left_hand_side) / prime
                line_witness = GilmerViolationWitness(
                    prime=prime,
                    isotropic_element=isotropic_element,
                    multiple=Integer(multiple),
                    character_parameters=character_parameters,
                    sigma=sigma,
                    eta=eta,
                    classical_signature=classical_signature,
                    left_hand_side=left_hand_side,
                    bound=bound,
                )
                break

        if line_witness is None:
            computation_log.write(
                "ISOTROPIC_LINE_RESULT violation_found=False"
            )
            computation_log.write("ISOTROPIC_LINE_END")
            computation_log.write("ISOTROPIC_LINE_SEARCH_END")
            computation_log.write(
                "PRIMARY_PART_RESULT certified=False "
                "reason=unresolved_isotropic_line "
                f"isotropic_lines_examined={isotropic_lines_examined} "
                f"violating_lines={violating_lines} "
                f"unresolved_element={isotropic_element}"
            )
            computation_log.write(f"PRIMARY_PART_END prime={int(prime)}")
            return PrimaryGenusCheck(
                prime=prime,
                component_indices=component_indices,
                generator_count=generator_count,
                eligible=True,
                projective_vectors_in_search_space=(
                    projective_vectors_in_search_space
                ),
                isotropic_lines_examined=isotropic_lines_examined,
                violating_lines=violating_lines,
                certified=False,
                sample_witness=sample_witness,
                unresolved_isotropic_element=isotropic_element,
            )

        violating_lines += 1
        computation_log.write(
            "ISOTROPIC_LINE_RESULT violation_found=True "
            f"witness_multiple={int(line_witness.multiple)} "
            f"witness_sigma={line_witness.sigma} "
            f"witness_left_hand_side={line_witness.left_hand_side} "
            f"witness_bound={line_witness.bound}"
        )
        computation_log.write("ISOTROPIC_LINE_END")
        if sample_witness is None:
            sample_witness = line_witness

    # An eligible anisotropic block also certifies the obstruction: a nonzero
    # metabolic primary summand would supply a nonzero isotropic metabolizer
    # element, but none exists.
    computation_log.write("ISOTROPIC_LINE_SEARCH_END")
    computation_log.write(
        "PRIMARY_PART_RESULT certified=True "
        f"isotropic_lines_examined={isotropic_lines_examined} "
        f"violating_lines={violating_lines}"
    )
    computation_log.write(f"PRIMARY_PART_END prime={int(prime)}")
    return PrimaryGenusCheck(
        prime=prime,
        component_indices=component_indices,
        generator_count=generator_count,
        eligible=True,
        projective_vectors_in_search_space=projective_vectors_in_search_space,
        isotropic_lines_examined=isotropic_lines_examined,
        violating_lines=violating_lines,
        certified=True,
        sample_witness=sample_witness,
    )


def gilmer_genus_obstruction(
    knot,
    genus,
    *,
    log_path=None,
    log_mode="w",
):
    r"""Try to certify ``g_4^top(knot) > genus`` using Gilmer's bound.

    The search is complete for the sufficient primary-isotropic criterion used
    in the Marchwicka--Politarczyk genus-two example.  It is intentionally not
    advertised as a decision procedure for four-genus.

    Args:
        knot: A GA-knot supported by ``casson_gordon_invariant``.
        genus: A nonnegative integer genus whose existence is to be obstructed.
        log_path: Optional string or path-like destination for a deterministic
            UTF-8 audit log.  When supplied, the log records the linking form,
            signature lookup tables, every canonical isotropic line examined up
            to and including the first unresolved line, every scalar multiple
            tested before stopping on that line, all character parameters and
            exact inequality values, and the per-primary and global conclusions.
        log_mode: ``"w"`` replaces the destination and ``"a"`` appends a new
            complete run.  It is validated even when logging is disabled.

    Returns:
        A ``GenusObstructionResult``.  Its ``certified`` flag is true exactly
        when at least one eligible primary part proves the requested strict
        lower bound.

    Logging terminology:
        The paper's Algorithm 1 and this implementation enumerate nonzero
        isotropic elements modulo scalar multiplication.  They do not
        enumerate all metabolizer subspaces.  This is sufficient because any
        nonzero primary metabolizer contains one of the logged isotropic
        lines.  The log begins with this explanation so that its entries are
        not mistaken for a list of metabolizers, as happened informally in
        the legacy implementation.

    Examples:
        ``K # -T(2,5)`` for the ``(2,5)``-cable ``K`` of the trefoil has
        signature zero, but both isotropic lines violate Gilmer's inequality
        for ``g = 0``::

            sage: from gaknot import GeneralizedAlgebraicKnot, gilmer_genus_obstruction
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: result = gilmer_genus_obstruction(K - GeneralizedAlgebraicKnot.torus_knot(2, 5), 0)
            sage: result.certified, result.lower_bound, result.successful_primes
            (True, 1, (5,))
            sage: check = result.primary_checks[0]
            sage: check.isotropic_lines_examined, check.violating_lines
            (2, 2)
            sage: check.sample_witness
            GilmerViolationWitness(prime=5, isotropic_element=(1, 1), multiple=1, character_parameters=(4, 1), sigma=-4, eta=1, classical_signature=0, left_hand_side=4, bound=2)

        For ``K # -K`` the search is inconclusive, as it must be for a slice
        knot::

            sage: result = gilmer_genus_obstruction(K - K, 0)
            sage: result.certified, result.lower_bound
            (False, None)
    """
    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError(
            "Expected a GeneralizedAlgebraicKnot object, "
            f"got {type(knot)}."
        )
    if not _is_integer(genus):
        raise TypeError("The tested genus must be an integer.")
    if genus < 0:
        raise ValueError("The tested genus must be nonnegative.")
    genus = Integer(genus)

    computation_log = _GilmerComputationLog(log_path, log_mode)
    linking_form = PrimeDiagonalLinkingForm.from_knot(knot)
    classical_signature = Integer(knot.signature()(QQ(1) / 2))

    with computation_log:
        computation_log.write(
            "GAKNOT GILMER GENUS-OBSTRUCTION COMPUTATION LOG"
        )
        computation_log.write(
            "Reference: Marchwicka--Politarczyk, Theorem 2.9, "
            "Lemma 3.1, and Algorithm 1."
        )
        computation_log.write(f"knot={knot}")
        computation_log.write(f"knot_description={knot.description}")
        computation_log.write(f"tested_genus={int(genus)}")
        computation_log.write(f"classical_signature={classical_signature}")
        computation_log.write(
            f"linking_form_orders={linking_form.orders}"
        )
        computation_log.write(
            f"linking_form_coefficients={linking_form.coefficients}"
        )
        computation_log.write(
            f"primary_primes={linking_form.primary_primes}"
        )
        computation_log.write()
        computation_log.write("METABOLIZER_INTERPRETATION")
        computation_log.write(
            "The search enumerates canonical projective isotropic lines, "
            "not complete metabolizer subspaces."
        )
        computation_log.write(
            "Every nonzero primary metabolizer contains a nonzero isotropic "
            "element, hence one logged line; proving a violation on every "
            "line rules out the metabolizer required by Gilmer's theorem."
        )

        primary_checks = tuple(
            _check_primary_part(
                knot,
                linking_form,
                prime,
                genus,
                classical_signature,
                computation_log,
            )
            for prime in linking_form.primary_primes
        )
        certified = any(check.certified for check in primary_checks)

        result = GenusObstructionResult(
            tested_genus=genus,
            classical_signature=classical_signature,
            linking_form=linking_form,
            primary_checks=primary_checks,
            certified=certified,
        )
        computation_log.write()
        computation_log.write("GLOBAL_RESULT")
        computation_log.write(f"certified={result.certified}")
        computation_log.write(f"lower_bound={result.lower_bound}")
        computation_log.write(
            f"successful_primes={result.successful_primes}"
        )
        computation_log.write("END OF COMPUTATION LOG")
        return result
