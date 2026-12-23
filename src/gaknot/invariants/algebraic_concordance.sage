#!/usr/bin/env sage -python

r"""Levine algebraic concordance and algebraic sliceness for GA-knots.

This module implements the complete algebraic-sliceness decision procedure and
certificate for generalized algebraic knots (and formal cabling-coordinate
vectors) specified in the companion manuscript
*Algebraically slice combinations of algebraic knots*.

For a signed connected sum of positive iterated torus knots, the algebraic
concordance class in Levine's group :math:`\mathcal{AC}` is determined in two
exact finite stages:

1. **Cabling expansion and signature screening**: expand each iterated torus
   summand into collected cabling coordinates :math:`c = \sum c_{M,p,q} e_{M;p,q}`
   using the satellite formula :math:`[L_{M,Q}] = [T(M,Q)] + \psi_M[L]`, where
   outer longitudinal windings multiply.  Compute the sparse exact jump
   function of the Levine--Tristram signature from the collected coordinates.
   If any jump is nonzero, the class has infinite order in :math:`\mathcal{AC}`.
2. **Cyclotomic discriminant norm-obstruction parities**: when all signature
   jumps vanish, every primary Hermitian component over
   :math:`F_d = \mathbb Q(\zeta_d)` has even rank and zero real signatures.  By
   Landherr's theorem, the Hasse norm theorem for the quadratic CM extension
   :math:`F_d/F_{0,d}`, and Hilbert reciprocity at the unique possible finite
   ramified place, the class vanishes in :math:`\mathcal{AC}` if and only if
   for every supported cyclotomic index :math:`d` and every prime
   :math:`\ell \mid N(c)` that is unramified inert in :math:`F_d/F_{0,d}`, the
   valuation parity

   .. math::

       \lambda_{d,\ell}(c)
       = \sum_{t:\,d\in\mathcal S_t} c_t\,\nu_{d,\ell}(t) \pmod 2

   vanishes.  Otherwise the class has exact order two in :math:`\mathcal{AC}`.

Note that ``tests/test_torsion_logic.py`` tests torsion elements in cyclic
branched-cover homology :math:`H_1(\Sigma_N(K);\mathbb Z)`, whereas this module
decides Levine algebraic concordance and its order-two discriminant torsion.
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from sage.all import (
    GF,
    Infinity,
    Integer,
    QQ,
    ZZ,
    divisors,
    gcd,
    identity_matrix,
    lcm,
    matrix,
)

from gaknot.invariants.LT_signature import (
    LT_signature_torus_knot,
    reparametrize,
)
from gaknot.invariants.cyclotomic_discriminant import (
    CyclotomicDiscriminantRepresentative,
    _immutable_matrix,
    _is_integer,
    _validated_integer,
    collect_coordinate_mapping,
    cyclotomic_discriminant_representative,
    cyclotomic_scalar_valuation,
    cyclotomic_support,
    generator_prime_divisors,
    normalize_cabling_generator,
    relative_prime_decomposition,
)
from gaknot.invariants.signature import SignatureFunction
from gaknot.utils.utility import validated_exact_rational


ALGEBRAIC_CONCORDANCE_CRITERION_VERSION = "levine-landherr-hasse-v1"


@dataclass(frozen=True)
class CablingExpansionTerm:
    r"""One uncollected cabling stage extracted from a GA-knot component.

    ``original_p`` is the longitudinal winding parameter as written in the
    knot's cable sequence and is the factor that multiplies the outer winding
    accumulator ``M`` for deeper companion layers.  The emitted generator key
    ``(M, p, q)`` sorts the torus pair as ``p = min(original_p, original_q)``
    and ``q = max(original_p, original_q)``.

    Attributes:
        sign: ``+1`` or ``-1``, the sign of the summand the stage comes from.
        M: Outer winding accumulator: the product of ``original_p`` over all
            layers outside this one.
        p: ``min(original_p, original_q)``.
        q: ``max(original_p, original_q)``.
        original_p: Longitudinal winding parameter as written in the knot.
        original_q: The other torus parameter as written in the knot.
        source_component: Index of the summand in the knot.
        source_layer: Index of the stage in that summand's cable sequence,
            counted from the innermost companion (``0``).

    Raises:
        ValueError: If ``sign`` is not ``+1`` or ``-1``, if ``(p, q)`` is not
            the sorted pair of ``(original_p, original_q)``, if the generator is
            invalid (see
            :func:`~gaknot.invariants.cyclotomic_discriminant.normalize_cabling_generator`),
            or if ``source_component`` or ``source_layer`` is negative.

    Examples:
        The companion stage of the cable ``T(2,3; 5,31)`` is scaled by the
        outer winding ``5``::

            sage: from gaknot import GeneralizedAlgebraicKnot, algebraic_cabling_coordinates
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (5, 31)])
            sage: terms = algebraic_cabling_coordinates(K).expanded_terms
            sage: [(term.generator, term.source_layer) for term in terms]
            [((1, 5, 31), 1), ((5, 2, 3), 0)]
    """

    sign: Integer
    M: Integer
    p: Integer
    q: Integer
    original_p: Integer
    original_q: Integer
    source_component: Integer
    source_layer: Integer

    def __post_init__(self):
        sign = _validated_integer(self.sign, "sign")
        if sign not in (-1, 1):
            raise ValueError(f"sign must be +1 or -1. Got {sign}.")
        orig_p = _validated_integer(self.original_p, "original_p")
        orig_q = _validated_integer(self.original_q, "original_q")
        norm_M, norm_p, norm_q = normalize_cabling_generator(
            self.M,
            orig_p,
            orig_q,
        )
        p = _validated_integer(self.p, "p")
        q = _validated_integer(self.q, "q")
        if (p, q) != (norm_p, norm_q):
            raise ValueError(
                f"(p, q)=({p}, {q}) must be the sorted pair ({norm_p}, {norm_q})."
            )
        comp = _validated_integer(self.source_component, "source_component")
        layer = _validated_integer(self.source_layer, "source_layer")
        if comp < 0 or layer < 0:
            raise ValueError("source_component and source_layer must be >= 0.")

        object.__setattr__(self, "sign", sign)
        object.__setattr__(self, "M", norm_M)
        object.__setattr__(self, "p", norm_p)
        object.__setattr__(self, "q", norm_q)
        object.__setattr__(self, "original_p", orig_p)
        object.__setattr__(self, "original_q", orig_q)
        object.__setattr__(self, "source_component", comp)
        object.__setattr__(self, "source_layer", layer)

    @property
    def generator(self):
        """Return the normalized generator triple ``(M, p, q)``.

        Returns:
            tuple: ``(M, p, q)`` with ``p < q``.
        """
        return (self.M, self.p, self.q)


@dataclass(frozen=True)
class AlgebraicCablingCoordinates:
    r"""Collected formal cabling coordinates :math:`c \in \mathscr C`.

    ``coordinates`` is a canonically sorted tuple of ``((M, p, q), coefficient)``
    pairs with nonzero integer ``coefficient`` and :math:`2 \le p < q`,
    :math:`\gcd(p,q)=1`.  An empty ``coordinates`` tuple is valid and
    represents the zero element of :math:`\mathscr C`.

    Note that :math:`\mathscr C` is the free coordinate group on cabled torus
    symbols :math:`e_{M;p,q}`, not a canonical normal form in
    :math:`\mathcal{AC}`: nontrivial coordinate vectors (such as :math:`2R_{30}`
    and :math:`\Psi_2 R_{30}`) map to zero in :math:`\mathcal{AC}`.

    Equality (``==``) and hashing compare only the collected coordinate vector
    ``coordinates`` in :math:`\mathscr C` so that group identities such as
    ``a + 0 == a`` and ``1 * a == a`` hold regardless of whether ``a`` was
    extracted from a knot or built from formal terms; ``expanded_terms`` is
    retained for provenance inspection.

    The coordinates form an abelian group: ``c + d``, ``c - d``, ``-c`` and
    ``k * c`` for an integer ``k`` act on ``coordinates``, and the result keeps
    no ``expanded_terms``.  ``len(c)``, iteration and indexing go over the
    ``((M, p, q), coefficient)`` pairs.

    Attributes:
        coordinates: Sorted tuple of ``((M, p, q), coefficient)`` pairs with
            nonzero coefficients.
        expanded_terms: Tuple of :class:`CablingExpansionTerm` records the
            coordinates were collected from, or ``()`` for formal input.

    Examples:
        Coordinates of a knot, and arithmetic with formal coordinates::

            sage: from gaknot import AlgebraicCablingCoordinates, GeneralizedAlgebraicKnot
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (5, 31)])
            sage: c = AlgebraicCablingCoordinates.from_knot(K)
            sage: c.terms
            ((1, (1, 5, 31)), (1, (5, 2, 3)))
            sage: c.level, c.candidate_primes, c.supported_cyclotomic_indices
            (930, (2, 3, 5, 31), (6, 30, 155))
            sage: a = AlgebraicCablingCoordinates.from_terms({(1, 2, 3): 1, (1, 2, 5): -1})
            sage: (2 * a).coordinates
            (((1, 2, 3), 2), ((1, 2, 5), -2))
            sage: (a - a).is_zero
            True
    """

    coordinates: tuple = ()
    expanded_terms: tuple = field(default=(), compare=False)

    def __post_init__(self):
        if not isinstance(self.coordinates, (list, tuple)):
            raise TypeError("coordinates must be a tuple of ((M,p,q), c) pairs.")
        if not isinstance(self.expanded_terms, (list, tuple)):
            raise TypeError("expanded_terms must be a tuple of CablingExpansionTerm.")

        normalized_terms = tuple(self.expanded_terms)
        if any(not isinstance(t, CablingExpansionTerm) for t in normalized_terms):
            raise TypeError(
                "Every entry of expanded_terms must be a CablingExpansionTerm."
            )

        collected = {}
        for item in self.coordinates:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(
                    "Each entry of coordinates must be a pair ((M, p, q), coefficient)."
                )
            triple, coeff = item
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise ValueError(
                    "Generator key must be a triple (M, p, q)."
                )
            M, p, q = normalize_cabling_generator(*triple)
            coeff = _validated_integer(coeff, "coefficient")
            if coeff == 0:
                raise ValueError(
                    "Stored collected coordinates must omit zero coefficients."
                )
            if (M, p, q) in collected:
                raise ValueError(
                    f"Duplicate generator key {(M, p, q)} in collected coordinates."
                )
            collected[(M, p, q)] = coeff

        canonical_coords = tuple(
            (triple, collected[triple]) for triple in sorted(collected)
        )
        if tuple(
            ((Integer(t[0]), Integer(t[1]), Integer(t[2])), Integer(c))
            for t, c in self.coordinates
        ) != canonical_coords:
            raise ValueError(
                "coordinates must be sorted by normalized (M, p, q) keys."
            )

        if normalized_terms:
            from_terms = {}
            for term in normalized_terms:
                key = term.generator
                from_terms[key] = from_terms.get(key, Integer(0)) + term.sign
            expected_coords = tuple(
                (key, coeff)
                for key, coeff in sorted(from_terms.items())
                if coeff != 0
            )
            if canonical_coords != expected_coords:
                raise ValueError(
                    "coordinates does not match the signed collection of expanded_terms."
                )

        object.__setattr__(self, "coordinates", canonical_coords)
        object.__setattr__(self, "expanded_terms", normalized_terms)

    @classmethod
    def from_terms(cls, terms_or_mapping):
        """Construct collected coordinates from a dict or pair sequence.

        Args:
            terms_or_mapping: A dictionary ``{(M, p, q): coefficient}``, or a
                sequence of ``(coefficient, (M, p, q))`` or
                ``((M, p, q), coefficient)`` pairs.  Torus pairs may be given in
                either order; equal generators are added together.

        Returns:
            AlgebraicCablingCoordinates: The collected coordinates, with no
            ``expanded_terms``.

        Examples:
            ::

                sage: from gaknot import AlgebraicCablingCoordinates
                sage: AlgebraicCablingCoordinates.from_terms([(1, (1, 3, 2)), ((1, 2, 5), -1)]).coordinates
                (((1, 2, 3), 1), ((1, 2, 5), -1))
        """
        mapping = collect_coordinate_mapping(terms_or_mapping)
        return cls(
            coordinates=tuple(mapping.items()),
            expanded_terms=(),
        )

    @classmethod
    def from_expanded_terms(cls, expanded_terms):
        """Construct collected coordinates and retain provenance from expansion terms.

        Args:
            expanded_terms: A list or tuple of :class:`CablingExpansionTerm`
                records.

        Returns:
            AlgebraicCablingCoordinates: The signed sum of the records'
            generators, keeping the records as ``expanded_terms``.

        Raises:
            TypeError: If ``expanded_terms`` is not a list or tuple of
                :class:`CablingExpansionTerm` records.
        """
        if not isinstance(expanded_terms, (list, tuple)):
            raise TypeError(
                "expanded_terms must be a list or tuple of CablingExpansionTerm."
            )
        normalized_terms = tuple(expanded_terms)
        if any(not isinstance(t, CablingExpansionTerm) for t in normalized_terms):
            raise TypeError(
                "Every entry of expanded_terms must be a CablingExpansionTerm."
            )
        collected = {}
        for term in normalized_terms:
            key = term.generator
            collected[key] = collected.get(key, Integer(0)) + term.sign
        coordinates = tuple(
            (key, coeff)
            for key, coeff in sorted(collected.items())
            if coeff != 0
        )
        return cls(
            coordinates=coordinates,
            expanded_terms=normalized_terms,
        )

    @classmethod
    def from_knot(cls, knot):
        """Extract collected coordinates and expansion provenance from a knot.

        Args:
            knot: A :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`.

        Returns:
            AlgebraicCablingCoordinates: The knot's collected coordinates, with
            one expansion term per cabling stage.

        Raises:
            TypeError: If ``knot`` is not a
                :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`.
        """
        from gaknot.core.gaknot import GeneralizedAlgebraicKnot

        if not isinstance(knot, GeneralizedAlgebraicKnot):
            raise TypeError("knot must be a GeneralizedAlgebraicKnot instance.")
        return _extract_coordinates_from_description(knot.description)

    @property
    def is_empty(self):
        """Return whether all coordinates cancelled to the empty vector."""
        return len(self.coordinates) == 0

    @property
    def is_zero(self):
        """Alias for :attr:`is_empty`."""
        return len(self.coordinates) == 0

    @property
    def terms(self):
        """Return ``((coefficient, (M, p, q)), ...)`` in canonical order."""
        return tuple((coeff, triple) for triple, coeff in self.coordinates)

    @property
    def level(self):
        r"""Return the divisibility level :math:`N(c) = \operatorname{lcm}(Mpq)`."""
        if not self.coordinates:
            return Integer(1)
        return Integer(
            lcm([M * p * q for (M, p, q), _ in self.coordinates])
        )

    @property
    def is_primitive(self):
        """Return whether the nonzero coordinate coefficients have GCD 1."""
        if not self.coordinates:
            return False
        return gcd([abs(coeff) for _, coeff in self.coordinates]) == 1

    @property
    def supported_cyclotomic_indices(self):
        r"""Return the sorted union :math:`\bigcup_{c_t\ne 0} \mathcal S_t`."""
        indices = set()
        for (M, p, q), _ in self.coordinates:
            indices.update(cyclotomic_support(M, p, q))
        return tuple(sorted(indices))

    @property
    def candidate_primes(self):
        r"""Return the sorted prime divisors of :math:`N(c)` without forming the LCM."""
        primes = set()
        for (M, p, q), _ in self.coordinates:
            primes.update(generator_prime_divisors(M, p, q))
        return tuple(sorted(primes))

    def as_dict(self):
        """Return a fresh dictionary ``{(M, p, q): coefficient}``."""
        return dict(self.coordinates)

    def coefficient_of(self, M, p, q):
        """Return the coefficient of ``(M, min(p,q), max(p,q))``.

        Args:
            M: Outer winding product.
            p: A torus parameter.
            q: The other torus parameter; ``p`` and ``q`` may be in either order.

        Returns:
            Integer: The coefficient, or ``0`` if the generator does not occur.
        """
        key = normalize_cabling_generator(M, p, q)
        for triple, coeff in self.coordinates:
            if triple == key:
                return coeff
        return Integer(0)

    def cable(self, k):
        r"""Apply the cabling operator :math:`\Psi_k(e_{M;p,q}) = e_{kM;p,q}`.

        Args:
            k: Positive integer multiplier.

        Returns:
            AlgebraicCablingCoordinates: The coordinates with every ``M``
            multiplied by ``k``.

        Raises:
            ValueError: If ``k < 1``.

        Examples:
            ::

                sage: from gaknot import AlgebraicCablingCoordinates
                sage: AlgebraicCablingCoordinates.from_terms({(1, 2, 3): 1}).cable(5).coordinates
                (((5, 2, 3), 1),)
        """
        k = _validated_integer(k, "k")
        if k < 1:
            raise ValueError(f"Cabling multiplier k must be >= 1. Got {k}.")
        return type(self)(
            coordinates=tuple(
                ((k * M, p, q), coeff)
                for (M, p, q), coeff in self.coordinates
            ),
            expanded_terms=(),
        )

    def psi(self, k):
        r"""Alias for :meth:`cable` (:math:`\Psi_k`)."""
        return self.cable(k)

    def __len__(self):
        return len(self.coordinates)

    def __iter__(self):
        return iter(self.coordinates)

    def __getitem__(self, index):
        return self.coordinates[index]

    def __neg__(self):
        return type(self)(
            coordinates=tuple(
                (triple, -coeff) for triple, coeff in self.coordinates
            ),
            expanded_terms=tuple(
                CablingExpansionTerm(
                    sign=-term.sign,
                    M=term.M,
                    p=term.p,
                    q=term.q,
                    original_p=term.original_p,
                    original_q=term.original_q,
                    source_component=term.source_component,
                    source_layer=term.source_layer,
                )
                for term in self.expanded_terms
            ),
        )

    def __add__(self, other):
        if _is_integer(other) and other == 0:
            return self
        if not isinstance(other, AlgebraicCablingCoordinates):
            return NotImplemented
        combined = dict(self.coordinates)
        for triple, coeff in other.coordinates:
            combined[triple] = combined.get(triple, Integer(0)) + coeff
        return type(self)(
            coordinates=tuple(
                (triple, coeff)
                for triple, coeff in sorted(combined.items())
                if coeff != 0
            ),
            expanded_terms=(),
        )

    def __radd__(self, other):
        if _is_integer(other) and other == 0:
            return self
        return NotImplemented

    def __sub__(self, other):
        if not isinstance(other, AlgebraicCablingCoordinates):
            return NotImplemented
        return self + (-other)

    def __mul__(self, scalar):
        scalar = _validated_integer(scalar, "scalar")
        if scalar == 0:
            return type(self)(coordinates=(), expanded_terms=())
        return type(self)(
            coordinates=tuple(
                (triple, scalar * coeff) for triple, coeff in self.coordinates
            ),
            expanded_terms=(),
        )

    def __rmul__(self, scalar):
        return self.__mul__(scalar)


def _extract_coordinates_from_description(description):
    """Expand a validated knot description into :class:`AlgebraicCablingCoordinates`."""
    from gaknot.core.gaknot import GeneralizedAlgebraicKnot

    GeneralizedAlgebraicKnot.verify_description(description)
    expanded_terms = []
    collected = {}

    for comp_idx, (sign, cable_sequence) in enumerate(description):
        sign = Integer(sign)
        outer_winding = Integer(1)
        # Walk from outermost cabling pattern to innermost companion.
        for layer_idx in range(len(cable_sequence) - 1, -1, -1):
            orig_p, orig_q = cable_sequence[layer_idx]
            orig_p = Integer(orig_p)
            orig_q = Integer(orig_q)
            M, p, q = normalize_cabling_generator(
                outer_winding,
                orig_p,
                orig_q,
            )
            term = CablingExpansionTerm(
                sign=sign,
                M=M,
                p=p,
                q=q,
                original_p=orig_p,
                original_q=orig_q,
                source_component=comp_idx,
                source_layer=layer_idx,
            )
            expanded_terms.append(term)
            collected[(M, p, q)] = collected.get((M, p, q), Integer(0)) + sign
            # Accumulate outer longitudinal winding using the original first
            # parameter orig_p before sorting the torus key.
            outer_winding *= orig_p

    coordinates = tuple(
        (triple, coeff)
        for triple, coeff in sorted(collected.items())
        if coeff != 0
    )
    return AlgebraicCablingCoordinates(
        coordinates=coordinates,
        expanded_terms=tuple(expanded_terms),
    )


def _looks_like_coordinate_sequence(seq):
    """Return whether a non-empty list/tuple encodes coordinate pairs."""
    first_item = seq[0]
    if not isinstance(first_item, (list, tuple)) or len(first_item) != 2:
        return False
    left, right = first_item
    if (
        not isinstance(left, (list, tuple))
        and isinstance(right, (list, tuple))
        and len(right) == 3
        and not any(isinstance(x, (list, tuple)) for x in right)
    ):
        return True
    if (
        not isinstance(right, (list, tuple))
        and isinstance(left, (list, tuple))
        and len(left) == 3
        and not any(isinstance(x, (list, tuple)) for x in left)
    ):
        return True
    return False


def algebraic_cabling_coordinates(knot_or_terms):
    r"""Return the immutable :class:`AlgebraicCablingCoordinates` of ``knot_or_terms``.

    Accepts:

    * a :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot` instance;
    * an existing :class:`AlgebraicCablingCoordinates` instance;
    * a sequence of :class:`CablingExpansionTerm` records;
    * a raw knot description ``[(sign, [(p_1, q_1), ...]), ...]``; or
    * a coordinate dictionary ``{(M, p, q): c, ...}`` or sequence of
      ``(c, (M, p, q))`` / ``((M, p, q), c)`` pairs (including empty ``[]`` or
      ``{}``).

    Args:
        knot_or_terms: Any of the inputs listed above.

    Returns:
        AlgebraicCablingCoordinates: The collected coordinates.  Knots and
        knot descriptions keep their expansion terms as provenance.

    Raises:
        TypeError: If the input is none of the accepted kinds.

    Examples:
        The README knot ``J``: the cable ``T(2,3; 5,31)`` contributes
        ``(1,5,31)`` and ``(5,2,3)``, and ``(1,5,31)`` cancels against
        ``-T(5,31)``::

            sage: from gaknot import GeneralizedAlgebraicKnot, algebraic_cabling_coordinates
            sage: J = GeneralizedAlgebraicKnot([(1, [(2, 3)]), (1, [(2, 5)]), (1, [(3, 5)]),
            ....:     (-1, [(5, 6)]), (1, [(2, 3), (5, 31)]), (-1, [(5, 31)])])
            sage: c = algebraic_cabling_coordinates(J)
            sage: c.terms
            ((1, (1, 2, 3)), (1, (1, 2, 5)), (1, (1, 3, 5)), (-1, (1, 5, 6)), (1, (5, 2, 3)))
            sage: len(c.expanded_terms)
            7
            sage: algebraic_cabling_coordinates({(1, 3, 2): 2}).coordinates
            (((1, 2, 3), 2),)
    """
    from gaknot.core.gaknot import GeneralizedAlgebraicKnot

    if isinstance(knot_or_terms, AlgebraicCablingCoordinates):
        return knot_or_terms
    if isinstance(knot_or_terms, GeneralizedAlgebraicKnot):
        return AlgebraicCablingCoordinates.from_knot(knot_or_terms)
    if isinstance(knot_or_terms, dict):
        return AlgebraicCablingCoordinates.from_terms(knot_or_terms)
    if isinstance(knot_or_terms, (list, tuple)):
        if len(knot_or_terms) == 0:
            return AlgebraicCablingCoordinates(coordinates=(), expanded_terms=())
        if any(isinstance(t, CablingExpansionTerm) for t in knot_or_terms):
            return AlgebraicCablingCoordinates.from_expanded_terms(knot_or_terms)
        if _looks_like_coordinate_sequence(knot_or_terms):
            return AlgebraicCablingCoordinates.from_terms(knot_or_terms)
        return _extract_coordinates_from_description(knot_or_terms)

    raise TypeError(
        "Expected a GeneralizedAlgebraicKnot, AlgebraicCablingCoordinates, "
        "CablingExpansionTerm sequence, knot description, or coordinate collection."
    )


@lru_cache(maxsize=None)
def _cached_cabled_torus_jumps(M, p, q):
    """Return the sparse jump items ``((location, weight), ...)`` for ``(M,p,q)``."""
    M, p, q = normalize_cabling_generator(M, p, q)
    base_sig = LT_signature_torus_knot(p, q)
    cabled_sig = reparametrize(base_sig, M) if M > 1 else base_sig
    return tuple(sorted(cabled_sig.jumps_counter.items()))


def signature_from_cabling_coordinates(knot_or_terms):
    r"""Compute the exact :class:`~gaknot.invariants.signature.SignatureFunction` from collected coordinates.

    Because formally cancelling cabling stages disappear when coordinates are
    collected, computing jumps from ``coordinates`` avoids redundant jump
    expansions while remaining mathematically identical to ``knot.signature()``.

    Args:
        knot_or_terms: Anything :func:`algebraic_cabling_coordinates`
            accepts.

    Returns:
        SignatureFunction: The Levine--Tristram signature function of the
        coordinates.

    Raises:
        TypeError: If the input is none of the accepted kinds.

    Examples:
        ::

            sage: from gaknot import GeneralizedAlgebraicKnot, signature_from_cabling_coordinates
            sage: signature_from_cabling_coordinates({(1, 2, 3): 1})(1/2)
            -2
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: signature_from_cabling_coordinates(K) == K.signature()
            True
    """
    coords = algebraic_cabling_coordinates(knot_or_terms)
    combined = {}
    for (M, p, q), coeff in coords.coordinates:
        for location, weight in _cached_cabled_torus_jumps(M, p, q):
            combined[location] = (
                combined.get(location, Integer(0)) + coeff * Integer(weight)
            )
    return SignatureFunction(
        counter=Counter({k: v for k, v in combined.items() if v != 0})
    )


@dataclass(frozen=True)
class SignatureJumpWitness:
    r"""Exact witness for a nonvanishing Levine--Tristram signature function.

    Attributes:
        argument: Rational point :math:`x \in (0, 1)` where the jump occurs.
        half_jump: Stored jump weight :math:`j_c(x) \ne 0`.
        signature_jump: Full signature jump :math:`2\,j_c(x)`.
        midpoint_value: Midpoint signature value :math:`\sigma_c(x)`.
    """

    argument: object
    half_jump: Integer
    signature_jump: Integer
    midpoint_value: Integer

    def __post_init__(self):
        arg = validated_exact_rational(self.argument, "argument")
        if not (0 < arg < 1):
            raise ValueError("Witness argument must lie in (0, 1).")
        half_jump = _validated_integer(self.half_jump, "half_jump")
        if half_jump == 0:
            raise ValueError("Signature witness must have a nonzero half_jump.")
        sig_jump = _validated_integer(self.signature_jump, "signature_jump")
        if sig_jump != 2 * half_jump:
            raise ValueError("signature_jump must equal 2 * half_jump.")
        mid = _validated_integer(self.midpoint_value, "midpoint_value")
        object.__setattr__(self, "argument", arg)
        object.__setattr__(self, "half_jump", half_jump)
        object.__setattr__(self, "signature_jump", sig_jump)
        object.__setattr__(self, "midpoint_value", mid)


def _coordinates_by_index(coords):
    """Group each nonzero cabling coordinate under every index it supports."""
    by_d = {}
    for triple, coeff in coords.coordinates:
        for d in cyclotomic_support(*triple):
            by_d.setdefault(d, []).append((triple, coeff))
    return by_d


def _primary_evidence(d, contributing, primes):
    """Compute the local certificate fields from the cached scalar valuations.

    Weight each valuation by the signed coordinate before reducing the
    total modulo two at inert primes. Keep the individual terms so that
    certificate validation can reconstruct the evidence for each index.
    """
    inert, split, ramified = [], [], []
    for ell in primes:
        decomp = relative_prime_decomposition(d, ell)
        if decomp.is_inert:
            inert.append(ell)
        elif decomp.is_split:
            split.append(ell)
        else:
            ramified.append(ell)

    terms = []
    totals = dict.fromkeys(primes, Integer(0))
    for triple, coeff in contributing:
        row = []
        for ell in primes:
            nu = cyclotomic_scalar_valuation(*triple, d, ell)
            row.append((ell, nu))
            totals[ell] += coeff * nu
        terms.append((triple, coeff, tuple(row)))
    parities = tuple((ell, totals[ell] % 2) for ell in inert)
    return dict(
        signed_rank_sum=sum((c for _, c in contributing), Integer(0)),
        reduced_rank=sum((abs(c) for _, c in contributing), Integer(0)),
        inert_primes=tuple(inert),
        split_primes=tuple(split),
        ramified_primes=tuple(ramified),
        valuations_by_prime=tuple(totals.items()),
        term_valuations=tuple(terms),
        inert_parities=parities,
        obstruction_primes=tuple(ell for ell, parity in parities if parity),
    )


@dataclass(frozen=True)
class PrimaryConcordanceComponent:
    r"""Diagnostic and certificate data for one supported cyclotomic index ``d``.

    Attributes:
        d: The cyclotomic index.
        contributing_coordinates: The ``((M, p, q), coefficient)`` pairs with
            ``d`` in their support.
        signed_rank_sum: :math:`s_d(c)`, the sum of the contributing
            coefficients.
        reduced_rank: The sum of their absolute values.
        candidate_primes: Prime divisors of :math:`N(c)`.
        inert_primes: Candidate primes inert in :math:`F_d/F_{0,d}`.
        split_primes: Candidate primes that split.
        ramified_primes: Candidate primes that ramify.
        valuations_by_prime: ``(ell, valuation_sum)`` pairs, one per candidate
            prime.
        term_valuations: Per-generator valuations behind those sums.
        inert_parities: ``(ell, parity)`` pairs for the inert primes.
        obstruction_primes: Inert primes with parity ``1``.
        discriminant: The
            :class:`~gaknot.invariants.cyclotomic_discriminant.CyclotomicDiscriminantRepresentative`
            at ``d``, or ``None`` when it was not computed.

    Examples:
        See :func:`algebraic_concordance_invariants`.
    """

    d: Integer
    contributing_coordinates: tuple
    signed_rank_sum: Integer
    reduced_rank: Integer
    candidate_primes: tuple
    inert_primes: tuple
    split_primes: tuple
    ramified_primes: tuple
    valuations_by_prime: tuple
    term_valuations: tuple = field(repr=False)
    inert_parities: tuple = ()
    obstruction_primes: tuple = ()
    discriminant: object = None

    def __post_init__(self):
        d = _validated_integer(self.d, "d")
        signed_rank_sum = _validated_integer(
            self.signed_rank_sum,
            "signed_rank_sum",
        )
        reduced_rank = _validated_integer(self.reduced_rank, "reduced_rank")
        if d < 3:
            raise ValueError("d must be >= 3.")
        if reduced_rank < 0 or signed_rank_sum % 2 != 0 or reduced_rank % 2 != 0:
            raise ValueError(
                f"Primary component at d={d} must have nonnegative even rank on the signature kernel."
            )
        if abs(signed_rank_sum) > reduced_rank:
            raise ValueError(
                f"abs(signed_rank_sum)={abs(signed_rank_sum)} cannot exceed reduced_rank={reduced_rank}."
            )
        if self.discriminant is not None:
            if not isinstance(
                self.discriminant,
                CyclotomicDiscriminantRepresentative,
            ):
                raise TypeError(
                    "discriminant must be a CyclotomicDiscriminantRepresentative or None."
                )
            if self.discriminant.d != d:
                raise ValueError(
                    f"discriminant.d={self.discriminant.d} must match component d={d}."
                )
        candidate_primes = tuple(
            _validated_integer(p, "candidate_prime")
            for p in self.candidate_primes
        )
        inert_primes = tuple(
            _validated_integer(p, "inert_prime") for p in self.inert_primes
        )
        split_primes = tuple(
            _validated_integer(p, "split_prime") for p in self.split_primes
        )
        ramified_primes = tuple(
            _validated_integer(p, "ramified_prime")
            for p in self.ramified_primes
        )
        obstruction_primes = tuple(
            _validated_integer(ell, "obstruction_prime")
            for ell in self.obstruction_primes
        )
        for p in (
            candidate_primes
            + inert_primes
            + split_primes
            + ramified_primes
            + obstruction_primes
        ):
            if not is_prime(p):
                raise ValueError(f"Prime entry must be prime. Got {p}.")

        valuations_by_prime = tuple(
            (
                _validated_integer(ell, "valuation prime"),
                _validated_integer(val, "valuation"),
            )
            for ell, val in self.valuations_by_prime
        )
        for ell, _ in valuations_by_prime:
            if not is_prime(ell):
                raise ValueError(f"Valuation prime must be prime. Got {ell}.")
        inert_parities = tuple(
            (
                _validated_integer(ell, "inert prime"),
                _validated_integer(par, "inert parity"),
            )
            for ell, par in self.inert_parities
        )
        for ell, par in inert_parities:
            if not is_prime(ell):
                raise ValueError(f"Inert prime must be prime. Got {ell}.")
            if par not in (0, 1):
                raise ValueError(f"Inert parity must be 0 or 1. Got {par}.")
        if obstruction_primes != tuple(
            ell for ell, par in inert_parities if par != 0
        ):
            raise ValueError(
                "obstruction_primes must match nonzero entries of inert_parities."
            )

        contributing = tuple(
            (tuple(triple), _validated_integer(coeff, "coefficient"))
            for triple, coeff in self.contributing_coordinates
        )
        expected = _primary_evidence(d, contributing, candidate_primes)
        for name, value in expected.items():
            supplied = getattr(self, name)
            if isinstance(value, tuple):
                supplied = tuple(supplied)
            if supplied != value:
                raise ValueError(f"{name} disagrees with primary evidence at d={d}.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "contributing_coordinates", contributing)
        object.__setattr__(self, "candidate_primes", candidate_primes)


def _component_parities(components):
    """Index each inert valuation parity by cyclotomic index and prime."""
    return tuple(
        ((comp.d, ell), parity)
        for comp in components
        for ell, parity in comp.inert_parities
    )


@dataclass(frozen=True)
class AlgebraicConcordanceResult:
    r"""Complete decision and certificate for algebraic sliceness in :math:`\mathcal{AC}`.

    Attributes:
        is_algebraically_slice: ``True`` iff ``algebraic_order == 1``.
        algebraic_order: ``Integer(1)``, ``Integer(2)``, or Sage ``Infinity``.
        reason: One of ``"formal_cancellation"``, ``"nonzero_signature"``,
            ``"discriminant_norm_obstruction"``, or
            ``"signature_and_discriminants_vanish"``.
        coordinates: Collected :class:`AlgebraicCablingCoordinates`.
        signature_function: Exact :class:`~gaknot.invariants.signature.SignatureFunction` of ``coordinates``.
        signature_is_zero: Whether ``signature_function`` vanishes identically.
        signature_witness: :class:`SignatureJumpWitness` when
            ``not signature_is_zero``, else ``None``.
        tested_cyclotomic_indices: Tuple of supported cyclotomic indices ``d``
            tested in the parity stage (``()`` when skipped due to nonzero
            signature or when ``coordinates`` is empty).
        candidate_primes: Sorted prime divisors of :math:`N(c)`.
        parity_stage_completed: ``True`` only when the finite parity stage
            completed (or was trivially empty after formal cancellation);
            ``False`` when halted at a nonzero signature jump.
        tested_parities: Tuple of ``((d, ell), parity)`` for all tested inert
            pairs.
        obstruction_pairs: Tuple of ``(d, ell)`` with ``parity == 1``.
        primary_components: Tuple of :class:`PrimaryConcordanceComponent`.
        discriminants: Tuple of ``(d, CyclotomicDiscriminantRepresentative)``
            when ``include_discriminants=True`` and ``signature_is_zero``,
            else ``None``.
        criterion_version: Reproducibility identifier for the criterion and
            sign conventions.
    """

    is_algebraically_slice: bool
    algebraic_order: object
    reason: str
    coordinates: AlgebraicCablingCoordinates
    signature_function: SignatureFunction = field(repr=False)
    signature_is_zero: bool = False
    signature_witness: object = None
    tested_cyclotomic_indices: tuple = ()
    candidate_primes: tuple = ()
    parity_stage_completed: bool = False
    tested_parities: tuple = ()
    obstruction_pairs: tuple = ()
    primary_components: tuple = field(default=(), repr=False)
    discriminants: object = field(default=None, repr=False)
    criterion_version: str = ALGEBRAIC_CONCORDANCE_CRITERION_VERSION

    def __post_init__(self):
        if not isinstance(self.coordinates, AlgebraicCablingCoordinates):
            raise TypeError(
                "coordinates must be an AlgebraicCablingCoordinates object."
            )
        if not isinstance(self.signature_function, SignatureFunction):
            raise TypeError(
                "signature_function must be a SignatureFunction object."
            )
        valid_reasons = {
            "formal_cancellation",
            "nonzero_signature",
            "discriminant_norm_obstruction",
            "signature_and_discriminants_vanish",
        }
        if self.reason not in valid_reasons:
            raise ValueError(f"Invalid reason {self.reason!r}.")

        sig_zero = bool(self.signature_is_zero)
        if sig_zero != self.signature_function.is_zero_everywhere():
            raise ValueError(
                "signature_is_zero disagrees with signature_function.is_zero_everywhere()."
            )

        parity_done = bool(self.parity_stage_completed)
        obstructions = tuple(
            (_validated_integer(d, "d"), _validated_integer(ell, "ell"))
            for d, ell in self.obstruction_pairs
        )
        parities = tuple(
            (
                (_validated_integer(d, "d"), _validated_integer(ell, "ell")),
                _validated_integer(p, "parity"),
            )
            for (d, ell), p in self.tested_parities
        )
        for (_, _), p in parities:
            if p not in (0, 1):
                raise ValueError(f"Tested parity must be 0 or 1. Got {p}.")
        expected_obstructions = tuple(
            pair for pair, parity in parities if parity != 0
        )
        if obstructions != expected_obstructions:
            raise ValueError(
                "obstruction_pairs must match the nonzero entries of tested_parities."
            )

        tested_indices = tuple(
            _validated_integer(d, "tested_cyclotomic_index")
            for d in self.tested_cyclotomic_indices
        )
        candidate_primes = tuple(
            _validated_integer(p, "candidate_prime")
            for p in self.candidate_primes
        )
        primary_components = tuple(self.primary_components)
        for comp in primary_components:
            if not isinstance(comp, PrimaryConcordanceComponent):
                raise TypeError(
                    "primary_components must contain PrimaryConcordanceComponent objects."
                )
        discriminants = None
        if self.discriminants is not None:
            discriminants = tuple(
                (_validated_integer(d, "d"), rep)
                for d, rep in self.discriminants
            )
            for d_rep, rep in discriminants:
                if not isinstance(rep, CyclotomicDiscriminantRepresentative):
                    raise TypeError(
                        "discriminants values must be CyclotomicDiscriminantRepresentative objects."
                    )
                if rep.d != d_rep:
                    raise ValueError(
                        f"discriminants key d={d_rep} does not match rep.d={rep.d}."
                    )

        if not sig_zero:
            if not isinstance(self.signature_witness, SignatureJumpWitness):
                raise ValueError(
                    "A nonzero-signature result must supply a SignatureJumpWitness."
                )
            if parity_done:
                raise ValueError(
                    "parity_stage_completed must be False when signature is nonzero."
                )
            if self.algebraic_order is not Infinity or self.is_algebraically_slice:
                raise ValueError(
                    "Nonzero signature requires algebraic_order=Infinity and "
                    "is_algebraically_slice=False."
                )
            if self.reason != "nonzero_signature":
                raise ValueError(
                    "Nonzero signature requires reason='nonzero_signature'."
                )
            if (
                tested_indices
                or parities
                or primary_components
                or discriminants is not None
            ):
                raise ValueError(
                    "Nonzero-signature certificate cannot carry parity or discriminant data."
                )
        else:
            if self.signature_witness is not None:
                raise ValueError(
                    "signature_witness must be None when signature_is_zero is True."
                )
            if not parity_done:
                raise ValueError(
                    "A finite-order certificate requires parity_stage_completed=True."
                )
            by_d = _coordinates_by_index(self.coordinates)
            if tested_indices != tuple(sorted(by_d)) or tested_indices != tuple(
                comp.d for comp in primary_components
            ):
                raise ValueError("Primary components must cover every supported index in order.")
            if candidate_primes != self.coordinates.candidate_primes:
                raise ValueError("candidate_primes must match the cabling coordinates.")
            for comp in primary_components:
                if (
                    comp.candidate_primes != candidate_primes
                    or comp.contributing_coordinates != tuple(by_d[comp.d])
                ):
                    raise ValueError("Primary evidence must match the contributing coordinates and primes.")
            if parities != _component_parities(primary_components):
                raise ValueError("tested_parities must match the primary components.")
            if discriminants is None:
                if any(comp.discriminant is not None for comp in primary_components):
                    raise ValueError("Missing summary of primary discriminants.")
            elif discriminants != tuple((c.d, c.discriminant) for c in primary_components):
                raise ValueError("discriminants must match the primary components.")
            if obstructions:
                if (
                    self.algebraic_order != Integer(2)
                    or self.is_algebraically_slice
                    or self.reason != "discriminant_norm_obstruction"
                ):
                    raise ValueError(
                        "Nonempty obstruction_pairs requires algebraic_order=2, "
                        "is_algebraically_slice=False, and "
                        "reason='discriminant_norm_obstruction'."
                    )
            else:
                expected_reason = (
                    "formal_cancellation"
                    if self.coordinates.is_empty
                    else "signature_and_discriminants_vanish"
                )
                if (
                    self.algebraic_order != Integer(1)
                    or not self.is_algebraically_slice
                    or self.reason != expected_reason
                ):
                    raise ValueError(
                        "Zero signature and zero obstructions require "
                        f"algebraic_order=1, is_algebraically_slice=True, and "
                        f"reason={expected_reason!r}."
                    )

        if self.signature_function != signature_from_cabling_coordinates(self.coordinates):
            raise ValueError("signature_function disagrees with the cabling coordinates.")
        if not sig_zero:
            witness = self.signature_witness
            if (
                self.signature_function.jumps_counter[witness.argument] != witness.half_jump
                or self.signature_function(witness.argument) != witness.midpoint_value
            ):
                raise ValueError("Signature witness disagrees with the signature function.")

        object.__setattr__(
            self,
            "is_algebraically_slice",
            bool(self.is_algebraically_slice),
        )
        if self.algebraic_order is not Infinity:
            object.__setattr__(
                self,
                "algebraic_order",
                _validated_integer(self.algebraic_order, "algebraic_order"),
            )
        object.__setattr__(self, "signature_is_zero", sig_zero)
        object.__setattr__(self, "tested_cyclotomic_indices", tested_indices)
        object.__setattr__(self, "candidate_primes", candidate_primes)
        object.__setattr__(self, "parity_stage_completed", parity_done)
        object.__setattr__(self, "tested_parities", parities)
        object.__setattr__(self, "obstruction_pairs", obstructions)
        object.__setattr__(self, "primary_components", primary_components)
        if discriminants is not None:
            object.__setattr__(self, "discriminants", discriminants)

    @property
    def supported_cyclotomic_indices(self):
        """Alias for :attr:`tested_cyclotomic_indices`."""
        return self.tested_cyclotomic_indices

    def discriminant_at(self, d):
        """Return the :class:`~gaknot.invariants.cyclotomic_discriminant.CyclotomicDiscriminantRepresentative` at ``d``.

        Args:
            d: A tested cyclotomic index.

        Returns:
            CyclotomicDiscriminantRepresentative: The stored representative.

        Raises:
            ValueError: If the result was computed without
                ``include_discriminants=True``.
            KeyError: If no representative is stored for ``d``.
        """
        if self.discriminants is None:
            raise ValueError(
                "Exact discriminants were not computed; pass include_discriminants=True."
            )
        d = _validated_integer(d, "d")
        for index, rep in self.discriminants:
            if index == d:
                return rep
        raise KeyError(f"No discriminant representative stored for d={d}.")


def algebraic_concordance_invariants(
    knot_or_terms,
    *,
    include_discriminants=False,
):
    r"""Decide algebraic sliceness and return an :class:`AlgebraicConcordanceResult`.

    Control flow:

    1. Collect cabling coordinates.  If empty, return order ``1`` with
       ``reason="formal_cancellation"``.
    2. Compute the sparse exact signature jump function from the collected
       coordinates.  If any jump is nonzero, return order ``Infinity`` with an
       exact :class:`SignatureJumpWitness` and ``parity_stage_completed=False``.
    3. Verify even primary Hermitian rank at every supported cyclotomic index
       ``d``, enumerate all candidate primes dividing :math:`N(c)`, and compute
       the valuation parity :math:`\lambda_{d,\ell}(c)` at every relative
       unramified inert pair :math:`(d,\ell)`.
    4. Optionally compute the exact cyclotomic discriminant representatives
       :math:`\delta_d(c)` when ``include_discriminants=True``.
    5. Return order ``2`` with ``obstruction_pairs`` if any parity is ``1``,
       or order ``1`` with ``reason="signature_and_discriminants_vanish"`` if
       all vanish.

    Args:
        knot_or_terms: Anything :func:`algebraic_cabling_coordinates`
            accepts.
        include_discriminants: Whether to compute the exact discriminant
            representatives as well (keyword only, default ``False``).

    Returns:
        AlgebraicConcordanceResult: The decision and its certificate.

    Raises:
        TypeError: If the input is none of the accepted kinds.
        ArithmeticError: If an internal consistency check fails.

    Examples:
        The README knot ``J`` has zero signature function but order two,
        and ``J # J`` is algebraically slice::

            sage: from gaknot import GeneralizedAlgebraicKnot, algebraic_concordance_invariants
            sage: J = GeneralizedAlgebraicKnot([(1, [(2, 3)]), (1, [(2, 5)]), (1, [(3, 5)]),
            ....:     (-1, [(5, 6)]), (1, [(2, 3), (5, 31)]), (-1, [(5, 31)])])
            sage: result = algebraic_concordance_invariants(J, include_discriminants=True)
            sage: result.is_algebraically_slice, result.algebraic_order, result.reason
            (False, 2, 'discriminant_norm_obstruction')
            sage: result.signature_is_zero, result.tested_cyclotomic_indices
            (True, (6, 10, 15, 30))
            sage: result.obstruction_pairs
            ((6, 5), (10, 3), (30, 3), (30, 5))
            sage: result.discriminant_at(6).representative
            720
            sage: component = result.primary_components[0]
            sage: component.d, component.inert_parities, component.obstruction_primes
            (6, ((2, 0), (5, 1)), (5,))
            sage: algebraic_concordance_invariants(J + J).algebraic_order
            1

        A nonzero signature function stops the search early::

            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: result = algebraic_concordance_invariants(K)
            sage: result.algebraic_order, result.reason
            (+Infinity, 'nonzero_signature')
            sage: result.signature_witness
            SignatureJumpWitness(argument=1/12, half_jump=-1, signature_jump=-2, midpoint_value=-1)
            sage: algebraic_concordance_invariants(K - K).reason
            'formal_cancellation'
    """
    coords = algebraic_cabling_coordinates(knot_or_terms)

    if coords.is_empty:
        zero_sig = SignatureFunction()
        return AlgebraicConcordanceResult(
            is_algebraically_slice=True,
            algebraic_order=Integer(1),
            reason="formal_cancellation",
            coordinates=coords,
            signature_function=zero_sig,
            signature_is_zero=True,
            signature_witness=None,
            tested_cyclotomic_indices=(),
            candidate_primes=(),
            parity_stage_completed=True,
            tested_parities=(),
            obstruction_pairs=(),
            primary_components=(),
            discriminants=() if include_discriminants else None,
        )

    sig_func = signature_from_cabling_coordinates(coords)
    jumps = sig_func.jumps_counter
    if jumps:
        first_arg = min(jumps.keys())
        half_jump = Integer(jumps[first_arg])
        witness = SignatureJumpWitness(
            argument=first_arg,
            half_jump=half_jump,
            signature_jump=2 * half_jump,
            midpoint_value=Integer(sig_func(first_arg)),
        )
        return AlgebraicConcordanceResult(
            is_algebraically_slice=False,
            algebraic_order=Infinity,
            reason="nonzero_signature",
            coordinates=coords,
            signature_function=sig_func,
            signature_is_zero=False,
            signature_witness=witness,
            tested_cyclotomic_indices=(),
            candidate_primes=coords.candidate_primes,
            parity_stage_completed=False,
            tested_parities=(),
            obstruction_pairs=(),
            primary_components=(),
            discriminants=None,
        )

    by_d = _coordinates_by_index(coords)
    supported_ds = tuple(sorted(by_d))
    candidate_primes = coords.candidate_primes
    primary_components = []
    for d in supported_ds:
        contributing = tuple(by_d[d])
        evidence = _primary_evidence(d, contributing, candidate_primes)
        if evidence["reduced_rank"] % 2:
            raise ArithmeticError(
                f"Internal consistency error: signature vanishes but primary "
                f"component d={d} has odd rank."
            )
        primary_components.append(PrimaryConcordanceComponent(
            d=d,
            contributing_coordinates=contributing,
            candidate_primes=candidate_primes,
            discriminant=(
                cyclotomic_discriminant_representative(coords, d)
                if include_discriminants else None
            ),
            **evidence,
        ))

    tested_parities = _component_parities(primary_components)
    obstruction_pairs = tuple(pair for pair, parity in tested_parities if parity)
    is_slice = len(obstruction_pairs) == 0
    order = Integer(1) if is_slice else Integer(2)
    reason = (
        "signature_and_discriminants_vanish"
        if is_slice
        else "discriminant_norm_obstruction"
    )

    return AlgebraicConcordanceResult(
        is_algebraically_slice=is_slice,
        algebraic_order=order,
        reason=reason,
        coordinates=coords,
        signature_function=sig_func,
        signature_is_zero=True,
        signature_witness=None,
        tested_cyclotomic_indices=supported_ds,
        candidate_primes=candidate_primes,
        parity_stage_completed=True,
        tested_parities=tested_parities,
        obstruction_pairs=obstruction_pairs,
        primary_components=tuple(primary_components),
        discriminants=(
            tuple((c.d, c.discriminant) for c in primary_components)
            if include_discriminants else None
        ),
    )


# ---------------------------------------------------------------------------
# Divisibility-level relation lattices (Step 8)
# ---------------------------------------------------------------------------

def divisibility_level_generators(N):
    r"""Return the sorted tuple of generators ``(M, p, q)`` with ``M*p*q | N``.

    Follows Section 5 of the manuscript:

    .. math::

        \mathscr C_N = \bigoplus_{\substack{(M,p,q)\in\mathcal T \\ Mpq \mid N}}
                       \mathbb Z e_{M;p,q}.

    Args:
        N: Positive integer level.

    Returns:
        tuple: The generators ``(M, p, q)`` with ``p < q`` and ``M*p*q``
        dividing ``N``, in sorted order.

    Raises:
        ValueError: If ``N < 1``.

    Examples:
        ::

            sage: from gaknot import divisibility_level_generators
            sage: divisibility_level_generators(12)
            ((1, 2, 3), (1, 3, 4), (2, 2, 3))
    """
    N = _validated_integer(N, "N")
    if N < 1:
        raise ValueError(f"Level N must be >= 1. Got {N}.")
    divs = [Integer(d) for d in divisors(N)]
    generators = []
    for p in divs:
        if p < 2:
            continue
        for q in divs:
            if q <= p or gcd(p, q) != 1 or N % (p * q) != 0:
                continue
            for M in divisors(N // (p * q)):
                generators.append((Integer(M), p, q))
    return tuple(sorted(generators))


@dataclass(frozen=True)
class AlgebraicConcordanceLatticeResult:
    r"""Exact integer signature kernel :math:`L` and slice sublattice :math:`A`.

    For a finite family of generators :math:`t_1, \ldots, t_m`:

    * :math:`L = \ker_{\mathbb Z}(J)` is the **saturated** integer kernel of the
      jump matrix :math:`J`;
    * :math:`\lambda: L \to \mathbb F_2^{\text{inert}}` is the local parity map
      restricted to :math:`L`; and
    * :math:`A = \ker(\lambda) \subseteq L` is the algebraically slice lattice,
      satisfying :math:`2L \subseteq A \subseteq L`,
      :math:`\operatorname{rank}_{\mathbb Z} A = \operatorname{rank}_{\mathbb Z} L = r`,
      :math:`[L:A] = 2^s`, and :math:`\dim_{\mathbb F_2}(A/2L) = r - s`.

    Attributes:
        level: The level ``N``, or the least common multiple of ``M*p*q``
            over explicit generators.
        generators: The generators :math:`t_1, \ldots, t_m`.
        jump_arguments: The arguments indexing the rows of ``jump_matrix``.
        jump_matrix: The jump matrix :math:`J`, one column per generator.
        signature_kernel_basis_matrix: A basis of :math:`L`, as columns.
        signature_kernel_vectors: That basis, as
            :class:`AlgebraicCablingCoordinates`.
        inert_pairs: The inert pairs ``(d, ell)`` indexing the parity map.
        parity_matrix: The parity map on all generators, over
            :math:`\mathbb F_2`.
        restricted_parity_matrix: The parity map restricted to :math:`L`.
        signature_kernel_rank: :math:`r`.
        parity_rank: :math:`s`.
        slice_lattice_rank: The rank of :math:`A`, equal to :math:`r`.
        slice_lattice_index: :math:`[L:A] = 2^s`.
        mod_2_kernel_dimension: :math:`\dim_{\mathbb F_2}(A/2L) = r - s`.
        slice_lattice_basis_matrix: A basis of :math:`A`, as columns.
        slice_lattice_vectors: That basis, as
            :class:`AlgebraicCablingCoordinates`.

    Raises:
        ValueError: If the ranks and index are inconsistent.

    Examples:
        See :func:`algebraic_concordance_lattice`.
    """

    level: Integer
    generators: tuple
    jump_arguments: tuple = field(repr=False)
    jump_matrix: object = field(repr=False)
    signature_kernel_basis_matrix: object = field(repr=False)
    signature_kernel_vectors: tuple = field(repr=False)
    inert_pairs: tuple = field(repr=False)
    parity_matrix: object = field(repr=False)
    restricted_parity_matrix: object = field(repr=False)
    signature_kernel_rank: Integer = Integer(0)
    parity_rank: Integer = Integer(0)
    slice_lattice_rank: Integer = Integer(0)
    slice_lattice_index: Integer = Integer(1)
    mod_2_kernel_dimension: Integer = Integer(0)
    slice_lattice_basis_matrix: object = field(default=None, repr=False)
    slice_lattice_vectors: tuple = field(default=(), repr=False)

    def __post_init__(self):
        level = _validated_integer(self.level, "level")
        if level < 1:
            raise ValueError(f"level must be >= 1. Got {level}.")
        sig_rank = _validated_integer(
            self.signature_kernel_rank, "signature_kernel_rank"
        )
        par_rank = _validated_integer(self.parity_rank, "parity_rank")
        slice_rank = _validated_integer(
            self.slice_lattice_rank, "slice_lattice_rank"
        )
        slice_index = _validated_integer(
            self.slice_lattice_index, "slice_lattice_index"
        )
        mod2_dim = _validated_integer(
            self.mod_2_kernel_dimension, "mod_2_kernel_dimension"
        )
        if (
            sig_rank < 0
            or par_rank < 0
            or par_rank > sig_rank
            or slice_rank != sig_rank
            or mod2_dim != sig_rank - par_rank
        ):
            raise ValueError("Inconsistent lattice rank invariants.")
        if slice_index != Integer(2) ** par_rank:
            raise ValueError(
                f"slice_lattice_index must equal 2^{par_rank}. Got {slice_index}."
            )
        object.__setattr__(self, "level", level)
        object.__setattr__(self, "signature_kernel_rank", sig_rank)
        object.__setattr__(self, "parity_rank", par_rank)
        object.__setattr__(self, "slice_lattice_rank", slice_rank)
        object.__setattr__(self, "slice_lattice_index", slice_index)
        object.__setattr__(self, "mod_2_kernel_dimension", mod2_dim)


def _vector_to_coordinates(generators, column_vector):
    """Convert an integer column vector in ``generators`` to coordinates."""
    items = [
        (gen, Integer(coeff))
        for gen, coeff in zip(generators, column_vector)
        if coeff != 0
    ]
    return AlgebraicCablingCoordinates(
        coordinates=tuple(sorted(items)),
        expanded_terms=(),
    )


def algebraic_concordance_lattice(generators_or_level):
    r"""Compute the saturated signature kernel :math:`L` and slice lattice :math:`A`.

    ``generators_or_level`` may be either a positive integer divisibility level
    ``N`` (selecting :func:`divisibility_level_generators`) or an explicit
    iterable of ``(M, p, q)`` triples.

    Args:
        generators_or_level: A positive integer level ``N``, or a sequence of
            ``(M, p, q)`` triples.

    Returns:
        AlgebraicConcordanceLatticeResult: The lattices :math:`L` and
        :math:`A`.

    Raises:
        TypeError: If the argument is neither an integer nor a sequence.
        ValueError: If a generator is not a triple ``(M, p, q)``, or the level
            is not positive.
        ArithmeticError: If an internal consistency check fails.

    Examples:
        At level ``30`` the signature kernel is spanned by the README knot
        ``J``, which has order two, so the slice lattice is spanned by
        ``2J``::

            sage: from gaknot import algebraic_concordance_lattice
            sage: lattice = algebraic_concordance_lattice(30)
            sage: len(lattice.generators), lattice.signature_kernel_rank, lattice.parity_rank
            (9, 1, 1)
            sage: lattice.slice_lattice_index
            2
            sage: lattice.signature_kernel_vectors[0].terms
            ((1, (1, 2, 3)), (1, (1, 2, 5)), (1, (1, 3, 5)), (-1, (1, 5, 6)), (1, (5, 2, 3)))
            sage: lattice.slice_lattice_vectors[0].terms
            ((2, (1, 2, 3)), (2, (1, 2, 5)), (2, (1, 3, 5)), (-2, (1, 5, 6)), (2, (5, 2, 3)))
            sage: algebraic_concordance_lattice(12).signature_kernel_rank
            0
    """
    if _is_integer(generators_or_level):
        level = _validated_integer(generators_or_level, "level")
        generators = divisibility_level_generators(level)
    else:
        if not isinstance(generators_or_level, (list, tuple)):
            raise TypeError(
                "generators_or_level must be an integer level N or a sequence "
                "of (M, p, q) triples."
            )
        normalized_set = set()
        for triple in generators_or_level:
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise ValueError(
                    "Each generator must be a triple (M, p, q)."
                )
            normalized_set.add(normalize_cabling_generator(*triple))
        normalized = sorted(normalized_set)
        generators = tuple(normalized)
        level = (
            Integer(lcm([M * p * q for M, p, q in generators]))
            if generators
            else Integer(1)
        )

    num_gens = len(generators)
    if num_gens == 0:
        empty_zz = _immutable_matrix(matrix(ZZ, 0, 0))
        empty_gf2 = _immutable_matrix(matrix(GF(2), 0, 0))
        return AlgebraicConcordanceLatticeResult(
            level=level,
            generators=(),
            jump_arguments=(),
            jump_matrix=empty_zz,
            signature_kernel_basis_matrix=empty_zz,
            signature_kernel_vectors=(),
            inert_pairs=(),
            parity_matrix=empty_gf2,
            restricted_parity_matrix=empty_gf2,
            signature_kernel_rank=Integer(0),
            parity_rank=Integer(0),
            slice_lattice_rank=Integer(0),
            slice_lattice_index=Integer(1),
            mod_2_kernel_dimension=Integer(0),
            slice_lattice_basis_matrix=empty_zz,
            slice_lattice_vectors=(),
        )

    jump_dicts = [dict(_cached_cabled_torus_jumps(*t)) for t in generators]
    if _is_integer(generators_or_level):
        jump_arguments = tuple(
            QQ(i) / level for i in range(1, (int(level) + 1) // 2)
        )
    else:
        arg_set = {
            arg
            for jd in jump_dicts
            for arg in jd.keys()
            if 0 < arg < QQ(1) / 2
        }
        jump_arguments = tuple(sorted(arg_set))

    J = _immutable_matrix(
        matrix(
            ZZ,
            len(jump_arguments),
            num_gens,
            [
                [jd.get(arg, Integer(0)) for jd in jump_dicts]
                for arg in jump_arguments
            ],
        )
    )

    # J.right_kernel() over ZZ returns the saturated integer kernel L.
    # Its basis_matrix() has basis vectors as rows; transpose so columns are
    # basis vectors in the generator basis.
    B_rows = J.right_kernel().basis_matrix()
    B = _immutable_matrix(B_rows.transpose())
    r = Integer(B.ncols())

    # Verify saturation of the integer kernel basis when r > 0.
    if r > 0:
        snf_diag = B_rows.elementary_divisors()[: int(r)]
        if any(div != 1 for div in snf_diag):
            raise ArithmeticError(
                f"Integer kernel basis is not saturated: elementary divisors {snf_diag}."
            )

    supports_by_gen = {t: frozenset(cyclotomic_support(*t)) for t in generators}
    supported_ds = sorted(
        {d for t in generators for d in supports_by_gen[t]}
    )
    primes = sorted(
        {ell for t in generators for ell in generator_prime_divisors(*t)}
    )
    inert_pairs = tuple(
        (d, ell)
        for d in supported_ds
        for ell in primes
        if relative_prime_decomposition(d, ell).is_inert
    )

    P = _immutable_matrix(
        matrix(
            GF(2),
            len(inert_pairs),
            num_gens,
            [
                [
                    cyclotomic_scalar_valuation(*t, d, ell)
                    if d in supports_by_gen[t]
                    else 0
                    for t in generators
                ]
                for d, ell in inert_pairs
            ],
        )
    )

    restricted_P = _immutable_matrix(P * B.change_ring(GF(2)))
    s = Integer(restricted_P.rank())

    # Lift the binary parity kernel to a full-rank sublattice of Z^r:
    # generate the preimage by integer lifts of ker(restricted_P) together with
    # 2*I_r, then reduce to an r x r Hermite basis U.
    if r == 0:
        A_basis = _immutable_matrix(matrix(ZZ, num_gens, 0))
    else:
        ker_mod2 = restricted_P.right_kernel().basis_matrix().change_ring(ZZ)
        two_identity = 2 * identity_matrix(ZZ, r)
        generators_in_L = ker_mod2.stack(two_identity)
        hnf = generators_in_L.echelon_form()
        U = hnf[: int(r), :]
        if abs(U.det()) != Integer(2) ** s:
            raise ArithmeticError(
                f"Expected slice sublattice index 2^{s}={2**s}, got |det(U)|={abs(U.det())}."
            )
        A_basis = _immutable_matrix(B * U.transpose())

    L_vectors = tuple(
        _vector_to_coordinates(generators, B.column(col))
        for col in range(int(r))
    )
    A_vectors = tuple(
        _vector_to_coordinates(generators, A_basis.column(col))
        for col in range(int(r))
    )

    return AlgebraicConcordanceLatticeResult(
        level=level,
        generators=generators,
        jump_arguments=jump_arguments,
        jump_matrix=J,
        signature_kernel_basis_matrix=B,
        signature_kernel_vectors=L_vectors,
        inert_pairs=inert_pairs,
        parity_matrix=P,
        restricted_parity_matrix=restricted_P,
        signature_kernel_rank=r,
        parity_rank=s,
        slice_lattice_rank=r,
        slice_lattice_index=Integer(2) ** s,
        mod_2_kernel_dimension=r - s,
        slice_lattice_basis_matrix=A_basis,
        slice_lattice_vectors=A_vectors,
    )
