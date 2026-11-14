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
    _is_integer,
    _validated_integer,
    collect_coordinate_mapping,
    cyclotomic_scalar_valuation,
    cyclotomic_support,
    generator_prime_divisors,
    normalize_cabling_generator,
    relative_prime_decomposition,
)
from gaknot.invariants.signature import SignatureFunction


ALGEBRAIC_CONCORDANCE_CRITERION_VERSION = "levine-landherr-hasse-v1"


@dataclass(frozen=True)
class CablingExpansionTerm:
    r"""One uncollected cabling stage extracted from a GA-knot component.

    ``original_p`` is the longitudinal winding parameter as written in the
    knot's cable sequence and is the factor that multiplies the outer winding
    accumulator ``M`` for deeper companion layers.  The emitted generator key
    ``(M, p, q)`` sorts the torus pair as ``p = min(original_p, original_q)``
    and ``q = max(original_p, original_q)``.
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
        """Return the normalized generator triple ``(M, p, q)``."""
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

    """

    coordinates: tuple = ()
    expanded_terms: tuple = ()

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
        """Construct collected coordinates from a dict or pair sequence."""
        mapping = collect_coordinate_mapping(terms_or_mapping)
        return cls(
            coordinates=tuple(mapping.items()),
            expanded_terms=(),
        )


    @classmethod
    def from_knot(cls, knot):
        """Extract collected coordinates and expansion provenance from a knot."""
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
        """Return the coefficient of ``(M, min(p,q), max(p,q))``."""
        key = normalize_cabling_generator(M, p, q)
        for triple, coeff in self.coordinates:
            if triple == key:
                return coeff
        return Integer(0)

    def cable(self, k):
        r"""Apply the cabling operator :math:`\Psi_k(e_{M;p,q}) = e_{kM;p,q}`."""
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
        if not isinstance(other, AlgebraicCablingCoordinates):
            raise TypeError(
                "Can only add another AlgebraicCablingCoordinates object."
            )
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

    def __sub__(self, other):
        if not isinstance(other, AlgebraicCablingCoordinates):
            raise TypeError(
                "Can only subtract another AlgebraicCablingCoordinates object."
            )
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
        _is_integer(left)
        and isinstance(right, (list, tuple))
        and len(right) == 3
        and all(_is_integer(x) for x in right)
    ):
        return True
    if (
        _is_integer(right)
        and isinstance(left, (list, tuple))
        and len(left) == 3
        and all(_is_integer(x) for x in left)
    ):
        return True
    return False


def algebraic_cabling_coordinates(knot_or_terms):
    r"""Return the immutable :class:`AlgebraicCablingCoordinates` of ``knot_or_terms``.

    Accepts:

    * a :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot` instance;
    * an existing :class:`AlgebraicCablingCoordinates` instance;
    * a raw knot description ``[(sign, [(p_1, q_1), ...]), ...]``; or
    * a coordinate dictionary ``{(M, p, q): c, ...}`` or sequence of
      ``(c, (M, p, q))`` / ``((M, p, q), c)`` pairs (including empty ``[]`` or
      ``{}``).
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
        if _looks_like_coordinate_sequence(knot_or_terms):
            return AlgebraicCablingCoordinates.from_terms(knot_or_terms)
        return _extract_coordinates_from_description(knot_or_terms)

    raise TypeError(
        "Expected a GeneralizedAlgebraicKnot, AlgebraicCablingCoordinates, "
        "knot description, or coordinate collection."
    )


@lru_cache(maxsize=None)
def _cached_cabled_torus_jumps(M, p, q):
    """Return the sparse jump items ``((location, weight), ...)`` for ``(M,p,q)``."""
    M, p, q = normalize_cabling_generator(M, p, q)
    base_sig = LT_signature_torus_knot(p, q)
    cabled_sig = reparametrize(base_sig, M) if M > 1 else base_sig
    return tuple(sorted(cabled_sig.jumps_counter.items()))


def signature_from_cabling_coordinates(knot_or_terms):
    r"""Compute the exact :class:`SignatureFunction` from collected coordinates.

    Because formally cancelling cabling stages disappear when coordinates are
    collected, computing jumps from ``coordinates`` avoids redundant jump
    expansions while remaining mathematically identical to ``knot.signature()``.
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
        arg = QQ(self.argument)
        if not (0 <= arg < 1):
            raise ValueError("Witness argument must lie in [0, 1).")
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








# ---------------------------------------------------------------------------
# Divisibility-level relation lattices (Step 8)
# ---------------------------------------------------------------------------
