#!/usr/bin/env sage -python

r"""Computational ingredients from Conway--Kim--Politarczyk.

This module implements the finite calculations in Sections 3 and 5.1 of
Anthony Conway, Min Hoon Kim, and Wojciech Politarczyk,
*Non-slice linear combinations of iterated torus knots* [CKP23]_.

For a character on the ``r``-fold branched cover of ``T(p,q)`` with
``p=mr``, the divisor-cover extension of Proposition 3.2 gives

.. math::

    c_1 \longmapsto A_r(t)^q,
    \qquad
    c_2 \longmapsto
        t^m\,\operatorname{diag}(\zeta_q^{a_0},\ldots,
                               \zeta_q^{a_{r-1}}).

The shift satisfies ``A_r(t)^r=t I``, so both sides of the group relation
are ``t^(mq) I``. For ``r=p`` the rational representatives agree with the
expressions in Proposition 3.3 and Corollary 3.4. They give twisted first
homology orders up to units for a nonzero character. For the trivial
character multiply the exterior torsion by ``t-1`` and the surgery torsion
by ``(t-1)^2`` to recover those orders (notes/ga-torsion.tex, Proposition 4).

The :class:`CKPTorusKnotData` record retains every one of these intermediate
objects.  This is intentional: a paper-reconstruction notebook should be able
to display and audit the matrices and determinants, not only the final
rational function.

The second part of the module implements the paper's ``s``-levels for a
signed sum of iterated torus knots with common first cabling parameter ``p``.
The level record preserves expanded summands as well as their formal signed
multiplicities.  Consequently a cancellation such as
``T(p,q) # -T(p,q)`` is visible both before and after collection.

This is not an implementation of the complete proof of Theorem 5.1.  In
particular, it does not construct equivariant linking forms, invariant
metabolizers, graph anti-isometries, or Witt classes.  The records here cover
the exact matrix, polynomial, root-support, and cabling-level calculations on
which that later layer will build.
"""

from collections import Counter
from dataclasses import dataclass, field

from sage.all import (
    CyclotomicField,
    Integer,
    PolynomialRing,
    gcd,
    identity_matrix,
    matrix,
)

from gaknot.invariants.torus_character import (
    TorusCharacterOrbit,
    torus_character_orbit,
)


def _immutable(matrix_value):
    """Mark a Sage matrix immutable before storing it in a frozen record."""
    matrix_value.set_immutable()
    return matrix_value


def _validate_positive_torus_character(knot, character):
    r"""Validate the common domain of the CKP torus-knot formulas.

    The character coordinates are meaningful only in the Smith basis of the
    supplied knot.  Comparing the complete structural descriptions permits an
    independently constructed but equivalent knot object, while rejecting a
    character belonging to a different torus knot with coincidentally similar
    homology.
    """
    from gaknot.core.gaknot import GeneralizedAlgebraicKnot
    from gaknot.invariants.character import Character

    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError(
            "knot must be a GeneralizedAlgebraicKnot object."
        )
    if not isinstance(character, Character):
        raise TypeError(f"Expected a Character object, got {type(character)}.")
    if knot.is_negative_torus_knot():
        raise NotImplementedError(
            "CKP invariants for negative torus knots not yet implemented."
        )
    if not knot.is_positive_torus_knot():
        raise ValueError("Knot must be a positive torus knot T(p,q).")

    _, cable_description = knot.description[0]
    p, q = cable_description[0]
    homology = character.homology
    if homology.knot != knot:
        raise ValueError(
            "Character must be defined on the homology of the supplied knot."
        )

    return p, q


def _divisor_orbit(knot, character):
    """Read the unique torus layer in the supplied cover's Smith basis."""
    p, q = _validate_positive_torus_character(knot, character)
    restricted = character.restrict_to_layer(0, 0)
    if len(restricted) != 1:
        raise ValueError("Expected a single-copy torus-knot layer.")
    generator_values = restricted[0]
    return torus_character_orbit(
        p, q, generator_values, cover_degree=character.homology.cover_degree
    )


@dataclass(frozen=True)
class CKPRootMultiplicity:
    r"""Multiplicity at a root of unity of order dividing ``modulus``.

    ``exponent`` denotes the root ``zeta_modulus^exponent``, with
    ``modulus = (p/r) q`` for the divisor-cover formula. Positive
    ``multiplicity`` means a zero, a negative value means a pole, and zero
    records complete cancellation.  Retaining poles is important for trivial
    characters: the displayed twisted-Alexander representatives are rational
    functions and should not silently be treated as polynomials.

    Attributes:
        modulus: The order ``(p/r) q`` of the ambient root of unity.
        exponent: The exponent of ``zeta_modulus``, reduced modulo
            ``modulus``.
        multiplicity: The order of vanishing; negative for a pole.

    Examples:
        ::

            sage: from gaknot.invariants.ckp import CKPRootMultiplicity
            sage: root = CKPRootMultiplicity(6, 8, -1)
            sage: root
            CKPRootMultiplicity(modulus=6, exponent=2, multiplicity=-1)
            sage: root.root_order, root.kind
            (3, 'pole')
    """

    modulus: object
    exponent: object
    multiplicity: object

    def __post_init__(self):
        for name in ("modulus", "exponent", "multiplicity"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                raise TypeError(f"{name} must be an integer.")

        modulus = Integer(self.modulus)
        if modulus <= 1:
            raise ValueError("modulus must be greater than one.")

        object.__setattr__(self, "modulus", modulus)
        object.__setattr__(self, "exponent", Integer(self.exponent) % modulus)
        object.__setattr__(self, "multiplicity", Integer(self.multiplicity))

    @property
    def root_order(self):
        """Return the multiplicative order of ``zeta_modulus^exponent``."""
        if self.exponent == 0:
            return Integer(1)
        return self.modulus // gcd(self.modulus, self.exponent)

    @property
    def kind(self):
        """Classify the divisor coefficient as ``zero``, ``pole``, or ``cancelled``."""
        if self.multiplicity > 0:
            return "zero"
        if self.multiplicity < 0:
            return "pole"
        return "cancelled"


@dataclass(frozen=True)
class CKPTorusKnotData:
    r"""Proposition 3.2 matrices and their twisted-Alexander consequences.

    Args:
        orbit: A
            :class:`~gaknot.invariants.torus_character.TorusCharacterOrbit`
            encoding the character ``chi_a`` on ``H_1(Sigma_r(T(p,q)))``.

    All matrices live in ``Q(zeta_q)(t)`` and are immutable.  The fields
    ``fox_numerator_determinant`` and ``fox_denominator_determinant`` are the
    two determinants in equation (12) of the paper.  Their quotient is the
    exterior torsion representative. We use ``(-1)^(r-1)/(t-1)`` for the
    surgery factor, agreeing with Corollary 3.4 at ``r=p``. For the trivial
    character these are rational torsions with poles at 1.  Build it with
    :func:`ckp_torus_knot_data`.

    Attributes:
        p: First torus parameter.
        q: Second torus parameter, the order of the character's roots.
        r: The cover degree, a divisor of ``p``.
        m: The quotient ``p / r``.
        coefficient_field: ``Q(zeta_q)``.
        polynomial_ring: ``Q(zeta_q)[t]``.
        function_field: ``Q(zeta_q)(t)``.
        t: The generator of :attr:`polynomial_ring`.
        zeta: The primitive root ``zeta_q``.
        A: The shift matrix ``A_r(t)`` with ``A_r(t)^r = t I``.
        c1_image: The image ``A_r(t)^q`` of ``c_1``.
        c2_image: The image ``t^m diag(zeta_q^a_j)`` of ``c_2``.
        fox_numerator_matrix: The Fox matrix of the numerator.
        fox_numerator_determinant: Its determinant.
        fox_denominator_determinant: The determinant of the denominator.
        exterior_twisted_alexander: The exterior torsion representative.
        zero_surgery_twisted_alexander: The zero-surgery representative.
        exterior_root_multiplicities: One
            :class:`CKPRootMultiplicity` per ``((p/r) q)``-th root of unity
            for the exterior.
        zero_surgery_root_multiplicities: The same for the zero surgery.

    Examples:
        See :func:`ckp_torus_knot_data`.
    """

    orbit: TorusCharacterOrbit
    p: object = field(init=False)
    q: object = field(init=False)
    r: object = field(init=False)
    m: object = field(init=False)
    coefficient_field: object = field(init=False, repr=False)
    polynomial_ring: object = field(init=False, repr=False)
    function_field: object = field(init=False, repr=False)
    t: object = field(init=False, repr=False)
    zeta: object = field(init=False, repr=False)
    A: object = field(init=False, repr=False)
    c1_image: object = field(init=False, repr=False)
    c2_image: object = field(init=False, repr=False)
    fox_numerator_matrix: object = field(init=False, repr=False)
    fox_numerator_determinant: object = field(init=False, repr=False)
    fox_denominator_determinant: object = field(init=False, repr=False)
    exterior_twisted_alexander: object = field(init=False, repr=False)
    zero_surgery_twisted_alexander: object = field(init=False, repr=False)
    exterior_root_multiplicities: tuple = field(init=False)
    zero_surgery_root_multiplicities: tuple = field(init=False)

    def __post_init__(self):
        if not isinstance(self.orbit, TorusCharacterOrbit):
            raise TypeError("orbit must be a TorusCharacterOrbit object.")

        p = self.orbit.p
        q = self.orbit.q
        r = self.orbit.cover_degree
        m = p // r
        coefficient_field = CyclotomicField(q)
        zeta = coefficient_field.gen()
        polynomial_ring = PolynomialRing(coefficient_field, "t")
        function_field = polynomial_ring.fraction_field()
        t = function_field.gen()

        # This is A_r(t) from equation (8): it cyclically shifts the standard
        # basis and multiplies the vector wrapping from the final coordinate
        # back to the first by t.  Hence A^r=tI.
        A = matrix(function_field, r, r)
        for row in range(r - 1):
            A[row, row + 1] = 1
        A[r - 1, 0] = t

        # Proposition 3.2 gives these images after a simultaneous conjugation.
        # Conjugation does not change either determinant used by Fox calculus.
        c1_image = A ** q
        c2_image = t ** m * matrix.diagonal(
            function_field,
            [zeta ** coordinate for coordinate in self.orbit.a_values],
        )

        # The torus-knot group has relator c1^p c2^(-q).  Check its image at
        # construction time so a convention error cannot contaminate the
        # subsequent determinant formulas.
        identity = identity_matrix(function_field, r)
        if c1_image ** p != c2_image ** q:
            raise ArithmeticError("The CKP matrices do not satisfy c1^p=c2^q.")
        if A ** r != t * identity:
            raise ArithmeticError("The shift matrix does not satisfy A^r=tI.")

        # Fox differentiation of c1^p c2^(-q) with respect to c1 gives
        # 1+c1+...+c1^(p-1). Since gcd(q,r)=1, the permutation in c1
        # is a single r-cycle, so det(I-c1)=1-t^q. The geometric sum
        # has determinant det(I-c1^p)/det(I-c1), even for short orbits.
        fox_numerator_matrix = identity
        power = identity
        for _ in range(1, p):
            power = power * c1_image
            fox_numerator_matrix = fox_numerator_matrix + power
        fox_numerator_determinant = fox_numerator_matrix.det()
        expected_numerator = (1 - t ** (m * q)) ** r / (1 - t ** q)
        if fox_numerator_determinant != expected_numerator:
            raise ArithmeticError(
                "The Fox numerator determinant disagrees with the geometric sum."
            )

        # Deleting the c2 column in the Fox formula contributes det(c2-I) in
        # the denominator. Its diagonal entries give the product below.
        fox_denominator_determinant = (c2_image - identity).det()
        expected_denominator = function_field.one()
        for coordinate in self.orbit.a_values:
            expected_denominator *= t ** m * zeta ** coordinate - 1
        if fox_denominator_determinant != expected_denominator:
            raise ArithmeticError(
                "The Fox denominator determinant disagrees with the diagonal product."
            )

        exterior = fox_numerator_determinant / fox_denominator_determinant
        zero_surgery = (-1) ** (r - 1) * exterior / (t - 1)

        exterior_roots = self._root_divisor(m, q, self.orbit.a_values, False)
        surgery_roots = self._root_divisor(m, q, self.orbit.a_values, True)

        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "coefficient_field", coefficient_field)
        object.__setattr__(self, "polynomial_ring", polynomial_ring)
        object.__setattr__(self, "function_field", function_field)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "zeta", zeta)
        object.__setattr__(self, "A", _immutable(A))
        object.__setattr__(self, "c1_image", _immutable(c1_image))
        object.__setattr__(self, "c2_image", _immutable(c2_image))
        object.__setattr__(
            self,
            "fox_numerator_matrix",
            _immutable(fox_numerator_matrix),
        )
        object.__setattr__(
            self,
            "fox_numerator_determinant",
            fox_numerator_determinant,
        )
        object.__setattr__(
            self,
            "fox_denominator_determinant",
            fox_denominator_determinant,
        )
        object.__setattr__(self, "exterior_twisted_alexander", exterior)
        object.__setattr__(
            self,
            "zero_surgery_twisted_alexander",
            zero_surgery,
        )
        object.__setattr__(
            self,
            "exterior_root_multiplicities",
            exterior_roots,
        )
        object.__setattr__(
            self,
            "zero_surgery_root_multiplicities",
            surgery_roots,
        )

    @staticmethod
    def _root_divisor(m, q, a_values, zero_surgery):
        r"""Return the divisor at every ``mq``-th root of unity.

        At t=zeta_(mq)^k the numerator contributes r. The factor 1-t^q
        removes one copy when m divides k. Each factor t^m*zeta_q^a-1
        removes one when k=-a modulo q, and surgery removes one at 1.
        """
        counts = Counter(a_values)
        r = len(a_values)
        result = []
        for exponent in range(m * q):
            multiplicity = r - counts[(-exponent) % q]
            if exponent % m == 0:
                multiplicity -= 1
            if zero_surgery and exponent == 0:
                multiplicity -= 1
            result.append(CKPRootMultiplicity(m * q, exponent, multiplicity))
        return tuple(result)

    @property
    def relation_holds(self):
        """Return the directly verified torus-group relation."""
        return self.c1_image ** self.p == self.c2_image ** self.q

    @property
    def exterior_zero_support(self):
        """Return zeros of the divisor-cover extension of Proposition 3.3.

        Returns:
            tuple: The :class:`CKPRootMultiplicity` entries with positive
            multiplicity.
        """
        return tuple(
            root
            for root in self.exterior_root_multiplicities
            if root.multiplicity > 0
        )

    @property
    def zero_surgery_zero_support(self):
        """Return zeros of the divisor-cover extension of Corollary 3.4."""
        return tuple(
            root
            for root in self.zero_surgery_root_multiplicities
            if root.multiplicity > 0
        )

    @property
    def exterior_pole_support(self):
        """Return poles of the fixed exterior representative."""
        return tuple(
            root
            for root in self.exterior_root_multiplicities
            if root.multiplicity < 0
        )

    @property
    def zero_surgery_pole_support(self):
        """Return poles of the fixed zero-surgery representative."""
        return tuple(
            root
            for root in self.zero_surgery_root_multiplicities
            if root.multiplicity < 0
        )


def ckp_torus_knot_data(knot, character):
    r"""Build divisor-cover matrices, Fox determinants and signed root tables.

    Args:
        knot: A single positive torus knot ``T(p,q)``.
        character: A :class:`~gaknot.invariants.character.Character` on its
            ``r``-fold cover, ``r >= 2`` dividing ``p``.

    Returns:
        CKPTorusKnotData: An immutable record over ``Q(zeta_q)(t)``.
        Root tables use modulus ``(p/r)q``, including cancelled roots.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: The knot, cover degree or character is incompatible.
        NotImplementedError: A negative torus knot was supplied.

    Examples:
        The relation ``c_1^p = c_2^q`` holds for the images of the
        generators, and the Fox determinants give the exterior torsion::

            sage: from gaknot import BranchedCoverHomology, Character, GeneralizedAlgebraicKnot
            sage: from gaknot.invariants.ckp import ckp_torus_knot_data
            sage: trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
            sage: chi = Character(BranchedCoverHomology(trefoil, 2), [[[1/3]]])
            sage: data = ckp_torus_knot_data(trefoil, chi)
            sage: data.orbit.a_values, data.relation_holds
            ((2, 1), True)
            sage: data.A
            [0 1]
            [t 0]
            sage: data.fox_numerator_determinant, data.fox_denominator_determinant
            (-t^3 + 1, t^2 + t + 1)
            sage: data.exterior_twisted_alexander, data.zero_surgery_twisted_alexander
            (-t + 1, 1)
            sage: data.exterior_zero_support
            (CKPRootMultiplicity(modulus=3, exponent=0, multiplicity=1),)

        The trivial character leaves poles at ``t = 1``::

            sage: H = BranchedCoverHomology(trefoil, 2)
            sage: ckp_torus_knot_data(trefoil, Character(H, [[[0]]])).zero_surgery_pole_support
            (CKPRootMultiplicity(modulus=3, exponent=0, multiplicity=-2),)
    """
    orbit = _divisor_orbit(knot, character)
    return CKPTorusKnotData(orbit)


def zero_surgery_twisted_alexander_torus_knot(knot, character):
    r"""Return the zero-surgery torsion of a positive torus knot in F(t).

    The knot and character have the domain and validation errors of
    :func:`~gaknot.invariants.twisted_alexander.twisted_alexander_torus_knot`.
    Every cyclic degree ``r >= 2`` is allowed, including nondivisor degrees
    outside the CKP matrix interface.  The filling factor is
    ``(-1)^(r-1)/(t-1)``.

    Args:
        knot: A single positive torus knot ``T(p,q)``.
        character: A character on its ``r``-fold cover, ``r >= 2``.

    Returns:
        The zero-surgery torsion in ``F(t)``.

    Examples:
        ::

            sage: from gaknot import BranchedCoverHomology, Character, GeneralizedAlgebraicKnot
            sage: from gaknot.invariants.ckp import zero_surgery_twisted_alexander_torus_knot
            sage: K = GeneralizedAlgebraicKnot.torus_knot(3, 4)
            sage: chi = Character(BranchedCoverHomology(K, 3), [[[1/4, 1/4]]])
            sage: zero_surgery_twisted_alexander_torus_knot(K, chi).denominator()
            1
    """
    from gaknot.invariants.twisted_alexander import twisted_alexander_torus_knot, _meridian_det

    exterior = twisted_alexander_torus_knot(knot, character)
    return exterior / _meridian_det(character, exterior.parent().gen())


@dataclass(frozen=True)
class CKPLevelTerm:
    r"""One expanded torus-knot summand in an ``s``-level.

    ``source_component`` and ``source_layer`` identify exactly where the term
    came from in the original GA-knot description.  ``root_modulus`` records
    the modulus ``p^(s+1) q`` in the root-separation calculation in the proof
    of Proposition 5.4.

    Attributes:
        sign: ``+1`` or ``-1``, the sign of the source summand.
        p: The common first cabling parameter.
        q: The second parameter of the torus summand ``T(p, q)``.
        source_component: Index of the source summand.
        source_layer: Index of the source cabling pair, innermost first.
        root_modulus: ``p^(s+1) q``.
    """

    sign: object
    p: object
    q: object
    source_component: object
    source_layer: object
    root_modulus: object

    def __post_init__(self):
        integer_fields = (
            "sign",
            "p",
            "q",
            "source_component",
            "source_layer",
            "root_modulus",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                raise TypeError(f"{name} must be an integer.")
            object.__setattr__(self, name, Integer(value))
        if self.sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1.")
        if self.p <= 1 or self.q <= 1 or gcd(self.p, self.q) != 1:
            raise ValueError("p and q must be coprime integers greater than one.")
        if self.source_component < 0 or self.source_layer < 0:
            raise ValueError("source indices must be nonnegative.")
        if self.root_modulus <= 1:
            raise ValueError("root_modulus must be greater than one.")


@dataclass(frozen=True)
class CKPCableLevel:
    r"""The expanded and collected data for one CKP ``s``-level.

    Built by :func:`ckp_cable_levels`.

    Attributes:
        s: The level, counted from the outermost cabling layer.
        p: The common first cabling parameter.
        substitution_power: ``p^s``.
        terms: The expanded :class:`CKPLevelTerm` objects.
        signed_multiplicities: ``(q, coefficient)`` pairs collecting the
            signed terms by ``q``; a level cancels formally when every
            coefficient is zero.
    """

    s: object
    p: object
    substitution_power: object
    terms: tuple
    signed_multiplicities: tuple

    def __post_init__(self):
        for name in ("s", "p", "substitution_power"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                raise TypeError(f"{name} must be an integer.")
            object.__setattr__(self, name, Integer(value))
        if self.s < 0:
            raise ValueError("s must be nonnegative.")
        if self.p <= 1:
            raise ValueError("p must be greater than one.")
        if self.substitution_power != self.p ** self.s:
            raise ValueError("substitution_power must equal p^s.")
        if not isinstance(self.terms, tuple) or not all(
            isinstance(term, CKPLevelTerm) for term in self.terms
        ):
            raise TypeError("terms must be a tuple of CKPLevelTerm objects.")
        if not isinstance(self.signed_multiplicities, tuple):
            raise TypeError("signed_multiplicities must be a tuple.")

        normalized_multiplicities = []
        for idx, entry in enumerate(self.signed_multiplicities):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError(f"signed_multiplicities[{idx}] must be a pair (q, coeff).")
            q_val, coeff_val = entry
            if (
                isinstance(q_val, bool)
                or isinstance(coeff_val, bool)
                or not isinstance(q_val, (int, Integer))
                or not isinstance(coeff_val, (int, Integer))
            ):
                raise TypeError(f"signed_multiplicities[{idx}] entries must be integers.")
            normalized_multiplicities.append((Integer(q_val), Integer(coeff_val)))
        normalized_multiplicities = tuple(normalized_multiplicities)

        seen_sources = set()
        expected_by_q = {}
        for term in self.terms:
            if term.p != self.p:
                raise ValueError("Every level term must use the level's common p.")
            if term.root_modulus != (self.p ** (self.s + 1)) * term.q:
                raise ValueError(
                    "Each term's root_modulus must equal p^(s+1) * q."
                )
            source_key = (term.source_component, term.source_layer)
            if source_key in seen_sources:
                raise ValueError(
                    f"Duplicate source (component, layer) {source_key} in level."
                )
            seen_sources.add(source_key)
            expected_by_q[term.q] = (
                expected_by_q.get(term.q, Integer(0)) + term.sign
            )
        expected_multiplicities = tuple(
            (q, expected_by_q[q]) for q in sorted(expected_by_q)
        )
        if normalized_multiplicities != expected_multiplicities:
            raise ValueError(
                "signed_multiplicities must be the sorted signed collection "
                "of terms."
            )
        object.__setattr__(self, "signed_multiplicities", normalized_multiplicities)

    @property
    def is_formally_zero(self):
        """Return whether all torus summands cancel with their inverses."""
        return all(coefficient == 0 for _, coefficient in self.signed_multiplicities)

    @property
    def root_moduli(self):
        """Return the distinct root moduli appearing before cancellation."""
        return tuple(sorted({term.root_modulus for term in self.terms}))


def ckp_cable_levels(knot):
    r"""Return all nonempty CKP ``s``-levels of a GA-knot description.

    Every cabling pair must have the same first parameter ``p``, as in the
    family ``T(p,q_1; ...; p,q_l)`` studied in Section 5.  Levels are indexed
    from the outermost layer (``s = 0``, ``source_layer = len(sequence) - 1``)
    inward (``source_layer = len(sequence) - 1 - s``), with
    ``substitution_power = p^s`` and ``root_modulus = p^(s+1) * q``.  If a
    component has length at most ``s``, its contribution to level ``s`` is the
    unknot and is omitted.  Levels at and above the maximum cable length are
    implicitly empty and are not returned.

    Args:
        knot: A :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot` whose
            cabling pairs all share one common first parameter ``p``.

    Returns:
        A tuple of :class:`CKPCableLevel` objects ordered by ``s = 0, 1, ...``.

    Raises:
        TypeError: If ``knot`` is not a ``GeneralizedAlgebraicKnot``.
        ValueError: If the cabling pairs do not share a single ``p``.

    Examples:
        For ``T(3,2; 3,19) # -T(3,19)`` the outer level cancels and the inner
        level keeps ``T(3,2)``::

            sage: from gaknot import GeneralizedAlgebraicKnot
            sage: from gaknot.invariants.ckp import ckp_cable_levels
            sage: J = GeneralizedAlgebraicKnot([(1, [(3, 2), (3, 19)]), (-1, [(3, 19)])])
            sage: [(level.s, level.signed_multiplicities, level.is_formally_zero) for level in ckp_cable_levels(J)]
            [(0, ((19, 0),), True), (1, ((2, 1),), False)]
            sage: [level.root_moduli for level in ckp_cable_levels(J)]
            [(57,), (18,)]
    """
    from gaknot.core.gaknot import GeneralizedAlgebraicKnot

    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError("knot must be a GeneralizedAlgebraicKnot object.")

    description = knot.description
    common_p = Integer(description[0][1][0][0])
    for component_index, (_, sequence) in enumerate(description):
        for layer_index, (p, _) in enumerate(sequence):
            if p != common_p:
                raise ValueError(
                    "Every cabling layer must use the same first parameter p; "
                    f"component {component_index}, layer {layer_index} uses {p} "
                    f"instead of {common_p}."
                )

    maximum_length = max(len(sequence) for _, sequence in description)
    levels = []
    for s in range(maximum_length):
        terms = []
        coefficient_by_q = {}
        for component_index, (sign, sequence) in enumerate(description):
            if len(sequence) <= s:
                continue
            source_layer = len(sequence) - 1 - s
            p, q = sequence[source_layer]
            term = CKPLevelTerm(
                sign=sign,
                p=p,
                q=q,
                source_component=component_index,
                source_layer=source_layer,
                root_modulus=Integer(p) ** (s + 1) * Integer(q),
            )
            terms.append(term)
            coefficient_by_q[Integer(q)] = (
                coefficient_by_q.get(Integer(q), Integer(0)) + sign
            )

        signed_multiplicities = tuple(
            (q, coefficient_by_q[q]) for q in sorted(coefficient_by_q)
        )
        levels.append(CKPCableLevel(
            s=s,
            p=common_p,
            substitution_power=common_p ** s,
            terms=tuple(terms),
            signed_multiplicities=signed_multiplicities,
        ))
    return tuple(levels)
