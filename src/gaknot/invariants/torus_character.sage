#!/usr/bin/env sage -python

r"""Character orbits for cyclic covers of a torus knot ``T(p,q)``.

For ``r`` dividing ``p``, we encode a character on

``H_1(Sigma_r(T(p,q))) = (ZZ/qZZ)^(r-1)``

by a cyclic sequence ``a_0, ..., a_{r-1}`` in ``ZZ/qZZ``.  The sequence is
obtained by choosing the Alexander-module generator ``x_0``, following its
deck-transformation orbit ``x_j = t^j x_0``, and recording

``a_j = q * chi(x_j)  (mod q)``.

When ``r=p``, this is the orbit appearing in Proposition 3.3 of
Conway--Kim--Politarczyk and, after changing its letter from ``a`` to ``b``,
in Yanagida's formulas for twisted Blanchfield pairings.  The same entries
also determine the phase shifts ``a_j/q`` in the divisible-winding branch of
the metabelian satellite formula.

The public homology and character classes use a Smith-normal-form basis,
whereas the orbit is most naturally described in the companion basis of the
Alexander polynomial.  This module performs that basis conversion once and
returns an immutable record.  Keeping it separate prevents the twisted
Alexander and twisted-signature implementations from silently developing
different orbit conventions.

The second public factory, :func:`torus_pattern_phase_orbit`, uses the same
companion and Smith bases for an arbitrary cyclic-cover degree.  It evaluates
a character on the class of ``mu^(-p) eta`` for the standard ``(p,q)`` cable
and on its deck translates.  These exact ``Q/Z`` values are the phase
arguments in the divisible branch of BCP-II, Theorem 4.19.  In the
nondivisible branch, the corrected formula evaluates the character on closed
lifts, i.e. on sums of these values over residue classes modulo
``gcd(cover_degree,p)``; see :mod:`gaknot.invariants.character_transport`.
"""

from dataclasses import dataclass

from sage.all import Integer, QQ, ZZ, gcd, matrix

from gaknot.utils.utility import alexander_polynomial_torus_knot
from gaknot.utils.utility import mod_one


def _validated_torus_parameter(value, name):
    """Return an integer torus parameter and reject booleans and small values."""
    if isinstance(value, bool) or not isinstance(value, (int, Integer)):
        raise TypeError(f"{name} must be an integer.")
    value = Integer(value)
    if value <= 1:
        raise ValueError(f"{name} must be greater than one.")
    return value


def _validated_character_value(value, q, name):
    r"""Normalize one exact ``q``-torsion character value to ``[0,1)``."""
    # Accept Python and Sage exact numbers, but deliberately reject floating
    # point input.  Turning a binary float into a large exact rational would
    # obscure whether a purported root of unity is really exact.
    if isinstance(value, (bool, float, complex, str)) or value is None:
        raise TypeError(f"{name} must be an exact rational number.")
    try:
        value = QQ(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an exact rational number.") from None

    if not (q * value).is_integer():
        raise ValueError(
            f"{name} must define a q-torsion element of Q/Z."
        )
    return value - value.floor()


def _validated_cover_degree(value):
    """Return an exact cyclic-cover degree greater than one."""

    if isinstance(value, bool) or not isinstance(value, (int, Integer)):
        raise TypeError("cover_degree must be an integer.")
    value = Integer(value)
    if value <= 1:
        raise ValueError("cover_degree must be greater than one.")
    return value


def _divisor_cover_degree(p, cover_degree):
    """Default to p and require a nontrivial divisor of the winding."""
    r = p if cover_degree is None else _validated_cover_degree(cover_degree)
    if p % r:
        raise ValueError(
            f"Formula requires character on the {p}-fold cover or a cover "
            f"whose degree divides {p}. Got N={r}."
        )
    return r


def _divisor_character_values(p, q, r, generator_values):
    """Validate the r-1 Smith coordinates before computing a deck orbit."""
    if not isinstance(generator_values, (tuple, list)):
        raise TypeError("generator_values must be a tuple or list.")
    if len(generator_values) != r - 1:
        dimension = "p" if r == p else "r"
        raise ValueError(
            f"generator_values must contain exactly {dimension}-1={r - 1} entries."
        )
    return tuple(
        _validated_character_value(value, q, f"generator_values[{index}]")
        for index, value in enumerate(generator_values)
    )


def _validated_orbit_length(value, cover_degree):
    """Return a positive initial-orbit length no larger than the cover."""

    if isinstance(value, bool) or not isinstance(value, (int, Integer)):
        raise TypeError("orbit_length must be an integer.")
    value = Integer(value)
    if value <= 0 or value > cover_degree:
        raise ValueError(
            "orbit_length must lie between one and cover_degree."
        )
    return value


def _validated_smith_character_value(value, modulus, name):
    r"""Validate a character value for one public Smith coordinate.

    Positive ``modulus`` represents a cyclic summand ``Z/modulus``.  A zero
    modulus represents a free summand and must receive zero because
    :class:`Character` models only a character on the torsion subgroup.
    """

    if isinstance(value, (bool, float, complex, str)) or value is None:
        raise TypeError(f"{name} must be an exact rational number.")
    try:
        value = QQ(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an exact rational number.") from None

    if modulus == 0:
        if value != 0:
            raise ValueError(
                f"{name} must vanish on a torsion-free Smith summand."
            )
    elif not (modulus * value).is_integer():
        raise ValueError(
            f"{name} is incompatible with the Smith factor {modulus}."
        )
    return QQ(mod_one(value))


def _validated_phase_argument(value, name):
    """Return an exact representative in ``[0,1)`` for a value in ``Q/Z``."""

    if isinstance(value, (bool, float, complex, str)) or value is None:
        raise TypeError(f"{name} must be an exact rational number.")
    try:
        value = QQ(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an exact rational number.") from None
    return QQ(mod_one(value))


@dataclass(frozen=True)
class TorusCharacterOrbit:
    r"""A character in both Smith-generator and deck-orbit coordinates.

    Args:
        p: First torus-knot parameter.
        q: Order of the character roots and second torus-knot parameter.
        generator_values: Images in ``Q/Z`` of the ``r-1`` Smith generators,
            in the order used by :class:`BranchedCoverHomology`.
        a_values: Integer representatives of ``q*chi(x_j)`` for
            ``j=0,...,r-1``.
        cover_degree: Divisor ``r`` of ``p``, defaulting to ``p``.

    ``a_values`` are normalized to ``0,...,q-1``.  They necessarily sum to
    zero modulo ``q``; this is both the consistency relation for the deck
    orbit and the determinant condition required by Yanagida's representation.
    """

    p: object
    q: object
    generator_values: tuple
    a_values: tuple
    cover_degree: object = None

    def __post_init__(self):
        p = _validated_torus_parameter(self.p, "p")
        q = _validated_torus_parameter(self.q, "q")
        if gcd(p, q) != 1:
            raise ValueError("p and q must be relatively prime.")

        r = _divisor_cover_degree(p, self.cover_degree)
        generator_values = _divisor_character_values(p, q, r, self.generator_values)

        if not isinstance(self.a_values, (tuple, list)):
            raise TypeError("a_values must be a tuple or list.")
        if len(self.a_values) != r:
            raise ValueError(f"a_values must contain exactly r={int(r)} entries.")

        normalized_a = []
        for index, value in enumerate(self.a_values):
            if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                raise TypeError(f"a_values[{index}] must be an integer.")
            normalized_a.append(Integer(value) % q)
        normalized_a = tuple(normalized_a)

        if sum(normalized_a, Integer(0)) % q != 0:
            raise ValueError("The orbit entries must sum to zero modulo q.")

        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "generator_values", generator_values)
        object.__setattr__(self, "a_values", normalized_a)
        object.__setattr__(self, "cover_degree", r)

    @property
    def phase_arguments(self):
        r"""Return the exact arguments ``a_j/q`` of the satellite phases."""
        return tuple(QQ(value) / self.q for value in self.a_values)


@dataclass(frozen=True)
class TorusPatternPhaseOrbit:
    r"""Deck orbit of the distinguished class for a standard torus cable.

    Regard ``T(p,q)`` as the pattern of a ``(p,q)`` cable and let ``eta`` be
    the core of the complementary solid torus.  Its winding is ``p``.  The
    commutator element ``mu^(-p) eta`` determines a class ``x_0`` in the
    Alexander module, and its deck translates are ``x_j=t^j x_0``.

    ``smith_coordinates[j]`` gives ``x_j`` in precisely the one-copy Smith
    order used by :class:`BranchedCoverHomology`.  Evaluating
    ``generator_values`` on that tuple produces ``phase_arguments[j]`` in
    ``Q/Z``.  These are the arguments of the roots of unity occurring in the
    companion terms of BCP-II, Theorem 4.19.

    The class is intentionally more general than :class:`TorusCharacterOrbit`:
    the cover degree need not divide ``p``, the Smith factors need not all be
    ``q``, and only an initial part of the full deck orbit may be requested.
    """

    p: object
    q: object
    cover_degree: object
    orbit_length: object
    smith_factors: tuple
    generator_values: tuple
    smith_coordinates: tuple
    phase_arguments: tuple

    def __post_init__(self):
        p = _validated_torus_parameter(self.p, "p")
        q = _validated_torus_parameter(self.q, "q")
        if gcd(p, q) != 1:
            raise ValueError("p and q must be relatively prime.")
        cover_degree = _validated_cover_degree(self.cover_degree)
        orbit_length = _validated_orbit_length(
            self.orbit_length,
            cover_degree,
        )

        if not isinstance(self.smith_factors, (tuple, list)):
            raise TypeError("smith_factors must be a tuple or list.")
        smith_factors = []
        for index, factor in enumerate(self.smith_factors):
            if isinstance(factor, bool) or not isinstance(
                factor,
                (int, Integer),
            ):
                raise TypeError(f"smith_factors[{index}] must be an integer.")
            factor = Integer(factor)
            if factor < 0 or factor == 1:
                raise ValueError(
                    "Smith factors must be zero or greater than one."
                )
            smith_factors.append(factor)
        smith_factors = tuple(smith_factors)

        if not isinstance(self.generator_values, (tuple, list)):
            raise TypeError("generator_values must be a tuple or list.")
        if len(self.generator_values) != len(smith_factors):
            raise ValueError(
                "generator_values and smith_factors must have equal length."
            )
        generator_values = tuple(
            _validated_smith_character_value(
                value,
                smith_factors[index],
                f"generator_values[{index}]",
            )
            for index, value in enumerate(self.generator_values)
        )

        if not isinstance(self.smith_coordinates, (tuple, list)):
            raise TypeError("smith_coordinates must be a tuple or list.")
        if len(self.smith_coordinates) != orbit_length:
            raise ValueError(
                "smith_coordinates must contain orbit_length vectors."
            )
        normalized_coordinates = []
        for deck_power, coordinate_vector in enumerate(
            self.smith_coordinates
        ):
            if not isinstance(coordinate_vector, (tuple, list)):
                raise TypeError(
                    f"smith_coordinates[{deck_power}] must be a tuple or list."
                )
            if len(coordinate_vector) != len(smith_factors):
                raise ValueError(
                    "Every Smith-coordinate vector must have one entry per "
                    "Smith factor."
                )
            normalized_vector = []
            for coordinate in coordinate_vector:
                if isinstance(coordinate, bool) or not isinstance(
                    coordinate,
                    (int, Integer),
                ):
                    raise TypeError("Smith coordinates must be integers.")
                normalized_vector.append(Integer(coordinate))
            normalized_coordinates.append(tuple(normalized_vector))
        normalized_coordinates = tuple(normalized_coordinates)

        if not isinstance(self.phase_arguments, (tuple, list)):
            raise TypeError("phase_arguments must be a tuple or list.")
        if len(self.phase_arguments) != orbit_length:
            raise ValueError(
                "phase_arguments must contain orbit_length entries."
            )
        phase_arguments = tuple(
            _validated_phase_argument(
                argument,
                f"phase_arguments[{index}]",
            )
            for index, argument in enumerate(self.phase_arguments)
        )

        # The record is public and constructible, so verify rather than merely
        # trust that its displayed phases are evaluations of its coordinates.
        expected_arguments = tuple(
            QQ(mod_one(sum(
                (
                    value * coordinate
                    for value, coordinate in zip(
                        generator_values,
                        coordinate_vector,
                    )
                ),
                QQ(0),
            )))
            for coordinate_vector in normalized_coordinates
        )
        if phase_arguments != expected_arguments:
            raise ValueError(
                "phase_arguments do not evaluate the supplied Smith "
                "coordinates."
            )

        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "cover_degree", cover_degree)
        object.__setattr__(self, "orbit_length", orbit_length)
        object.__setattr__(self, "smith_factors", smith_factors)
        object.__setattr__(self, "generator_values", generator_values)
        object.__setattr__(
            self,
            "smith_coordinates",
            normalized_coordinates,
        )
        object.__setattr__(self, "phase_arguments", phase_arguments)

    @property
    def deck_powers(self):
        """Return the exponents ``0,...,orbit_length-1`` of the deck action."""

        return tuple(Integer(index) for index in range(int(self.orbit_length)))

    @property
    def distinguished_element_coordinates(self):
        r"""Return the Smith coordinates of ``q_Q(mu_Q^(-p) eta)``."""

        return self.smith_coordinates[0]


def torus_character_orbit(p, q, generator_values, cover_degree=None):
    r"""Evaluate a Smith-basis character on the deck orbit for ``T(p,q)``.

    The cover degree ``r`` defaults to ``p`` and must divide it. Passing from
    the p-fold cover to the r-fold cover identifies x_j with x_(j+r).
    The sum relation becomes (p/r) times the sum of the r generators.
    Since p/r is a unit modulo q, the group is (Z/q)^(r-1), even for
    composite r. Its Smith basis comes from the original knot T(p,q).

    Return a :class:`TorusCharacterOrbit` with integer entries q*chi(x_j).
    """
    p = _validated_torus_parameter(p, "p")
    q = _validated_torus_parameter(q, "q")
    if gcd(p, q) != 1:
        raise ValueError("p and q must be relatively prime.")
    r = _divisor_cover_degree(p, cover_degree)
    values = _divisor_character_values(p, q, r, generator_values)

    # Use the same C^r-I presentation and left Smith transformation as the
    # cable phases, including when r is a proper divisor of p.
    phases = torus_pattern_phase_orbit(p, q, r, values)
    if phases.smith_factors != (q,) * int(r - 1):
        raise ArithmeticError("Unexpected Smith form for the divisor cover of T(p,q).")
    a_values = tuple(Integer(q * phase) for phase in phases.phase_arguments)
    if sum(a_values) % q:
        raise ArithmeticError("The computed deck orbit does not sum to zero.")
    return TorusCharacterOrbit(p, q, values, a_values, cover_degree=r)


def torus_pattern_phase_orbit(
    p,
    q,
    cover_degree,
    generator_values,
    orbit_length=None,
):
    r"""Evaluate a character on the standard cable class and its translates.

    Let ``T(p,q)`` be the pattern in the standard ``(p,q)``-cabling
    construction.  With ``eta`` the infection curve and ``mu`` a pattern
    meridian, the class used by BCP-II, Theorem 4.19 is

    ``x_0 = q_Q(mu^(-p) eta)``.

    The torus-knot Alexander module is represented in the power basis of its
    Alexander polynomial, where ``x_0`` is the first basis vector and the deck
    transformation is the companion matrix ``C``.  Thus ``t^j x_0`` is
    represented by ``C^j e_0``.  The left Smith transformation for
    ``C^cover_degree-I`` converts this vector to the public Smith coordinates
    used by :class:`BranchedCoverHomology` and :class:`Character`.

    Args:
        p: First torus parameter and cable winding number.
        q: Second torus parameter, relatively prime to ``p``.
        cover_degree: Degree of the satellite branched cover.
        generator_values: Character values on one copy of the pattern layer,
            in the sorted Smith order exposed by ``BranchedCoverHomology``.
        orbit_length: Number of consecutive translates beginning with
            ``x_0``.  The default returns the full ``cover_degree``-term orbit;
            Theorem 4.19's nondivisible branch requests only
            ``gcd(cover_degree,p)`` terms.

    Returns:
        An immutable :class:`TorusPatternPhaseOrbit` containing the Smith
        factors, the coordinate vector of every requested translate, and its
        exact character value in ``Q/Z``.

    This function does not guess an infection curve for an arbitrary
    satellite.  It implements the distinguished curve in the standard torus
    pattern used by GA-knot cabling descriptions.
    """

    p = _validated_torus_parameter(p, "p")
    q = _validated_torus_parameter(q, "q")
    if gcd(p, q) != 1:
        raise ValueError("p and q must be relatively prime.")
    cover_degree = _validated_cover_degree(cover_degree)
    if orbit_length is None:
        orbit_length = cover_degree
    orbit_length = _validated_orbit_length(orbit_length, cover_degree)
    if not isinstance(generator_values, (tuple, list)):
        raise TypeError("generator_values must be a tuple or list.")

    # This is the same companion presentation used in the branched-homology
    # implementation.  Sharing it is essential: the phase evaluation must not
    # quietly choose a different Alexander-module generator or Smith basis.
    delta = alexander_polynomial_torus_knot(p, q)
    degree = delta.degree()
    coefficients = delta.list()
    companion = matrix(ZZ, degree, degree)
    for row in range(degree - 1):
        companion[row + 1, row] = 1
    for row in range(degree):
        companion[row, degree - 1] = -coefficients[row]

    presentation = (
        companion ** cover_degree - matrix.identity(ZZ, degree)
    )
    diagonal, left_change, _ = presentation.smith_form()

    # BranchedCoverHomology removes unit factors and sorts the remaining
    # factors inside a layer.  Smith form already has a canonical order in the
    # finite cases most often used here, but free factors are diagonal zeros
    # and the explicit sorting moves them to the front.  Carry the original
    # row index along with each factor so character coordinates and the left
    # Smith transformation remain aligned even in that case.
    factor_rows = [
        (diagonal[index, index], index)
        for index in range(degree)
        if diagonal[index, index] != 1
    ]
    factor_rows.sort(key=lambda entry: entry[0])
    smith_factors = tuple(factor for factor, _ in factor_rows)
    smith_row_indices = tuple(index for _, index in factor_rows)

    if len(generator_values) != len(smith_factors):
        raise ValueError(
            "generator_values must contain exactly one entry per nontrivial "
            f"Smith factor ({len(smith_factors)} required)."
        )
    normalized_values = tuple(
        _validated_smith_character_value(
            value,
            smith_factors[index],
            f"generator_values[{index}]",
        )
        for index, value in enumerate(generator_values)
    )

    coordinate_vectors = []
    phase_arguments = []
    orbit_vector = matrix(ZZ, degree, 1)
    orbit_vector[0, 0] = 1

    for _ in range(int(orbit_length)):
        all_smith_coordinates = left_change * orbit_vector
        public_coordinates = tuple(
            Integer(all_smith_coordinates[row_index, 0])
            for row_index in smith_row_indices
        )
        coordinate_vectors.append(public_coordinates)
        phase_arguments.append(QQ(mod_one(sum(
            (
                value * coordinate
                for value, coordinate in zip(
                    normalized_values,
                    public_coordinates,
                )
            ),
            QQ(0),
        ))))
        orbit_vector = companion * orbit_vector

    return TorusPatternPhaseOrbit(
        p=p,
        q=q,
        cover_degree=cover_degree,
        orbit_length=orbit_length,
        smith_factors=smith_factors,
        generator_values=normalized_values,
        smith_coordinates=tuple(coordinate_vectors),
        phase_arguments=tuple(phase_arguments),
    )
