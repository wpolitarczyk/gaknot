r"""Character orbits for cyclic covers of a torus knot ``T(p,q)``.

For ``r`` dividing ``p``, we encode a character on

``H_1(Sigma_r(T(p,q))) = (ZZ/qZZ)^(r-1)``

by a cyclic sequence ``a_0, ..., a_{r-1}`` in ``ZZ/qZZ``.  The sequence is
obtained by choosing the Alexander-module generator ``x_0``, following its
deck-transformation orbit ``x_j = t^j x_0``, and recording

``a_j = q * chi(x_j)  (mod q)``.

When ``r=p``, this is the orbit appearing in Proposition 3.3 of
Conway--Kim--Politarczyk [CKP23]_ and, after changing its letter from ``a`` to ``b``,
in Yanagida's formulas for twisted Blanchfield pairings [Y26]_.  The same entries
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
and on its deck translates.  The companion phase arguments are sums of
these exact ``Q/Z`` values over the cycles of the meridian.
"""

from dataclasses import dataclass

from sage.all import Integer, QQ, ZZ, gcd, matrix

from gaknot.utils.utility import (
    alexander_polynomial_torus_knot,
    mod_one,
    validated_exact_rational,
)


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
    value = validated_exact_rational(value, name)
    if not (q * value).is_integer():
        raise ValueError(
            f"{name} must define a q-torsion element of Q/Z."
        )
    return QQ(mod_one(value))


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

    value = validated_exact_rational(value, name)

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
    value = validated_exact_rational(value, name)
    return QQ(mod_one(value))


def torus_cover_smith_data(p, q, cover_degree):
    """Return ``(companion, diagonal, left_change, factor_rows)`` for ``T(p,q)``.

    Uses the companion-matrix presentation ``C^(N mod pq) - I`` of
    ``H_1(Sigma_N(T(p,q)); Z)``, where ``1`` in ``Z[t]/(Delta_{p,q}(t))`` is
    identified with ``q_Q(mu_Q^(-p) eta)``.  ``factor_rows`` lists
    ``(factor, row_index)`` for nontrivial diagonal entries (``factor != 1``)
    sorted with free factors ``0`` first, matching
    :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.

    Note that ``left_change`` depends on Sage's ``smith_form()`` basis choice.

    Args:
        p: First torus parameter, greater than one.
        q: Second torus parameter, greater than one and coprime to ``p``.
        cover_degree: The branched-cover degree ``N >= 2``.

    Returns:
        tuple: The companion matrix ``C``, the Smith diagonal of
        ``C^(N mod pq) - I``, the left change of basis ``L`` with
        ``L (C^N - I) R`` diagonal, and the ``(factor, row_index)`` pairs.

    Raises:
        TypeError: If a parameter is not an integer.
        ValueError: If ``p`` and ``q`` are not coprime or a parameter is out
            of range.
    """
    p = _validated_torus_parameter(p, "p")
    q = _validated_torus_parameter(q, "q")
    if gcd(p, q) != 1:
        raise ValueError("p and q must be relatively prime.")
    if isinstance(cover_degree, bool) or not isinstance(cover_degree, (int, Integer)):
        raise TypeError("cover_degree must be an integer.")
    cover_degree = Integer(cover_degree)
    if cover_degree < 1:
        raise ValueError("cover_degree must be >= 1.")

    delta = alexander_polynomial_torus_knot(p, q)
    degree = delta.degree()
    coefficients = delta.list()
    companion = matrix(ZZ, degree, degree)
    for row in range(degree - 1):
        companion[row + 1, row] = 1
    for row in range(degree):
        companion[row, degree - 1] = -coefficients[row]

    # Every root of Delta_{p,q} is a (p*q)-th root of unity, so C^(p*q) = I.
    n_mod = Integer(cover_degree) % (Integer(p) * Integer(q))
    presentation = companion ** n_mod - matrix.identity(ZZ, degree)
    diagonal, left_change, _ = presentation.smith_form()
    factor_rows = [
        (diagonal[index, index], index)
        for index in range(degree)
        if diagonal[index, index] != 1
    ]
    factor_rows.sort(key=lambda entry: entry[0])
    return companion, diagonal, left_change, tuple(factor_rows)


_DERIVE_ORBIT = object()


@dataclass(frozen=True)
class TorusCharacterOrbit:
    r"""A character in both Smith-generator and deck-orbit coordinates.

    Args:
        p: First torus-knot parameter.
        q: Order of the character roots and second torus-knot parameter.
        generator_values: Images in ``Q/Z`` of the ``r-1`` Smith generators,
            in the order used by
            :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.
        a_values: Integer representatives of ``q*chi(x_j)`` for
            ``j=0,...,r-1``. Derived from the Smith values when omitted.
        cover_degree: Divisor ``r`` of ``p``, defaulting to ``p``.

    Supplied entries must agree modulo ``q`` with the orbit in the fixed
    Smith basis. The zero-sum condition alone only checks the determinant.
    Use :func:`torus_character_orbit` to construct one from Smith values.

    Examples:
        ::

            sage: from gaknot import TorusCharacterOrbit
            sage: orbit = TorusCharacterOrbit(2, 3, (1/3,))
            sage: orbit
            TorusCharacterOrbit(p=2, q=3, generator_values=(1/3,), a_values=(2, 1), cover_degree=2)
            sage: orbit.phase_arguments
            (2/3, 1/3)
    """

    p: object
    q: object
    generator_values: tuple
    a_values: tuple = _DERIVE_ORBIT
    cover_degree: object = None

    def __setstate__(self, state):
        """Revalidate saved orbits, defaulting pre-divisor covers to degree p.

        Legacy state lacks cover_degree. Calling the constructor restores
        that default and checks the stored deck orbit against the Smith
        coordinates for both old and current records.
        """
        self.__init__(**state)

    def __post_init__(self):
        p = _validated_torus_parameter(self.p, "p")
        q = _validated_torus_parameter(self.q, "q")
        if gcd(p, q) != 1:
            raise ValueError("p and q must be relatively prime.")

        r = _divisor_cover_degree(p, self.cover_degree)
        generator_values = _divisor_character_values(p, q, r, self.generator_values)

        # Use the same Smith basis as character transport. The zero-sum
        # condition alone does not identify a character.
        orbit = torus_pattern_phase_orbit(p, q, r, generator_values)
        if orbit.smith_factors != (q,) * (r - 1):
            raise ArithmeticError("Unexpected Smith form for the divisor cover of T(p,q).")
        expected = tuple(Integer(q * phase) for phase in orbit.phase_arguments)
        if sum(expected) % q:
            raise ArithmeticError("The computed deck orbit does not sum to zero.")

        if self.a_values is not _DERIVE_ORBIT:
            if not isinstance(self.a_values, (tuple, list)):
                raise TypeError("a_values must be a tuple or list.")
            if len(self.a_values) != r:
                raise ValueError(f"a_values must contain exactly r={int(r)} entries.")
            for index, value in enumerate(self.a_values):
                if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                    raise TypeError(f"a_values[{index}] must be an integer.")
            if sum(self.a_values) % q:
                raise ValueError("The orbit entries must sum to zero modulo q.")
            if tuple(value % q for value in self.a_values) != expected:
                raise ValueError("a_values disagree with the Smith generator_values.")

        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "generator_values", generator_values)
        object.__setattr__(self, "a_values", expected)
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
    order used by
    :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.
    Evaluating
    ``generator_values`` on that tuple produces ``phase_arguments[j]`` in
    ``Q/Z``.  Each entry describes one sheet. A closed lift can traverse
    several sheets before returning to its starting point.

    The class is intentionally more general than :class:`TorusCharacterOrbit`:
    the cover degree need not divide ``p``, the Smith factors need not all be
    ``q``, and only an initial part of the full deck orbit may be requested.
    Build it with :func:`torus_pattern_phase_orbit`; the constructor only
    validates the fields.

    Attributes:
        p: First torus parameter, the cable winding number.
        q: Second torus parameter.
        cover_degree: Degree of the satellite branched cover.
        orbit_length: Number of translates ``x_0, ..., x_(orbit_length-1)``.
        smith_factors: The nontrivial Smith factors of one pattern copy.
        generator_values: The character values on those Smith generators.
        smith_coordinates: The Smith coordinates of each translate ``x_j``.
        phase_arguments: The values ``chi(x_j)`` in ``[0, 1)``.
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

    Args:
        p: First torus parameter, greater than one.
        q: Second torus parameter, greater than one and coprime to ``p``.
        generator_values: Exact images of the ``r-1`` Smith generators in
            ``Q/Z``.
        cover_degree: The divisor ``r >= 2`` of ``p``, defaulting to ``p``.

    Returns:
        TorusCharacterOrbit: The orbit, whose integer entries are obtained
        by multiplying rational lifts of ``chi(x_j)`` by ``q`` and reducing
        modulo ``q``.

    Raises:
        TypeError: The parameter or coordinate types are invalid.
        ValueError: The parameters, degree, dimension or q-torsion
            condition are incompatible.

    Examples:
        The three-fold cover of ``T(3,4)`` has homology ``(Z/4Z)^2``::

            sage: from gaknot import torus_character_orbit
            sage: orbit = torus_character_orbit(3, 4, (1/4, 1/4))
            sage: orbit.a_values, orbit.phase_arguments
            ((2, 1, 1), (1/2, 1/4, 1/4))
    """
    return TorusCharacterOrbit(p, q, generator_values, cover_degree=cover_degree)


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
    meridian, the class used by [BCP-II]_, Theorem 4.19 is

    ``x_0 = q_Q(mu^(-p) eta)``.

    The torus-knot Alexander module is represented in the power basis of its
    Alexander polynomial, where ``x_0`` is the first basis vector and the deck
    transformation is the companion matrix ``C``.  Thus ``t^j x_0`` is
    represented by ``C^j e_0``.  The left Smith transformation for
    ``C^cover_degree-I`` converts this vector to the public Smith coordinates
    used by :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`
    and :class:`~gaknot.invariants.character.Character`.

    Args:
        p: First torus parameter and cable winding number.
        q: Second torus parameter, relatively prime to ``p``.
        cover_degree: Degree of the satellite branched cover.
        generator_values: Character values on one copy of the pattern layer,
            in the sorted Smith order exposed by ``BranchedCoverHomology``.
        orbit_length: Number of consecutive translates beginning with
            ``x_0``.  The default returns the full ``cover_degree``-term orbit
            needed to compute all companion cycle sums.

    Returns:
        TorusPatternPhaseOrbit: An immutable record containing the Smith
        factors, the coordinate vector of every requested translate, and its
        exact character value in ``Q/Z``.

    Raises:
        TypeError: If a parameter or value has the wrong type.
        ValueError: If the parameters are not coprime, the number of values
            differs from the number of Smith factors, or a value is
            incompatible with its factor.

    This function does not guess an infection curve for an arbitrary
    satellite.  It implements the distinguished curve in the standard torus
    pattern used by GA-knot cabling descriptions.

    Examples:
        The ``(2,5)`` pattern on the four-fold cover has one Smith factor
        ``5``; the phases alternate between the two sheets of each cycle::

            sage: from gaknot import torus_pattern_phase_orbit
            sage: orbit = torus_pattern_phase_orbit(2, 5, 4, (1/5,))
            sage: orbit.smith_factors, orbit.smith_coordinates
            ((5,), ((-1,), (-4,), (-1,), (1,)))
            sage: orbit.phase_arguments
            (4/5, 1/5, 4/5, 1/5)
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

    companion, _, left_change, factor_rows = torus_cover_smith_data(
        p, q, cover_degree
    )
    degree = companion.nrows()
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

    n_steps = int(orbit_length)
    for step in range(n_steps):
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
        if step + 1 < n_steps:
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
