r"""Primary character spaces of finite branched-cover homology.

Section 6 of notes/ga-twisted-sliceness.tex splits the search for a
metabolizer by primes: for a finite group ``H = H_1(Sigma_n K)`` with
primary decomposition ``H = ⊕_q H_q``, an invariant metabolizer is a sum
of invariant primary metabolizers, and every character of prime-power
order is supported on a single ``H_q``. Each prime can therefore be
treated separately.

This module records the characters of one ``H_q`` in the *structural*
basis of :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`,
never in a canonical Smith form,
because the twisted order depends on the marked character (note,
Section 7, "Coordinates"). For structural factors ``Z/d_i``, the
``q``-primary part is ``⊕_i Z/q^(v_q(d_i))`` over the positions with
``q | d_i``. A character killed by ``q^a`` takes the generator values

    x_i = k_i / gcd(d_i, q^a) = k_i / q^min(v_q(d_i), a)   (mod 1)

on those positions and zero elsewhere.

When the order ``|H_q|`` is not a square, ``H_q`` has no metabolizer and
the knot is not slice (note, Section 6). Otherwise ``|H_q| = q^(2 kappa)``,
and a metabolizer of ``H_q`` has order ``q^kappa``.

:class:`DeckAction` records the deck generator ``s``, induced by a positive
meridian with ``s[c] = [mu c mu^(-1)]`` (note, Section 2), as an integer
matrix on the same structural coordinates. It acts on characters by
``chi -> chi o s^(-1)`` (note, Section 6).

Orbit reduction (note, Section 7). Multiplying a character by a unit
modulo its order preserves its kernel and applies a Galois automorphism
to the phase field, and a deck translate conjugates the representation.
Neither changes the square verdict, so each cyclic character subgroup,
and each deck orbit of such subgroups, needs one twisted computation.
:func:`canonical_generator` picks the generator with lexicographically
least values on ``H_q``; for order ``q`` it is the line representative
whose first nonzero numerator is one.
"""

from dataclasses import dataclass, field
from itertools import product as cartesian_product

from sage.all import (
    GF,
    Integer,
    PolynomialRing,
    QQ,
    VectorSpace,
    ZZ,
    gcd,
    identity_matrix,
    inverse_mod,
    is_prime,
    lcm,
    matrix,
    prod,
    Zmod,
)

from gaknot.invariants.H1_branched_cover import (
    BranchedCoverHomology,
    BranchedCoverHomologyElement,
)
from gaknot.invariants.character import Character, character_from_flat_values
from gaknot.invariants.torus_character import torus_cover_smith_data
from gaknot.utils.utility import mod_one


def _is_integer(value):
    """Return whether ``value`` is an integer but not a Python boolean."""
    return not isinstance(value, bool) and isinstance(value, (int, Integer))


def _validated_finite_homology(homology):
    """Return ``homology`` after checking its type and that it is finite.

    Raises:
        TypeError: The argument is not a BranchedCoverHomology.
        ValueError: The group has a free summand.
    """
    if not isinstance(homology, BranchedCoverHomology):
        raise TypeError(f"Expected a BranchedCoverHomology object, got {type(homology)}.")
    if homology.betti_number != 0:
        raise ValueError(
            "H_1 of the branched cover must be finite; it is for every "
            "prime-power cover degree (note, Section 2)."
        )
    return homology


def homology_order(homology):
    """Return ``|H_1(Sigma_n K)|`` for a finite branched-cover homology group.

    Args:
        homology: A :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.

    Returns:
        Integer: The order of the group.

    Raises:
        TypeError: The argument is not a BranchedCoverHomology.
        ValueError: The group has a free summand.

    Examples:
        ::

            sage: from gaknot import BranchedCoverHomology, GeneralizedAlgebraicKnot, homology_order
            sage: K = GeneralizedAlgebraicKnot.torus_knot(2, 3) + GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: homology_order(BranchedCoverHomology(K, 2))
            15
    """
    homology = _validated_finite_homology(homology)
    return prod((Integer(d) for d in homology.all_invariant_factors), Integer(1))


def character_order(character):
    """Return the exact order of a character, the lcm of its value denominators.

    Args:
        character: A :class:`~gaknot.invariants.character.Character`.

    Returns:
        Integer: The order of ``character`` in the character group.

    Raises:
        TypeError: The argument is not a Character.

    Examples:
        ::

            sage: from gaknot import BranchedCoverHomology, Character, GeneralizedAlgebraicKnot, character_order
            sage: K = GeneralizedAlgebraicKnot.torus_knot(2, 3) + GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: character_order(Character(BranchedCoverHomology(K, 2), [[[1/3]], [[2/5]]]))
            15
    """
    if not isinstance(character, Character):
        raise TypeError(f"Expected a Character object, got {type(character)}.")
    return Integer(lcm([QQ(value).denominator() for value in character.values] or [1]))


@dataclass(frozen=True)
class PrimaryCharacterSpace:
    r"""Characters of the ``q``-primary part ``H_q`` in structural coordinates.

    ``indices`` lists the structural positions ``i`` with ``q | d_i`` and
    ``exponents`` the corresponding ``v_q(d_i)``, so that
    ``H_q = ⊕ Z/q^exponents[j]``. Characters are described by integer
    numerators ``k_j``, one per entry of ``indices``, at a chosen level ``a``:
    the value at ``indices[j]`` is ``k_j / q^min(exponents[j], a)``.

    The characters of order dividing ``q`` form the vector space
    ``F_q^rank``; :meth:`character_from_vector` and
    :meth:`vector_from_character` identify the two descriptions.

    Attributes:
        homology: The finite branched-cover homology group.
        prime: The prime ``q``.
        indices: The structural positions ``i`` with ``q | d_i``.
        exponents: The valuations ``v_q(d_i)`` at those positions.

    Examples:
        The three-fold cover of ``T(3,4)`` has ``H_2 = (Z/4Z)^2``::

            sage: from gaknot import BranchedCoverHomology, GeneralizedAlgebraicKnot, PrimaryCharacterSpace
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: space = PrimaryCharacterSpace(H, 2)
            sage: space.indices, space.exponents
            ((0, 1), (2, 2))
            sage: space.rank, space.exponent, space.half_rank
            (2, 2, 2)
            sage: space.character([1, 1], level=2)
            Character(values=[1/4, 1/4])
            sage: space.character_from_vector([1, 1])
            Character(values=[1/2, 1/2])
    """

    homology: BranchedCoverHomology
    prime: Integer
    indices: tuple = field(init=False)
    exponents: tuple = field(init=False)

    def __post_init__(self):
        homology = _validated_finite_homology(self.homology)
        if not _is_integer(self.prime) or not is_prime(self.prime):
            raise ValueError(f"prime must be a prime integer, got {self.prime!r}.")
        prime = Integer(self.prime)
        indices, exponents = [], []
        for index, modulus in enumerate(homology.all_invariant_factors):
            valuation = Integer(modulus).valuation(prime)
            if valuation > 0:
                indices.append(index)
                exponents.append(valuation)
        if not indices:
            raise ValueError(f"The prime {prime} does not divide |H_1|.")
        object.__setattr__(self, "prime", prime)
        object.__setattr__(self, "indices", tuple(indices))
        object.__setattr__(self, "exponents", tuple(Integer(e) for e in exponents))

    # ------------------------------------------------------------------
    # Group invariants
    # ------------------------------------------------------------------

    @property
    def cover_degree(self):
        """Return the cyclic degree n of the underlying branched cover."""
        return self.homology.cover_degree

    @property
    def rank(self):
        """Return the number of cyclic factors of H_q, i.e. dim_{F_q} H_q/qH_q."""
        return len(self.indices)

    @property
    def order_exponent(self):
        """Return the exponent ``m`` with ``|H_q| = q^m``."""
        return sum(self.exponents, Integer(0))

    @property
    def has_square_order(self):
        """Return whether ``|H_q|`` is a square; if not, no metabolizer exists."""
        return self.order_exponent % 2 == 0

    @property
    def half_rank(self):
        """Return ``kappa`` with ``|H_q| = q^(2 kappa)``, the exponent of a metabolizer's order.

        Raises:
            ValueError: ``|H_q|`` is not a square, so no metabolizer exists.
        """
        if not self.has_square_order:
            raise ValueError(
                f"|H_{self.prime}| = {self.prime}^{self.order_exponent} is not a square; "
                "no metabolizer exists."
            )
        return self.order_exponent // 2

    @property
    def exponent(self):
        """Return ``e`` such that ``q^e`` is the exponent of the group ``H_q``."""
        return max(self.exponents)

    # ------------------------------------------------------------------
    # Characters from numerators and back
    # ------------------------------------------------------------------

    def _validated_level(self, level):
        if not _is_integer(level) or level < 1:
            raise ValueError(f"level must be a positive integer, got {level!r}.")
        return Integer(level)

    def character(self, numerators, level=1):
        """Return the character killed by ``q^level`` with the given numerators.

        Args:
            numerators: Integers ``k_j``, one per entry of ``indices``.
            level: The power ``a >= 1`` of ``q`` killing the character.

        Returns:
            The :class:`~gaknot.invariants.character.Character` with value ``k_j / q^min(exponents[j], a)``
            at ``indices[j]`` and zero at every other structural position.

        Raises:
            TypeError: ``numerators`` is not a list or tuple of integers.
            ValueError: The length or the level is invalid.
        """
        level = self._validated_level(level)
        if not isinstance(numerators, (list, tuple)):
            raise TypeError(f"numerators must be a list or tuple, got {type(numerators)}.")
        if len(numerators) != self.rank:
            raise ValueError(f"Expected {self.rank} numerators, got {len(numerators)}.")
        if not all(_is_integer(k) for k in numerators):
            raise TypeError("Character numerators must be integers.")
        values = [QQ(0)] * len(self.homology.all_invariant_factors)
        for index, valuation, k in zip(self.indices, self.exponents, numerators):
            values[index] = QQ(k) / self.prime ** min(valuation, level)
        return character_from_flat_values(self.homology, values)

    def numerators(self, character, level=None):
        """Return the numerators of a character of this space at a given level.

        This inverts :meth:`character`, reducing each numerator modulo
        ``q^min(exponents[j], level)``.

        Args:
            character: A Character on ``homology``.
            level: The power of ``q`` used for the description; defaults to
                ``exponent``, which describes every character of ``H_q``.

        Returns:
            tuple: The numerators ``k_j``, reduced modulo
            ``q^min(exponents[j], level)``.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character lives on another group, is nonzero
                outside ``H_q``, or is not killed by ``q^level``.
        """
        if not isinstance(character, Character):
            raise TypeError(f"Expected a Character object, got {type(character)}.")
        if character.homology != self.homology:
            raise ValueError("The character lives on a different homology group.")
        level = self.exponent if level is None else self._validated_level(level)
        values = character.values
        selected = set(self.indices)
        if any(values[i] != 0 for i in range(len(values)) if i not in selected):
            raise ValueError(f"The character is not supported on H_{self.prime}.")
        result = []
        for index, valuation in zip(self.indices, self.exponents):
            modulus = self.prime ** min(valuation, level)
            scaled = values[index] * modulus
            if not scaled.is_integer():
                raise ValueError(
                    f"The character is not killed by {self.prime}^{level}."
                )
            result.append(Integer(scaled) % modulus)
        return tuple(result)

    def order_q_space(self):
        """Return ``F_q^rank``, the characters of ``H_q`` of order dividing ``q``."""
        return VectorSpace(GF(self.prime), self.rank)

    def character_from_vector(self, vector):
        """Return the character of order dividing ``q`` with these F_q coordinates.

        Args:
            vector: A vector, or list, of ``rank`` entries of ``F_q``.

        Returns:
            Character: The character with value ``vector[j] / q`` at
            ``indices[j]``.

        Raises:
            ValueError: The vector has the wrong length or field.
        """
        space = self.order_q_space()
        try:
            vector = space(vector)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Expected a vector in {space}.") from error
        return self.character([Integer(entry) for entry in vector], level=1)

    def vector_from_character(self, character):
        """Return the F_q coordinates of a character of order dividing ``q``.

        Args:
            character: A character of ``H_q`` killed by ``q``.

        Returns:
            A vector in :meth:`order_q_space`.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: As for :meth:`numerators` at level one.
        """
        return self.order_q_space()(self.numerators(character, level=1))


def primary_character_spaces(homology):
    """Return the character spaces of all primary parts of a finite ``H_1``.

    The spaces are sorted by prime. For a prime-power degree ``n = p^nu``
    the order of ``H_1`` is prime to ``p`` (note, Section 2); this is checked
    as an internal consistency condition.

    Args:
        homology: A finite
            :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.

    Returns:
        tuple: One :class:`PrimaryCharacterSpace` per prime dividing
        ``|H_1|``.

    Raises:
        TypeError: The argument is not a BranchedCoverHomology.
        ValueError: The group has a free summand.
        ArithmeticError: A prime-power degree ``p^nu`` has ``p | |H_1|``.

    Examples:
        ::

            sage: from gaknot import BranchedCoverHomology, GeneralizedAlgebraicKnot, primary_character_spaces
            sage: K = GeneralizedAlgebraicKnot.torus_knot(2, 3) + GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: [(space.prime, space.indices) for space in primary_character_spaces(BranchedCoverHomology(K, 2))]
            [(3, (0,)), (5, (1,))]
    """
    order = homology_order(homology)
    degree = homology.cover_degree
    if degree.is_prime_power():
        base = degree.prime_factors()[0]
        if order % base == 0:
            raise ArithmeticError(
                f"|H_1| = {order} is divisible by {base} in degree {degree}, "
                "contradicting Section 2 of the note."
            )
    return tuple(
        PrimaryCharacterSpace(homology, prime) for prime in order.prime_factors()
    )


# ----------------------------------------------------------------------
# Deck action on structural coordinates
# ----------------------------------------------------------------------

def _reduced_rows(block, factors):
    """Reduce row ``i`` of an integer matrix modulo ``factors[i]`` (zero: keep)."""
    result = matrix(ZZ, block)
    for row, factor in enumerate(factors):
        if factor > 0:
            for column in range(result.ncols()):
                result[row, column] %= factor
    return result


def _multiply(left, right, factors):
    """Compose two endomorphisms of ⊕ Z/factors[i] given by row-reduced matrices.

    An entry ``A[i,k]`` of a homomorphism Z/d_k -> Z/d_i is defined modulo
    ``d_i`` and satisfies ``d_k A[i,k] = 0`` mod ``d_i``. Hence changing
    ``B[k,j]`` by a multiple of ``d_k`` does not change ``(AB)[i,j]`` modulo
    ``d_i``, and row reduction of the product is well defined.
    """
    return _reduced_rows(left * right, factors)


def _matrix_power(base, exponent, factors):
    """Return ``base^exponent`` for a nonnegative exponent, row-reduced."""
    result = _reduced_rows(matrix.identity(ZZ, base.nrows()), factors)
    power = base
    exponent = int(exponent)
    while exponent > 0:
        if exponent & 1:
            result = _multiply(result, power, factors)
        power = _multiply(power, power, factors)
        exponent >>= 1
    return result


def _torus_deck_block(p, q, cover_degree):
    r"""Return ``(S_P, factors)`` for one copy of the ``T(p,q)`` layer.

    ``torus_cover_smith_data`` presents ``H_1(Sigma_N T(p,q))`` on the power
    basis of ``Z[s]/(Delta_{p,q})``, where the deck generator is the
    companion matrix ``C``, and converts a power-basis vector ``v`` to Smith
    coordinates ``L v`` (as in ``torus_pattern_phase_orbit``). In Smith
    coordinates the deck generator is therefore ``L C L^(-1)``. Coordinates
    with a unit Smith factor vanish, so the block is the restriction to the
    nontrivial rows, in the sorted order used by ``BranchedCoverHomology``.
    """
    if cover_degree == 1:
        return matrix(ZZ, 0, 0), []
    companion, _, left_change, factor_rows = torus_cover_smith_data(p, q, cover_degree)
    conjugated = left_change * companion * left_change.inverse().change_ring(ZZ)
    rows = [row for _, row in factor_rows]
    factors = [Integer(factor) for factor, _ in factor_rows]
    block = conjugated.matrix_from_rows_and_columns(rows, rows)
    return _reduced_rows(block, factors), factors


def _component_deck_matrix(cables, cover_degree):
    r"""Return ``(S, factors_by_layer)`` for one iterated torus knot.

    ``cables`` runs innermost to outermost, while the structural coordinates
    run over layers outermost first. Let the outer pattern be ``T(p,q)``,
    ``h = gcd(n, p)`` and ``d = n/h``. The companion layers consist of ``h``
    contiguous blocks, block ``j`` being the deck translate ``s^j iota_0`` of
    ``H_1(Sigma_d K)`` ([BCP-II]_, equation (4.18), and
    ``gaknot.invariants.character_transport``). Hence ``s`` maps block ``j``
    to block ``j+1`` by the identity on coordinates for ``j < h-1``.

    On block ``h-1`` it gives ``s^h iota_0``. The lifted companion meridian
    gives ``s^p iota_0 = iota_0 s_K`` (notes/ga-torsion.tex, Proposition 2),
    so ``T = iota_0^(-1) s^h iota_0`` satisfies ``T^(p/h) = s_K`` and
    ``T^d = 1``. As ``p/h`` is invertible modulo ``d``, ``T = s_K^u`` with
    ``u = (p/h)^(-1) mod d``. Block ``h-1`` is thus mapped to block ``0`` by
    ``S_K^u``, where ``S_K`` is the companion's deck matrix in degree ``d``.
    """
    p, q = cables[-1]
    pattern, pattern_factors = _torus_deck_block(p, q, cover_degree)
    if len(cables) == 1:
        return pattern, [pattern_factors]

    h = gcd(cover_degree, p)
    d = cover_degree // h
    if d == 1:
        # The one-fold companion cover is S^3: every deeper layer is empty.
        return pattern, [pattern_factors] + [[] for _ in cables[:-1]]

    companion, companion_layers = _component_deck_matrix(cables[:-1], d)
    companion_factors = [f for layer in companion_layers for f in layer]
    widths = [len(layer) for layer in companion_layers]
    twist = _matrix_power(companion, inverse_mod(p // h, d), companion_factors)

    pattern_size = pattern.nrows()
    size = pattern_size + h * sum(widths)
    deck = matrix(ZZ, size, size)
    deck.set_block(0, 0, pattern)

    # Map a companion coordinate c on copy j to its satellite position.
    position = []
    layer_start = pattern_size
    for width in widths:
        position.append((layer_start, width))
        layer_start += h * width
    companion_index = [
        (layer, offset)
        for layer, width in enumerate(widths)
        for offset in range(width)
    ]

    def index(copy, coordinate):
        layer, offset = companion_index[coordinate]
        start, width = position[layer]
        return start + copy * width + offset

    for coordinate in range(len(companion_index)):
        for copy in range(h - 1):
            deck[index(copy + 1, coordinate), index(copy, coordinate)] = 1
        for target in range(len(companion_index)):
            deck[index(0, target), index(h - 1, coordinate)] = twist[target, coordinate]

    factors_by_layer = [pattern_factors] + [layer * h for layer in companion_layers]
    flat_factors = [f for layer in factors_by_layer for f in layer]
    return _reduced_rows(deck, flat_factors), factors_by_layer


class DeckAction:
    r"""The deck generator ``s`` on ``H_1(Sigma_n K)`` in structural coordinates.

    ``matrix`` has one column per structural generator: column ``j`` holds
    the coordinates of ``s(e_j)``, with row ``i`` reduced modulo ``d_i``. A
    signed sum gives a block-diagonal matrix, and the orientation-reversed
    mirror uses the same matrix, because its Smith basis and sheet labels are
    transported by a meridian-preserving reflection.

    Characters are rows: ``chi o g`` has values ``x G`` for a character with
    values ``x`` and a group element ``g`` with matrix ``G``. The deck group
    acts on characters by ``chi -> chi o s^(-1)`` (note, Section 6), and
    ``s^(-1) = s^(n-1)``.

    Examples:
        On the three-fold cover of ``T(3,4)`` the deck generator has order
        three::

            sage: from gaknot import BranchedCoverHomology, DeckAction, GeneralizedAlgebraicKnot
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: s = DeckAction(H)
            sage: s.matrix
            [0 3]
            [1 3]
            sage: s.factors
            (4, 4)
            sage: s.power(3) == identity_matrix(ZZ, 2)
            True
            sage: s.apply(H.element([1, 0]))
            BranchedCoverHomologyElement(homology=BranchedCoverHomology(knot='T(3,4)', N=3), values=[0, 1])
    """

    def __init__(self, homology):
        """Compute the deck matrix of a branched-cover homology group.

        Args:
            homology: A
                :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.

        Raises:
            TypeError: The argument is not a BranchedCoverHomology.
            ArithmeticError: The recursion disagrees with the structural
                factors of ``homology`` (an internal consistency check).
        """
        if not isinstance(homology, BranchedCoverHomology):
            raise TypeError(f"Expected a BranchedCoverHomology object, got {type(homology)}.")
        self._homology = homology
        self._factors = [Integer(d) for d in homology.all_invariant_factors]
        size = len(self._factors)
        deck = matrix(ZZ, size, size)
        start = 0
        for component in homology.decomposition:
            block, factors_by_layer = _component_deck_matrix(
                [tuple(pair) for pair in component["description"]],
                homology.cover_degree,
            )
            expected = [
                list(layer["base_factors"]) * layer["multiplicity"]
                for layer in component["layers"]
            ]
            if [list(layer) for layer in factors_by_layer] != expected:
                raise ArithmeticError(
                    "Deck recursion disagrees with the structural factors of "
                    f"component {component['index']}."
                )
            deck.set_block(start, start, block)
            start += block.nrows()
        deck.set_immutable()
        self._matrix = deck
        self._powers = {}

    @property
    def homology(self):
        """Return the BranchedCoverHomology on which the deck generator acts."""
        return self._homology

    @property
    def matrix(self):
        """Return the immutable row-reduced integer matrix of ``s``."""
        return self._matrix

    @property
    def factors(self):
        """Return the structural moduli ``d_i`` as a tuple."""
        return tuple(self._factors)

    def power(self, exponent):
        """Return the row-reduced matrix of ``s^exponent`` for any integer exponent.

        Negative exponents use ``s^(-1) = s^(n-1)``.  Powers are cached.

        Args:
            exponent: Any integer.

        Returns:
            An immutable integer matrix, with row ``i`` reduced modulo ``d_i``.

        Raises:
            TypeError: ``exponent`` is not an integer.
        """
        if isinstance(exponent, bool) or not isinstance(exponent, (int, Integer)):
            raise TypeError(f"exponent must be an integer, got {type(exponent)}.")
        exponent = Integer(exponent) % self._homology.cover_degree
        if exponent not in self._powers:
            power = _matrix_power(self._matrix, exponent, self._factors)
            power.set_immutable()
            self._powers[exponent] = power
        return self._powers[exponent]

    def apply(self, element, exponent=1):
        """Return ``s^exponent`` applied to a homology element.

        Args:
            element: An element of :attr:`homology`.
            exponent: The power of ``s``; defaults to one.

        Returns:
            BranchedCoverHomologyElement: The translated element.

        Raises:
            TypeError: The argument is not a homology element.
            ValueError: It belongs to another group.
        """
        if not isinstance(element, BranchedCoverHomologyElement):
            raise TypeError(f"Expected a BranchedCoverHomologyElement, got {type(element)}.")
        if element.homology != self._homology:
            raise ValueError("The element belongs to a different homology group.")
        column = self.power(exponent) * matrix(ZZ, len(self._factors), 1, list(element.values))
        return self._homology.element([column[i, 0] for i in range(column.nrows())])

    def translate_character(self, character, exponent=1):
        """Return ``chi o s^(-exponent)``, the deck translate of a character.

        Args:
            character: A character on :attr:`homology`.
            exponent: The power of the deck action; defaults to one.

        Returns:
            Character: The translated character.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: It lives on another group.
        """
        if not isinstance(character, Character):
            raise TypeError(f"Expected a Character object, got {type(character)}.")
        if character.homology != self._homology:
            raise ValueError("The character lives on a different homology group.")
        if isinstance(exponent, bool) or not isinstance(exponent, (int, Integer)):
            raise TypeError(f"exponent must be an integer, got {type(exponent)}.")
        inverse = self.power(-Integer(exponent))
        values = character.values
        size = len(values)
        translated = [
            sum((values[i] * inverse[i, j] for i in range(size)), QQ(0))
            for j in range(size)
        ]
        return character_from_flat_values(self._homology, translated)

    def order_q_dual_matrix(self, space, exponent=1):
        """Return ``G`` over F_q with ``chi o s^(-exponent)`` given by ``x -> x G``.

        Here ``x`` are the :meth:`PrimaryCharacterSpace.vector_from_character`
        coordinates of a character of order dividing ``q``. The entries of
        ``s^(-exponent)`` in rows of ``H_q`` are defined modulo ``d_i``, hence
        modulo ``q``.

        Args:
            space: The :class:`PrimaryCharacterSpace` of ``H_q``.
            exponent: The power of the deck action; defaults to one.

        Returns:
            A ``rank x rank`` matrix over ``GF(q)``.

        Raises:
            TypeError: ``space`` is not a PrimaryCharacterSpace.
            ValueError: It belongs to another homology group.
        """
        if not isinstance(space, PrimaryCharacterSpace):
            raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
        if space.homology != self._homology:
            raise ValueError("The character space belongs to a different homology group.")
        if isinstance(exponent, bool) or not isinstance(exponent, (int, Integer)):
            raise TypeError(f"exponent must be an integer, got {type(exponent)}.")
        inverse = self.power(-Integer(exponent))
        rows = list(space.indices)
        return inverse.matrix_from_rows_and_columns(rows, rows).change_ring(GF(space.prime))


    def numerator_matrix(self, space, exponent=1):
        """Return the integer matrix ``M`` acting on numerators of ``H_q`` characters.

        For numerators ``k`` at level ``space.exponent``, the translate
        ``chi o s^(-exponent)`` of ``space.character(k, level=space.exponent)``
        has numerators ``k M``, reduced modulo ``q^exponents[j]`` in entry ``j``.
        Row ``j`` holds the numerators of the translate of the ``j``-th basis
        character.

        Args:
            space: The :class:`PrimaryCharacterSpace` of ``H_q``.
            exponent: The power of the deck action; defaults to one.

        Returns:
            tuple: The rows of ``M``, as tuples of Python integers.

        Raises:
            TypeError: ``space`` is not a PrimaryCharacterSpace.
            ValueError: It belongs to another homology group.
        """
        if not isinstance(space, PrimaryCharacterSpace):
            raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
        if space.homology != self._homology:
            raise ValueError("The character space belongs to a different homology group.")
        level = space.exponent
        rows = []
        for j in range(space.rank):
            unit = [Integer(1) if i == j else Integer(0) for i in range(space.rank)]
            translate = self.translate_character(space.character(unit, level=level), exponent)
            rows.append(space.numerators(translate, level=level))
        return tuple(tuple(int(x) for x in row) for row in rows)


def deck_action(homology):
    """Return the :class:`DeckAction` of a branched-cover homology group.

    See :class:`DeckAction` for the conventions and errors.

    Args:
        homology: A
            :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.

    Returns:
        DeckAction: The deck generator on ``homology``.
    """
    return DeckAction(homology)


# ----------------------------------------------------------------------
# Orbit reduction: cyclic subgroups, lines and deck orbits
# ----------------------------------------------------------------------

def _primary_values(space, character):
    """Return the values of a character of ``space`` on ``H_q``, validating support."""
    space.numerators(character)
    values = character.values
    return tuple(values[i] for i in space.indices)


def _character_from_primary_values(space, primary_values):
    values = [QQ(0)] * len(space.homology.all_invariant_factors)
    for index, value in zip(space.indices, primary_values):
        values[index] = value
    return character_from_flat_values(space.homology, values)


def subgroup_key(space, character):
    """Return a hashable key of the cyclic subgroup generated by a character.

    The key is the tuple of values on ``H_q`` of :func:`canonical_generator`,
    so two characters have the same key exactly when they generate the same
    cyclic subgroup.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        character: A nonzero character of ``H_q``.

    Returns:
        tuple: Exact rationals, one per entry of ``space.indices``.

    Raises:
        TypeError: As for :meth:`PrimaryCharacterSpace.numerators`.
        ValueError: The character is zero or not a character of ``H_q``.

    Examples:
        ``3/4`` is a unit multiple of ``1/4``::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, canonical_generator, subgroup_key)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: space = PrimaryCharacterSpace(H, 2)
            sage: chi = space.character([3, 3], level=2)
            sage: subgroup_key(space, chi)
            (1/4, 1/4)
            sage: canonical_generator(space, chi)
            Character(values=[1/4, 1/4])
    """
    return _primary_values(space, canonical_generator(space, character))


def canonical_generator(space, character):
    """Return the generator of ``<chi>`` with lexicographically least values on ``H_q``.

    The generators of the cyclic subgroup of a character of order ``m`` are
    its multiples by units modulo ``m``. All of them have conjugate twisted
    orders and the same square verdict.  See :func:`subgroup_key` for an
    example.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        character: A nonzero character of ``H_q``.

    Returns:
        Character: The canonical generator of ``<character>``.

    Raises:
        TypeError: The argument is not a Character.
        ValueError: The character is zero or not a character of ``H_q``.
    """
    base = _primary_values(space, character)
    order = character_order(character)
    if order == 1:
        raise ValueError("The zero character generates the trivial subgroup.")
    best = min(
        tuple(QQ(mod_one(unit * value)) for value in base)
        for unit in range(1, int(order))
        if gcd(unit, order) == 1
    )
    return _character_from_primary_values(space, best)


def projective_points(space):
    """Return one vector per line of ``F_q^rank``, normalized to first nonzero entry one.

    These are the order-``q`` characters of ``H_q`` up to rescaling, and
    their characters are exactly the canonical generators of the subgroups of
    order ``q``. The order is deterministic.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.

    Returns:
        tuple: Immutable vectors of :meth:`PrimaryCharacterSpace.order_q_space`,
        ``(q^rank - 1)/(q - 1)`` of them.

    Raises:
        TypeError: ``space`` is not a PrimaryCharacterSpace.

    Examples:
        ::

            sage: from gaknot import BranchedCoverHomology, GeneralizedAlgebraicKnot, PrimaryCharacterSpace, projective_points
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: projective_points(PrimaryCharacterSpace(H, 2))
            ((0, 1), (1, 0), (1, 1))
    """
    if not isinstance(space, PrimaryCharacterSpace):
        raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
    vectors = []
    field = space.order_q_space()
    for entries in cartesian_product(range(int(space.prime)), repeat=space.rank):
        nonzero = [entry for entry in entries if entry != 0]
        if nonzero and nonzero[0] == 1:
            vector = field(list(entries))
            vector.set_immutable()
            vectors.append(vector)
    return tuple(vectors)


def cyclic_subgroup_generators(space, level=None):
    """Return the canonical generators of all nonzero cyclic subgroups killed by ``q^level``.

    Every such subgroup is listed once, including subgroups of others, which
    must be tested separately because a nonunit multiple can change the
    verdict (note, Section 7). The result is sorted by character order and
    then by values. ``level`` defaults to ``space.exponent``, giving every
    cyclic subgroup of the character group of ``H_q``.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        level: The power of ``q`` killing the subgroups; defaults to
            ``space.exponent``.

    Returns:
        tuple: One canonical :class:`~gaknot.invariants.character.Character`
        per subgroup.

    Raises:
        TypeError: ``space`` is not a PrimaryCharacterSpace.
        ValueError: ``level`` is not a positive integer.

    Examples:
        ``(Z/4Z)^2`` has three subgroups of order two and six cyclic
        subgroups of order four::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, cyclic_subgroup_generators)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: space = PrimaryCharacterSpace(H, 2)
            sage: len(cyclic_subgroup_generators(space, level=1)), len(cyclic_subgroup_generators(space))
            (3, 9)
    """
    if not isinstance(space, PrimaryCharacterSpace):
        raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
    level = space.exponent if level is None else space._validated_level(level)
    moduli = [int(space.prime ** min(e, level)) for e in space.exponents]
    generators = {}
    for numerators in cartesian_product(*[range(m) for m in moduli]):
        if not any(numerators):
            continue
        character = space.character([Integer(k) for k in numerators], level=level)
        canonical = canonical_generator(space, character)
        key = _primary_values(space, canonical)
        if key not in generators:
            generators[key] = canonical
    return tuple(
        generators[key]
        for key in sorted(generators, key=lambda k: (character_order(generators[k]), k))
    )


def _validated_deck(space, deck):
    if not isinstance(space, PrimaryCharacterSpace):
        raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
    if not isinstance(deck, DeckAction):
        raise TypeError(f"Expected a DeckAction, got {type(deck)}.")
    if deck.homology != space.homology:
        raise ValueError("The deck action belongs to a different homology group.")


def deck_orbit(space, deck, character):
    """Return the canonical generators of the deck translates of ``<chi>``.

    Translates ``chi o s^(-k)`` for ``0 <= k < n`` are listed once each, in
    order of first appearance, starting with the canonical generator of
    ``<chi>``. All of them have equal twisted orders.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        deck: The :class:`DeckAction` on the same homology group.
        character: A nonzero character of ``H_q``.

    Returns:
        tuple: Canonical generators, one per subgroup in the orbit.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: The deck action or the character belongs to another
            group, or the character is zero.

    Examples:
        The three lines of ``F_2^2`` form one orbit for ``T(3,4)``::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, deck_action, deck_orbit)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: space = PrimaryCharacterSpace(H, 2)
            sage: deck_orbit(space, deck_action(H), space.character_from_vector([1, 0]))
            (Character(values=[1/2, 0]), Character(values=[1/2, 1/2]), Character(values=[0, 1/2]))
    """
    _validated_deck(space, deck)
    orbit = {}
    for exponent in range(int(space.cover_degree)):
        translate = deck.translate_character(character, exponent)
        canonical = canonical_generator(space, translate)
        orbit.setdefault(_primary_values(space, canonical), canonical)
    return tuple(orbit.values())


def deck_orbits(space, deck, characters):
    """Partition nonzero characters into deck orbits of their cyclic subgroups.

    Each orbit is a tuple of canonical generators as in :func:`deck_orbit`.
    Orbits appear in the order of their first member in ``characters``; every
    subgroup generated by an entry of ``characters`` occurs in exactly one
    orbit, which may contain subgroups not generated by any entry.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        deck: The :class:`DeckAction` on the same homology group.
        characters: Nonzero characters of ``H_q``.

    Returns:
        tuple: The orbits, each a tuple of canonical generators.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: As for :func:`deck_orbit`.

    Examples:
        The nine cyclic subgroups for ``T(3,4)`` fall into three orbits::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, cyclic_subgroup_generators, deck_action, deck_orbits)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: space = PrimaryCharacterSpace(H, 2)
            sage: orbits = deck_orbits(space, deck_action(H), cyclic_subgroup_generators(space))
            sage: [len(orbit) for orbit in orbits]
            [3, 3, 3]
    """
    _validated_deck(space, deck)
    seen, orbits = set(), []
    for character in characters:
        if subgroup_key(space, character) in seen:
            continue
        orbit = deck_orbit(space, deck, character)
        seen.update(_primary_values(space, member) for member in orbit)
        orbits.append(orbit)
    return tuple(orbits)


# ----------------------------------------------------------------------
# Linking forms supplied on the structural basis (plan Step 8)
# ----------------------------------------------------------------------

class StructuralLinkingForm:
    r"""A linking form on ``H_1(Sigma_n K)``, supplied on the structural basis.

    ``lambda(e_i, e_j) = pairing[i, j]`` modulo one, for the structural
    generators ``e_i`` of order ``d_i``. The constructor checks that the
    pairing is well defined (each entry is killed by ``d_i`` and ``d_j``),
    symmetric, and nonsingular. It cannot check that the form is the linking
    form of the branched cover: gaknot does not compute linking forms of
    general GA-knots, so the caller must supply a verified one. The twisted
    sliceness test also checks deck invariance, which every linking form of
    ``Sigma_n K`` has.

    The diagonal Casson--Gordon forms of ``PrimeDiagonalLinkingForm`` are
    not converted automatically: they are given on other generators, and on
    the structural generator a summand's self-pairing may differ by the
    square of an unknown unit. When two summands share a prime, that unit
    changes which structural subgroups are isotropic.

    Elements of ``H_q`` are handled in the numerator coordinates of
    :class:`PrimaryCharacterSpace`: ``c_j`` modulo ``q^exponents[j]``
    stands for the element with structural coordinate
    ``c_j * d_i / q^exponents[j]`` at ``i = indices[j]``.

    Examples:
        The form ``lambda ⊕ -lambda`` on the double cover of
        ``T(2,3) # -T(2,3)`` has the diagonal as a metabolizer::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, StructuralLinkingForm, deck_action)
            sage: trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
            sage: H = BranchedCoverHomology(trefoil - trefoil, 2)
            sage: form = StructuralLinkingForm.diagonal(H, [1, -1])
            sage: form.pairing
            [1/3   0]
            [  0 2/3]
            sage: form.is_deck_invariant(deck_action(H))
            True
            sage: form.pair(H.element([1, 1]), H.element([1, 1]))
            0
            sage: space = PrimaryCharacterSpace(H, 3)
            sage: form.annihilator(space, [(1, 1)])
            (((1, 2),), 3)
            sage: test = form.metabolizer_test(space)
            sage: test([(1, 1)]), test([(1, 0)])
            (True, False)
    """

    def __init__(self, homology, pairing):
        """Validate and store a pairing matrix.

        Args:
            homology: A finite
                :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.
            pairing: A square matrix, or list of rows, of rationals.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: The size is wrong, or the pairing is not well
                defined, not symmetric, or singular.
        """
        homology = _validated_finite_homology(homology)
        factors = [Integer(d) for d in homology.all_invariant_factors]
        size = len(factors)
        try:
            values = matrix(QQ, pairing)
        except (TypeError, ValueError, ArithmeticError) as error:
            raise TypeError("The linking pairing must be a matrix of rationals.") from error
        if values.dimensions() != (size, size):
            raise ValueError(
                f"Expected a {size} x {size} pairing, got {values.nrows()} x {values.ncols()}."
            )
        values = values.apply_map(lambda x: QQ(mod_one(x)))
        for i in range(size):
            for j in range(size):
                entry = values[i, j]
                if not (entry * factors[i]).is_integer() or not (entry * factors[j]).is_integer():
                    raise ValueError(
                        f"lambda(e_{i}, e_{j}) = {entry} is not killed by the orders "
                        f"{factors[i]} and {factors[j]}; the pairing is not well defined."
                    )
        if values != values.transpose():
            raise ValueError("The linking pairing is not symmetric modulo one.")
        # x -> lambda(x, -) is an isomorphism H -> Hom(H, Q/Z) exactly when the
        # images of the generators, written in ⊕ Z/d_j, generate the whole group.
        rows = [[Integer(values[i, j] * factors[j]) for j in range(size)] for i in range(size)]
        rows += [[factors[i] if i == j else 0 for j in range(size)] for i in range(size)]
        if size and any(d != 1 for d in matrix(ZZ, rows).elementary_divisors()[:size]):
            raise ValueError("The linking pairing is singular.")
        values.set_immutable()
        self._homology = homology
        self._pairing = values

    @classmethod
    def diagonal(cls, homology, numerators):
        """Return the form with ``lambda(e_i, e_i) = numerators[i] / d_i`` and no cross terms.

        Args:
            homology: A finite
                :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`.
            numerators: Integers, one per structural generator.

        Returns:
            StructuralLinkingForm: The diagonal form.

        Raises:
            TypeError: ``numerators`` is not a list or tuple.
            ValueError: As for the constructor, or the length is wrong.
        """
        homology = _validated_finite_homology(homology)
        factors = [Integer(d) for d in homology.all_invariant_factors]
        if not isinstance(numerators, (list, tuple)) or len(numerators) != len(factors):
            raise ValueError(f"Expected {len(factors)} numerators.")
        size = len(factors)
        pairing = [
            [QQ(numerators[i]) / factors[i] if i == j else QQ(0) for j in range(size)]
            for i in range(size)
        ]
        return cls(homology, pairing)

    @property
    def homology(self):
        """Return the homology group the form lives on."""
        return self._homology

    @property
    def pairing(self):
        """Return the immutable pairing matrix, with entries in ``[0, 1)``."""
        return self._pairing

    def __repr__(self):
        return f"StructuralLinkingForm({self._homology.knot}, n={self._homology.cover_degree})"

    def transported_to(self, homology):
        """Return the same pairing on another copy of the same homology group.

        BranchedCoverHomology compares by identity. Structural coordinates
        depend only on the knot and the degree, so the pairing carries over
        to a group computed separately for the same data.

        Args:
            homology: Another homology group for the same knot and degree.

        Returns:
            StructuralLinkingForm: The form on ``homology``, or ``self`` if
            ``homology`` is already its group.

        Raises:
            TypeError: The argument is not a BranchedCoverHomology.
            ValueError: It belongs to another knot or degree, or has other
                structural factors.
        """
        if not isinstance(homology, BranchedCoverHomology):
            raise TypeError(f"Expected a BranchedCoverHomology object, got {type(homology)}.")
        if homology is self._homology:
            return self
        same = (
            homology.knot == self._homology.knot
            and homology.cover_degree == self._homology.cover_degree
            and list(homology.all_invariant_factors) == list(self._homology.all_invariant_factors)
        )
        if not same:
            raise ValueError("The linking form belongs to another knot or cover degree.")
        return StructuralLinkingForm(homology, self._pairing)

    def pair(self, x, y):
        """Return ``lambda(x, y)`` in ``[0, 1)`` for structural coordinate vectors or elements.

        Args:
            x: A structural coordinate vector or a homology element.
            y: A structural coordinate vector or a homology element.

        Returns:
            The value as an exact rational in ``[0, 1)``.
        """
        x = list(x.values) if isinstance(x, BranchedCoverHomologyElement) else list(x)
        y = list(y.values) if isinstance(y, BranchedCoverHomologyElement) else list(y)
        size = self._pairing.nrows()
        if len(x) != size or len(y) != size:
            raise ValueError(f"Expected vectors of length {size}.")
        total = sum(
            (Integer(x[a]) * self._pairing[a, b] * Integer(y[b])
             for a in range(size) for b in range(size) if x[a] and y[b]),
            QQ(0),
        )
        return QQ(mod_one(total))

    def is_deck_invariant(self, deck):
        """Return whether ``lambda(s x, s y) = lambda(x, y)`` for the deck generator ``s``.

        Args:
            deck: The :class:`DeckAction` on the form's homology group.

        Returns:
            bool: Whether the form is deck invariant.
        """
        if not isinstance(deck, DeckAction):
            raise TypeError(f"Expected a DeckAction, got {type(deck)}.")
        if deck.homology is not self._homology:
            raise ValueError("The deck action belongs to a different homology group.")
        S = deck.matrix.change_ring(QQ)
        image = S.transpose() * self._pairing * S
        return all(
            QQ(mod_one(image[i, j] - self._pairing[i, j])) == 0
            for i in range(image.nrows()) for j in range(image.ncols())
        )

    def _validated_space(self, space):
        if not isinstance(space, PrimaryCharacterSpace):
            raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
        if space.homology is not self._homology:
            raise ValueError("The character space belongs to a different homology group.")
        return space

    def _structural(self, space, coordinates):
        """Return the structural vector of the element of ``H_q`` with numerator coordinates."""
        factors = [Integer(d) for d in self._homology.all_invariant_factors]
        vector_ = [Integer(0)] * len(factors)
        for index, valuation, c in zip(space.indices, space.exponents, coordinates):
            modulus = space.prime ** valuation
            vector_[index] = (Integer(c) * (factors[index] // modulus)) % factors[index]
        return tuple(vector_)

    def annihilator(self, space, characters):
        r"""Return generators and the order of ``L = {y in H_q : chi(y) = 0 for all chi}``.

        Args:
            space: The :class:`PrimaryCharacterSpace` of the characters.
            characters: Numerator tuples at level ``space.exponent``.

        Returns:
            ``(generators, order)``: structural coordinate vectors generating
            ``L``, and ``|L|``. For the annihilator ``Xi`` of a metabolizer,
            this recovers the metabolizer by finite duality (note, Section 6).
        """
        space = self._validated_space(space)
        q = space.prime
        top = q ** space.exponent
        moduli = [q ** e for e in space.exponents]
        factors = [Integer(d) for d in self._homology.all_invariant_factors]
        weights = [factors[i] // m for i, m in zip(space.indices, moduli)]
        rank = space.rank
        # chi_k(c) = sum_j k_j w_j c_j / m_j, so chi_k kills c exactly when
        # sum_j k_j w_j (top / m_j) c_j = 0 modulo top.
        rows = [
            [(Integer(k[j]) * weights[j] * (top // moduli[j])) % top for j in range(rank)]
            for k in characters
        ]
        rows += [[top if i == j else 0 for j in range(rank)] for i in range(rank)]
        reduced = [row for row in matrix(ZZ, rows).echelon_form().rows() if not row.is_zero()]
        system = matrix(ZZ, reduced).augment(top * identity_matrix(ZZ, len(reduced)))
        kernel = system.right_kernel_matrix()
        lattice = matrix(ZZ, [list(row)[:rank] for row in kernel.rows()]).echelon_form()
        basis = [row for row in lattice.rows() if not row.is_zero()]
        index = abs(matrix(ZZ, basis).determinant())
        order = prod(moduli, Integer(1)) // index
        generators = []
        for row in basis:
            element = self._structural(space, [Integer(c) % m for c, m in zip(row, moduli)])
            if any(element) and element not in generators:
                generators.append(element)
        return tuple(generators), Integer(order)

    def is_isotropic(self, generators):
        """Return whether ``lambda`` vanishes on the subgroup generated by these vectors.

        Args:
            generators: Structural coordinate vectors or homology elements.

        Returns:
            bool: Whether every pair of generators, and every generator with
            itself, pairs to zero.
        """
        generators = list(generators)
        return all(
            self.pair(x, y) == 0
            for a, x in enumerate(generators) for y in generators[a:]
        )

    def metabolizer_test(self, space):
        """Return a predicate on subgroups ``Xi`` of characters of ``H_q``.

        The predicate takes ``Xi`` as an iterable of numerator tuples and
        returns whether its annihilator is a metabolizer of ``H_q``: of order
        ``q^kappa`` and isotropic.

        Args:
            space: The :class:`PrimaryCharacterSpace` of ``H_q``.

        Returns:
            A function from iterables of numerator tuples to ``bool``.
        """
        space = self._validated_space(space)
        half = space.prime ** space.half_rank

        def test(characters):
            generators, order = self.annihilator(space, list(characters))
            return order == half and self.is_isotropic(generators)

        return test


# ----------------------------------------------------------------------
# Block decomposition of H_q under the deck action (plan Step 11)
# ----------------------------------------------------------------------
#
# q never divides n (note, Section 2), so Z_q[C_n] is a product of
# unramified discrete valuation rings O_u, one for each irreducible factor
# f_u of t^n - 1 over GF(q), and H_q is the direct sum of the O_u-modules
# H_u = epsilon_u(s) H_q (W. Politarczyk, Rigidity of linking forms of higher
# branched covers, arXiv:2612.12781, Remark 5.4.3 and Prop. 3.3.3).

def _factor_sort_key(factor):
    return (factor.degree(), [int(c) for c in reversed(factor.list())])


def _cyclotomic_factors(prime, degree):
    """Return the monic irreducible factors of ``t^degree - 1`` over GF(prime), sorted."""
    ring = PolynomialRing(GF(prime), "t")
    t = ring.gen()
    factored = (t ** degree - 1).factor()
    if any(multiplicity != 1 for _, multiplicity in factored):
        raise ValueError(f"t^{degree} - 1 is not separable modulo {prime}.")
    return tuple(sorted((factor for factor, _ in factored), key=_factor_sort_key))


def _reciprocal(factor):
    """Return the monic reciprocal ``t^deg f(1/t) / f(0)`` of a factor with ``f(0) != 0``."""
    reverse = factor.reverse()
    return reverse / reverse.leading_coefficient()


def _block_idempotents(prime, degree, precision):
    """Return the factors of ``t^degree - 1`` and their lifted idempotents.

    The idempotent of ``f_u`` is computed modulo ``prime`` by the Chinese
    remainder theorem and lifted to ``Z/prime^precision`` by
    ``epsilon -> 3 epsilon^2 - 2 epsilon^3``, which doubles the precision of
    an idempotent. Each idempotent is returned as ``degree`` integer
    coefficients modulo ``prime^precision``.

    Raises:
        ArithmeticError: The lifted idempotents fail to be orthogonal or to
            sum to one (an internal consistency check).
    """
    factors = _cyclotomic_factors(prime, degree)
    base = factors[0].parent()
    t = base.gen()
    total = t ** degree - 1
    modulus = Integer(prime) ** precision
    lifted_ring = PolynomialRing(Zmod(modulus), "t")
    x = lifted_ring.gen()
    lifted_total = x ** degree - 1
    idempotents = []
    for factor in factors:
        cofactor = total // factor
        epsilon0 = (cofactor * cofactor.inverse_mod(factor)) % total
        epsilon = lifted_ring([Integer(c) for c in epsilon0.list()])
        reached = 1
        while reached < precision:
            epsilon = (3 * epsilon ** 2 - 2 * epsilon ** 3) % lifted_total
            reached *= 2
        if (epsilon ** 2 - epsilon) % lifted_total != 0:
            raise ArithmeticError("A lifted block idempotent is not idempotent.")
        coefficients = [Integer(c) for c in epsilon.list()]
        coefficients += [Integer(0)] * (degree - len(coefficients))
        idempotents.append(tuple(coefficients))
    unit = [sum(e[a] for e in idempotents) % modulus for a in range(degree)]
    if unit != [1 % modulus] + [0] * (degree - 1):
        raise ArithmeticError("The lifted block idempotents do not sum to one.")
    return factors, tuple(idempotents)


def _reduce_entries(entries, moduli, rows):
    """Reduce row ``j`` (``rows=True``) or column ``j`` modulo ``moduli[j]``."""
    size = len(moduli)
    if rows:
        return [[Integer(entries[j][k]) % moduli[j] for k in range(size)] for j in range(size)]
    return [[Integer(entries[j][k]) % moduli[k] for k in range(size)] for j in range(size)]


def _evaluate_on_matrix(coefficients, generator, moduli, rows):
    """Return ``sum_a c_a G^a`` for an endomorphism ``G`` of ``⊕ Z/moduli[j]``.

    With ``rows=True`` the matrix acts on columns (row ``j`` is reduced
    modulo ``moduli[j]``); otherwise it acts on row vectors (column ``j`` is
    reduced). Either reduction is compatible with composition.
    """
    size = len(moduli)
    G = matrix(ZZ, generator)
    result = matrix(ZZ, size, size)
    for c in reversed(coefficients):
        result = matrix(ZZ, _reduce_entries(result * G, moduli, rows)) + Integer(c) * identity_matrix(ZZ, size)
        result = matrix(ZZ, _reduce_entries(result, moduli, rows))
    return result


def _element_numerator_matrix(space, deck):
    """Return ``A`` with ``s(c) = A c`` for elements of ``H_q`` in numerator coordinates.

    The element with numerator coordinates ``c`` has structural coordinate
    ``c_j * d_i / q^exponents[j]`` at ``i = indices[j]``. Column ``l`` of
    ``A`` holds the numerator coordinates of ``s`` of the ``l``-th generator.

    Raises:
        ArithmeticError: ``s`` does not preserve ``H_q`` (an internal
            consistency check).
    """
    factors = [Integer(d) for d in space.homology.all_invariant_factors]
    q = space.prime
    moduli = [q ** e for e in space.exponents]
    weights = [factors[i] // m for i, m in zip(space.indices, moduli)]
    position = {i: j for j, i in enumerate(space.indices)}
    S = deck.matrix
    columns = []
    for l, i_l in enumerate(space.indices):
        image = [(weights[l] * S[i, i_l]) % factors[i] for i in range(len(factors))]
        column = [Integer(0)] * space.rank
        for i, y in enumerate(image):
            if i not in position:
                if y:
                    raise ArithmeticError("The deck action does not preserve the q-primary part.")
                continue
            j = position[i]
            if y % weights[j]:
                raise ArithmeticError("The deck action does not preserve the q-primary part.")
            column[j] = (y // weights[j]) % moduli[j]
        columns.append(column)
    return [[columns[l][j] for l in range(space.rank)] for j in range(space.rank)]


def _span_invariants(vectors, moduli):
    """Return the HNF generators and invariant factors of the subgroup they span in ``⊕ Z/moduli``."""
    size = len(moduli)
    ambient = ZZ ** size
    relations = [ambient.gen(j) * moduli[j] for j in range(size)]
    span = ambient.span([ambient(list(v)) for v in vectors] + relations)
    quotient = span / ambient.span(relations)
    generators = []
    for row in span.basis_matrix().rows():
        reduced = tuple(Integer(c) % m for c, m in zip(row, moduli))
        if any(reduced) and reduced not in generators:
            generators.append(reduced)
    return tuple(generators), tuple(Integer(d) for d in quotient.invariants())


def _module_type(invariants, prime, degree, exponent):
    """Return ``(m_1, ..., m_exponent)`` with the group ``⊕_k (Z/prime^k)^(degree m_k)``.

    Raises:
        ArithmeticError: A multiplicity is not divisible by ``degree``, so the
            group is not an ``O_u``-module of this residue degree.
    """
    counts = [0] * exponent
    for d in invariants:
        k = Integer(d).valuation(prime)
        if Integer(d) != Integer(prime) ** k or not 1 <= k <= exponent:
            raise ArithmeticError(f"Unexpected invariant factor {d} in a {prime}-primary block.")
        counts[k - 1] += 1
    if any(c % degree for c in counts):
        raise ArithmeticError("A block is not a module over its unramified local ring.")
    return tuple(Integer(c // degree) for c in counts)


@dataclass(frozen=True)
class PrimaryBlock:
    r"""One block ``H_u = epsilon_u(s) H_q`` of the deck action on ``H_q``.

    ``O_u = Z_q[t]/(f_u)`` (Hensel lift of ``f_u``) is an unramified discrete
    valuation ring with uniformizer ``q`` and residue field
    ``F_u = GF(q)[t]/(f_u)`` of degree ``degree`` over ``F_q``. As an
    ``O_u``-module, ``H_u`` is ``⊕_k (O_u/q^k)^type[k-1]``.

    Elements and characters use the numerator coordinates of
    :class:`PrimaryCharacterSpace` (characters at level ``space.exponent``).
    ``generators`` span ``H_u``; ``character_generators`` span the
    characters supported on ``H_u`` (those vanishing on every other block).
    Under ``chi -> chi o s^(-1)`` these characters form the block of the
    reciprocal factor, ``dual``. Invariant forms pair ``H_u`` only with
    ``H_dual``.

    ``moduli`` are the orders ``q^exponents[j]`` of the numerator
    coordinates. ``projector`` (``P``, acting on columns) and ``character_projector``
    (``Q``, acting on rows) are the matrices of ``epsilon_u(s)`` on elements
    and of ``chi -> chi o epsilon_u(s)`` on characters.  Blocks are built by
    :func:`primary_blocks`.

    Attributes:
        prime: The prime ``q``.
        moduli: The orders of the numerator coordinates.
        label: Index of ``f_u`` among the sorted factors of ``t^n - 1``.
        factor: The irreducible factor ``f_u`` over ``GF(q)``.
        dual: Label of the reciprocal factor's block.
        degree: The degree of ``f_u``, that is ``[F_u : F_q]``.
        type: ``type[k-1]`` is the number of summands ``O_u/q^k``.
        generators: Numerator vectors spanning ``H_u``.
        character_generators: Numerator vectors spanning the characters
            supported on ``H_u``.
        idempotent: Coefficients of the lifted idempotent ``epsilon_u(t)``.
        projector: The matrix ``P`` of ``epsilon_u(s)`` on elements.
        character_projector: The matrix ``Q`` on characters.

    Examples:
        On the three-fold cover of ``T(3,4)``, ``H_2`` is one self-dual block
        over ``F_4``::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, deck_action, primary_blocks)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(3, 4), 3)
            sage: (block,) = primary_blocks(PrimaryCharacterSpace(H, 2), deck_action(H))
            sage: block
            PrimaryBlock(q=2, f_u=t^2 + t + 1, self-dual, F_u of degree 2, type (0, 1))
            sage: block.length, block.rank, block.elementary, block.self_dual
            (2, 1, False, True)
    """

    prime: Integer
    moduli: tuple
    label: int
    factor: object
    dual: int
    degree: int
    type: tuple
    generators: tuple
    character_generators: tuple
    idempotent: tuple
    projector: tuple
    character_projector: tuple

    @property
    def self_dual(self):
        """Return whether ``f_u`` is its own reciprocal (``u = -u``)."""
        return self.dual == self.label

    @property
    def singular(self):
        """Return whether ``t = -1`` on this block (``f_u = t + 1``, n even)."""
        t = self.factor.parent().gen()
        return self.factor == t + 1

    @property
    def length(self):
        """Return the ``O_u``-length ``l_u = sum_k k type[k-1]``."""
        return sum((k * m for k, m in enumerate(self.type, start=1)), Integer(0))

    @property
    def rank(self):
        """Return ``dim_{F_u} H_u / q H_u``, the number of cyclic ``O_u``-summands."""
        return sum(self.type, Integer(0))

    @property
    def elementary(self):
        """Return whether ``q H_u = 0``."""
        return all(m == 0 for m in self.type[1:])

    @property
    def order_exponent(self):
        """Return ``m`` with ``|H_u| = q^m``."""
        return self.degree * self.length

    def project(self, element):
        """Return ``epsilon_u(s) c`` for numerator coordinates ``c`` of an element.

        Args:
            element: Numerator coordinates, one per entry of :attr:`moduli`.

        Returns:
            tuple: The coordinates of the projection to ``H_u``.
        """
        moduli = self.moduli
        c = [Integer(x) for x in element]
        if len(c) != len(moduli):
            raise ValueError(f"Expected {len(moduli)} coordinates.")
        return tuple(
            sum((self.projector[j][k] * c[k] for k in range(len(c))), Integer(0)) % moduli[j]
            for j in range(len(c))
        )

    def project_character(self, numerators):
        """Return the numerators of ``chi o epsilon_u(s)`` for a character's numerators.

        Args:
            numerators: Character numerators at level ``space.exponent``.

        Returns:
            tuple: The numerators of the projected character.
        """
        moduli = self.moduli
        k = [Integer(x) for x in numerators]
        if len(k) != len(moduli):
            raise ValueError(f"Expected {len(moduli)} numerators.")
        return tuple(
            sum((k[j] * self.character_projector[j][l] for j in range(len(k))), Integer(0)) % moduli[l]
            for l in range(len(k))
        )

    def __repr__(self):
        kind = "self-dual" if self.self_dual else f"dual to {self.dual}"
        if self.singular:
            kind += ", singular"
        return (
            f"PrimaryBlock(q={self.prime}, f_u={self.factor}, {kind}, "
            f"F_u of degree {self.degree}, type {tuple(int(m) for m in self.type)})"
        )


def primary_blocks(space, deck):
    """Return the nonzero blocks ``H_u`` of ``H_q`` under the deck action.

    Blocks are ordered and labelled by the sorted irreducible factors of
    ``t^n - 1`` over GF(q) (by degree, then coefficients); labels of
    factors whose block is zero are skipped.

    Args:
        space: The :class:`PrimaryCharacterSpace` of ``H_q``.
        deck: The :class:`DeckAction` on the same homology group.

    Returns:
        tuple: The nonzero :class:`PrimaryBlock` objects.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``deck`` belongs to another homology group.
        ArithmeticError: An internal consistency check fails: the block of
            ``t - 1`` is not zero (it is, by [Pol26]_, Lemma 5.2.1), the
            blocks do not add up to ``H_q``, a block and its dual block have
            different types, or a character block has another type than its
            element block.

    Examples:
        The four-fold cover of ``T(4,5)`` at ``q = 5`` has the singular block
        of ``t + 1`` and the dual pair ``t + 2``, ``t + 3``::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, deck_action, primary_blocks)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(4, 5), 4)
            sage: for block in primary_blocks(PrimaryCharacterSpace(H, 5), deck_action(H)):
            ....:     print(block)
            PrimaryBlock(q=5, f_u=t + 1, self-dual, singular, F_u of degree 1, type (1,))
            PrimaryBlock(q=5, f_u=t + 2, dual to 2, F_u of degree 1, type (1,))
            PrimaryBlock(q=5, f_u=t + 3, dual to 1, F_u of degree 1, type (1,))
    """
    if not isinstance(space, PrimaryCharacterSpace):
        raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
    if not isinstance(deck, DeckAction):
        raise TypeError(f"Expected a DeckAction, got {type(deck)}.")
    if deck.homology is not space.homology:
        raise ValueError("The deck action belongs to a different homology group.")
    q = space.prime
    n = int(space.cover_degree)
    e = int(space.exponent)
    moduli = tuple(q ** k for k in space.exponents)
    factors, idempotents = _block_idempotents(q, n, e)
    element_deck = _element_numerator_matrix(space, deck)
    # chi o s has numerators k P with P the translate by s^(-(n-1)) = s.
    character_deck = deck.numerator_matrix(space, n - 1)
    labels = {f: label for label, f in enumerate(factors)}
    t = factors[0].parent().gen()
    blocks = []
    for label, (factor, idempotent) in enumerate(zip(factors, idempotents)):
        P = _evaluate_on_matrix(idempotent, element_deck, moduli, rows=True)
        Q = _evaluate_on_matrix(idempotent, character_deck, moduli, rows=False)
        generators, invariants = _span_invariants(P.columns(), moduli)
        character_generators, character_invariants = _span_invariants(Q.rows(), moduli)
        if invariants != character_invariants:
            raise ArithmeticError("A character block and its element block have different types.")
        if not generators:
            continue
        if factor == t - 1:
            raise ArithmeticError("The block of t - 1 is not zero.")
        block = PrimaryBlock(
            prime=q,
            moduli=moduli,
            label=label,
            factor=factor,
            dual=labels[_reciprocal(factor)],
            degree=int(factor.degree()),
            type=_module_type(invariants, q, int(factor.degree()), e),
            generators=generators,
            character_generators=character_generators,
            idempotent=idempotent,
            projector=tuple(tuple(int(x) for x in row) for row in P.rows()),
            character_projector=tuple(tuple(int(x) for x in row) for row in Q.rows()),
        )
        blocks.append(block)
    if sum(block.order_exponent for block in blocks) != space.order_exponent:
        raise ArithmeticError("The blocks do not add up to H_q.")
    by_label = {block.label: block for block in blocks}
    for block in blocks:
        partner = by_label.get(block.dual)
        if partner is None or partner.type != block.type:
            raise ArithmeticError("A block and its dual block have different types.")
    return tuple(blocks)



# ----------------------------------------------------------------------
# Existence of an invariant metabolizer (plan Step 12)
# ----------------------------------------------------------------------

def odd_self_dual_blocks(blocks):
    r"""Return the self-dual blocks of odd ``O_u``-length.

    If ``L`` is a deck-invariant metabolizer of an invariant linking form,
    then ``H/L`` is isomorphic to the contragredient dual of ``L``, so the
    multiplicity of a self-dual simple factor in ``H`` is twice its
    multiplicity in ``L``. Each such block therefore obstructs an invariant
    metabolizer, in every degree and for every invariant form.

    Args:
        blocks: The :class:`PrimaryBlock` objects of one primary part.

    Returns:
        tuple: The self-dual blocks of odd length.

    Raises:
        TypeError: An entry is not a PrimaryBlock.

    Examples:
        For ``T(2,9) # T(3,4)`` on the three-fold cover, ``H_2`` is a single
        self-dual block of length three::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, deck_action, invariant_metabolizer_exists,
            ....:     odd_self_dual_blocks, primary_blocks)
            sage: K = GeneralizedAlgebraicKnot.torus_knot(2, 9) + GeneralizedAlgebraicKnot.torus_knot(3, 4)
            sage: H = BranchedCoverHomology(K, 3)
            sage: blocks = primary_blocks(PrimaryCharacterSpace(H, 2), deck_action(H))
            sage: odd_self_dual_blocks(blocks)
            (PrimaryBlock(q=2, f_u=t^2 + t + 1, self-dual, F_u of degree 2, type (1, 1)),)
            sage: invariant_metabolizer_exists(blocks)
            False
    """
    blocks = tuple(blocks)
    if not all(isinstance(b, PrimaryBlock) for b in blocks):
        raise TypeError("Expected PrimaryBlock objects.")
    return tuple(b for b in blocks if b.self_dual and b.length % 2)


def invariant_metabolizer_exists(blocks, *, singular_metabolic=None):
    r"""Decide whether the linking form on ``H_q`` has a deck-invariant metabolizer.

    By W. Politarczyk, *Rigidity of linking forms of higher branched
    covers* [Pol26]_ (Cor. 1.1.2 and Prop. 5.4.13), the form on the
    regular blocks is metabolic exactly when every self-dual block has even
    length; pairs of dual blocks are hyperbolic. The singular block
    (``t = -1``, cover degree even) carries a multiple of the double-cover
    form, which is metabolic exactly when that form's ``q``-part is.

    Args:
        blocks: The :class:`PrimaryBlock` objects of one primary part.
        singular_metabolic: Whether the singular block's form is metabolic,
            if known.

    Returns:
        False if some self-dual block has odd length; otherwise True, unless
        a singular block is present and ``singular_metabolic`` is None, in
        which case None (undecided) or the given value.

    Raises:
        TypeError: An argument has the wrong type.

    Examples:
        On the three-fold cover of ``T(3,4)`` the only block is self-dual of
        even length; for ``T(4,5)`` on the four-fold cover the singular block
        has odd length::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     PrimaryCharacterSpace, deck_action, invariant_metabolizer_exists,
            ....:     primary_blocks)
            sage: def blocks(p, q, n, prime):
            ....:     H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(p, q), n)
            ....:     return primary_blocks(PrimaryCharacterSpace(H, prime), deck_action(H))
            sage: invariant_metabolizer_exists(blocks(3, 4, 3, 2))
            True
            sage: invariant_metabolizer_exists(blocks(4, 5, 4, 5))
            False
    """
    if singular_metabolic is not None and not isinstance(singular_metabolic, bool):
        raise TypeError("singular_metabolic must be a bool or None.")
    blocks = tuple(blocks)
    if odd_self_dual_blocks(blocks):
        return False
    if any(b.singular for b in blocks):
        return singular_metabolic
    return True
