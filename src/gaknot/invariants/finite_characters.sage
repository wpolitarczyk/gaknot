r"""Primary character spaces of finite branched-cover homology.

Section 6 of notes/ga-twisted-sliceness.tex splits the search for a
metabolizer by primes: for a finite group ``H = H_1(Sigma_n K)`` with
primary decomposition ``H = ⊕_q H_q``, an invariant metabolizer is a sum
of invariant primary metabolizers, and every character of prime-power
order is supported on a single ``H_q``. Each prime can therefore be
treated separately.

This module records the characters of one ``H_q`` in the *structural*
basis of :class:`BranchedCoverHomology`, never in a canonical Smith form,
because the twisted order depends on the marked character (note,
Section 7, "Coordinates"). For structural factors ``Z/d_i``, the
``q``-primary part is ``⊕_i Z/q^(v_q(d_i))`` over the positions with
``q | d_i``. A character killed by ``q^a`` takes the generator values

    x_i = k_i / gcd(d_i, q^a) = k_i / q^min(v_q(d_i), a)   (mod 1)

on those positions and zero elsewhere.

When the order ``|H_q|`` is not a square, ``H_q`` has no metabolizer and
the knot is not slice (note, Section 6). Otherwise ``|H_q| = q^(2 kappa)``,
and a metabolizer of ``H_q`` has order ``q^kappa``.
"""

from dataclasses import dataclass, field

from sage.all import GF, Integer, QQ, VectorSpace, is_prime, lcm, prod

from gaknot.invariants.H1_branched_cover import BranchedCoverHomology
from gaknot.invariants.character import Character, character_from_flat_values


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

    Raises:
        TypeError: The argument is not a BranchedCoverHomology.
        ValueError: The group has a free summand.
    """
    homology = _validated_finite_homology(homology)
    return prod((Integer(d) for d in homology.all_invariant_factors), Integer(1))


def character_order(character):
    """Return the exact order of a character, the lcm of its value denominators.

    Raises:
        TypeError: The argument is not a Character.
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
            The :class:`Character` with value ``k_j / q^min(exponents[j], a)``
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

    Raises:
        TypeError: The argument is not a BranchedCoverHomology.
        ValueError: The group has a free summand.
        ArithmeticError: A prime-power degree ``p^nu`` has ``p | |H_1|``.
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
