r"""Twisted Alexander sliceness obstruction for GA-knots: square tests.

Theorem 1 of notes/ga-twisted-sliceness.tex states that a slice, or more
generally 2-solvable, GA-knot has, in each prime-power degree n, a
deck-invariant metabolizer L such that the zero-surgery order P_chi is a
square in F[t] for every nonzero character chi of prime-power order
vanishing on L. Every root of P_chi is a root of unity (Lemma 2), so by
Proposition 4 the square condition does not depend on the coefficient
field and is decided by the odd part of P_chi.

This module currently provides the first two stages of
IMPLEMENTATION-PLAN-twisted-sliceness.md:

* SquareCertificate and square_certificate implement the exact odd-part
  algorithm of Section 5 of the note, with a self-checking certificate.
* SurgeryOrderCache computes odd(P_chi) for a character on a signed sum by
  combining memoized component odd parts. By equation (1) and the
  connected-sum formula of Section 5,

      P_chi = D^(2 max(k-1, 0)) * prod_i P_(chi_i)   up to units,

  so odd(P_chi) = odd(prod_i odd(P_(chi_i))).
* VerdictTable stores the square verdict once per cyclic character
  subgroup and deck orbit (note, Section 7, "Orbit reductions").
"""

from dataclasses import dataclass

from sage.all import CyclotomicField, Integer, QQ, divisors, lcm, prod
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic

from gaknot.invariants.character import Character
from gaknot.invariants.finite_characters import (
    DeckAction,
    PrimaryCharacterSpace,
    canonical_generator,
    deck_orbit,
    subgroup_key,
)
from gaknot.invariants.twisted_alexander import twisted_alexander_h1_order


# ----------------------------------------------------------------------
# Step 1: odd parts and square certificates
# ----------------------------------------------------------------------

def _validated_polynomial(P):
    """Return P as a nonzero univariate polynomial over a field of characteristic zero.

    Polynomials over an integral domain such as ZZ move to its fraction field.

    Raises:
        TypeError: P is not a univariate polynomial.
        ValueError: P is zero or its coefficients have positive characteristic.
    """
    if not isinstance(getattr(P, "parent", lambda: None)(), PolynomialRing_generic):
        raise TypeError(f"Expected a univariate polynomial, got {type(P)}.")
    base = P.base_ring()
    if base.characteristic() != 0:
        raise ValueError("Coefficients must lie in a field of characteristic zero.")
    if not base.is_field():
        P = P.change_ring(base.fraction_field())
    if P.is_zero():
        raise ValueError("The zero polynomial has no odd part.")
    return P


def odd_part_and_root(P):
    r"""Return ``(O, g)`` with ``P.monic() == O * g**2`` and ``O`` square-free.

    This is the algorithm of Section 5 of the note. Start with ``U = P`` and
    ``O = 1``. While ``U`` is not constant, put ``G = gcd(U, U')`` and let
    ``B = U/G`` be the radical of ``U``, whose roots are those of
    multiplicity at least ``k`` in ``P`` at the ``k``-th pass. Replace ``O`` by
    ``O*B/gcd(O,B)^2``, which toggles exactly those roots, and ``U`` by ``G``.

    A root of multiplicity ``m`` lies in ``B_1, ..., B_m``. It ends in ``O``
    exactly when ``m`` is odd, and ``floor(m/2)`` of these radicals have even
    index, so ``g`` is the product of the even-index radicals. All gcds are
    monic, so ``O`` and ``g`` are monic.

    Args:
        P: A nonzero univariate polynomial over a field of characteristic
            zero, or over an integral domain of characteristic zero.

    Returns:
        The monic odd part ``O`` and the monic ``g``, in the parent of ``P``
        (over its fraction field when the base ring is not a field).

    Raises:
        TypeError: P is not a univariate polynomial.
        ValueError: P is zero or has coefficients of positive characteristic.
    """
    P = _validated_polynomial(P)
    one = P.parent().one()
    U, O, g = P.monic(), one, one
    index = 0
    while U.degree() > 0:
        index += 1
        G = U.gcd(U.derivative()).monic()
        B = U // G
        common = O.gcd(B).monic()
        O = (O * B) // common ** 2
        if index % 2 == 0:
            g *= B
        U = G
    return O.monic(), g.monic()


def odd_part(P):
    """Return the monic product of the roots of ``P`` of odd multiplicity.

    See :func:`odd_part_and_root` for the algorithm, accepted inputs and errors.
    """
    return odd_part_and_root(P)[0]


@dataclass(frozen=True)
class SquareCertificate:
    """Exact record that a polynomial is or is not a square.

    ``order == odd_part * square_root**2`` with all three polynomials monic
    and ``odd_part`` square-free. For a polynomial whose roots are roots of
    unity, such as an order P_chi of a GA-knot, Proposition 4 of the note
    shows that it is a square over any field exactly when ``odd_part == 1``.
    A nonconstant odd part, together with this identity and
    ``gcd(odd_part, odd_part') == 1``, certifies failure of the square test.
    """

    order: object
    odd_part: object
    square_root: object

    @property
    def field(self):
        """Return the coefficient field of the certificate."""
        return self.order.base_ring()

    @property
    def is_square(self):
        """Return whether the certified polynomial is a square."""
        return self.odd_part.degree() == 0

    def verify(self):
        """Recheck every claim of the certificate from its polynomials.

        Returns:
            True when all checks pass.

        Raises:
            ValueError: A check fails, naming the first failing claim.
        """
        order, odd, root = self.order, self.odd_part, self.square_root
        parent = order.parent()
        if odd.parent() is not parent or root.parent() is not parent:
            raise ValueError("All certificate polynomials must share one parent.")
        if order.is_zero() or not order.is_monic():
            raise ValueError("The certified order must be nonzero and monic.")
        if not odd.is_monic() or not root.is_monic():
            raise ValueError("The odd part and square root must be monic.")
        if order != odd * root ** 2:
            raise ValueError("The identity order == odd_part * square_root**2 fails.")
        if odd.gcd(odd.derivative()).degree() > 0:
            raise ValueError("The odd part is not square-free.")
        return True


def square_certificate(P):
    """Return the :class:`SquareCertificate` of the monic normalization of ``P``.

    Accepted inputs and errors are those of :func:`odd_part_and_root`.
    """
    P = _validated_polynomial(P)
    odd, root = odd_part_and_root(P)
    return SquareCertificate(P.monic(), odd, root)


# ----------------------------------------------------------------------
# Step 2: zero-surgery orders modulo squares, with component caching
# ----------------------------------------------------------------------

def _cyclotomic_order(field):
    """Return m with field == Q(zeta_m), using the order of its generator.

    QQ, which arises for the trivial character, counts as Q(zeta_1).
    """
    if field is QQ:
        return Integer(1)
    return Integer(field.gen().multiplicative_order())


def _descend_to_minimal_field(P):
    r"""Return P over the smallest Q(zeta_d), d | m, containing its coefficients.

    The torus-knot shortcuts compute orders over Q(zeta_m) for the knot's
    own m, even when the character is trivial. Combining such orders over
    the lcm of these fields makes the gcds of Step 1 needlessly expensive
    (PARI exhausts its stack over Q(zeta_195) for the HKL knot). The
    descent uses Sage's conversion, which is inverse to the coercion
    zeta_d -> zeta_m^(m/d) of _to_common_field, and is checked by a round
    trip. Divisors d = 2 mod 4 are skipped since Q(zeta_d) = Q(zeta_(d/2)).
    """
    field = P.base_ring()
    order = _cyclotomic_order(field)
    for d in divisors(order):
        if d == order:
            break
        if d % 4 == 2:
            continue
        smaller = CyclotomicField(d)
        try:
            candidate = P.change_ring(smaller)
        except (TypeError, ValueError):
            continue
        if candidate.change_ring(field) == P:
            return candidate
    return P


def _to_common_field(polynomials):
    """Move polynomials over cyclotomic fields into Q(zeta_L)[t], L the lcm.

    Sage's coercion CyclotomicField(a) -> CyclotomicField(L) for a | L sends
    zeta_a to zeta_L^(L/a), so both are evaluated at the standard complex
    embeddings. This is the compatible choice required by Section 5 of the note.
    """
    order = lcm([_cyclotomic_order(P.base_ring()) for P in polynomials] or [1])
    field = CyclotomicField(order)
    return [P.change_ring(field) for P in polynomials]


class SurgeryOrderCache:
    r"""Odd parts of zero-surgery orders for characters in one cover degree.

    For a character on a signed sum, the order of the filled manifold is
    ``D^(2 max(k-1, 0))`` times the product of the component orders, where
    ``k`` counts the nonzero restrictions (note, Section 5). The power of
    ``D`` is a square, so the odd part of the whole order is the odd part of
    the product of the component odd parts. Zero restrictions still
    contribute their own orders.

    Component certificates are memoized by cable description and character
    values, ignoring the sign of the summand: the transported marking on the
    orientation-reversed mirror gives the same order (note, Section 3).
    Each component order is first moved to the smallest cyclotomic field
    containing its coefficients, so the combined field stays small.
    """

    def __init__(self, cover_degree):
        """Create an empty cache for characters on n-fold covers.

        Raises:
            TypeError: The degree is not an integer.
            ValueError: The degree is smaller than two.
        """
        if isinstance(cover_degree, bool) or not isinstance(cover_degree, (int, Integer)):
            raise TypeError(f"cover_degree must be an integer, got {type(cover_degree)}.")
        if cover_degree < 2:
            raise ValueError(f"cover_degree must be at least two, got {cover_degree}.")
        self._cover_degree = Integer(cover_degree)
        self._components = {}

    @property
    def cover_degree(self):
        """Return the cyclic degree n shared by all cached characters."""
        return self._cover_degree

    def __len__(self):
        """Return the number of distinct component restrictions computed so far."""
        return len(self._components)

    def _validated_character(self, character):
        if not isinstance(character, Character):
            raise TypeError(f"Expected a Character object, got {type(character)}.")
        if character.homology.cover_degree != self._cover_degree:
            raise ValueError(
                f"Character lives on a degree {character.homology.cover_degree} cover, "
                f"but this cache uses degree {self._cover_degree}."
            )
        return character

    def component_certificate(self, component_character):
        """Return the memoized square certificate of one summand's surgery order.

        Args:
            component_character: A Character on a single signed iterated
                torus knot, as produced by Character.restrict_to_component.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character has another cover degree or lives on
                more than one summand.
        """
        character = self._validated_character(component_character)
        knot = character.homology.knot
        if len(knot) != 1:
            raise ValueError("Expected a character on a single connected-sum component.")
        _, cables = knot.description[0]
        key = (tuple(tuple(pair) for pair in cables), tuple(character.values))
        if key not in self._components:
            order = twisted_alexander_h1_order(knot, character, zero_surgery=True)
            self._components[key] = square_certificate(_descend_to_minimal_field(order))
        return self._components[key]

    def odd_part(self, character):
        """Return odd(P_chi) for the whole knot, in Q(zeta_L)[t].

        L is the lcm of the component coefficient fields, so the full order of
        twisted_alexander_h1_order coerces into the same ring.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character has another cover degree.
        """
        character = self._validated_character(character)
        parts = [
            self.component_certificate(component).odd_part
            for component in character.iter_component_characters()
        ]
        return odd_part(prod(_to_common_field(parts)))

    def passes_square_test(self, character):
        """Return whether P_chi is a square, i.e. whether its odd part is constant."""
        return self.odd_part(character).degree() == 0

    def full_certificate(self, character):
        """Return the certificate of the full order P_chi, without component shortcuts.

        Use this for stored obstruction certificates: it depends only on
        twisted_alexander_h1_order for the whole knot.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character has another cover degree.
        """
        character = self._validated_character(character)
        order = twisted_alexander_h1_order(
            character.homology.knot, character, zero_surgery=True
        )
        return square_certificate(order)


# ----------------------------------------------------------------------
# Step 5: verdicts per cyclic subgroup and deck orbit
# ----------------------------------------------------------------------

class VerdictTable:
    r"""Square verdicts for characters of one primary part, filled lazily.

    Characters generating the same cyclic subgroup have Galois-conjugate
    orders, and deck translates have equal orders (note, Section 7). The
    table therefore computes one odd part per deck orbit of cyclic
    subgroups, for the canonical generator of the first subgroup queried,
    and records the verdict for every subgroup in that orbit. Without a
    deck action each cyclic subgroup is its own orbit.

    ``evaluations`` counts the odd parts computed so far, i.e. the orbits
    met. Odd parts are kept for those representatives only, for use in
    certificates.
    """

    def __init__(self, space, cache, deck=None):
        """Create an empty table.

        Args:
            space: The PrimaryCharacterSpace of the characters to test.
            cache: A SurgeryOrderCache for the same cover degree.
            deck: Optional DeckAction on the same homology group.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: The cache or the deck action does not match ``space``.
        """
        if not isinstance(space, PrimaryCharacterSpace):
            raise TypeError(f"Expected a PrimaryCharacterSpace, got {type(space)}.")
        if not isinstance(cache, SurgeryOrderCache):
            raise TypeError(f"Expected a SurgeryOrderCache, got {type(cache)}.")
        if cache.cover_degree != space.cover_degree:
            raise ValueError("The cache and the character space use different cover degrees.")
        if deck is not None:
            if not isinstance(deck, DeckAction):
                raise TypeError(f"Expected a DeckAction or None, got {type(deck)}.")
            if deck.homology != space.homology:
                raise ValueError("The deck action belongs to a different homology group.")
        self._space = space
        self._cache = cache
        self._deck = deck
        self._verdicts = {}
        self._representatives = {}
        self._odd_parts = {}

    @property
    def space(self):
        """Return the PrimaryCharacterSpace of the table."""
        return self._space

    @property
    def evaluations(self):
        """Return the number of odd parts computed, one per orbit met."""
        return len(self._odd_parts)

    def __len__(self):
        """Return the number of cyclic subgroups with a known verdict."""
        return len(self._verdicts)

    def _evaluate(self, character):
        key = subgroup_key(self._space, character)
        if key not in self._verdicts:
            representative = canonical_generator(self._space, character)
            odd = self._cache.odd_part(representative)
            self._odd_parts[key] = (representative, odd)
            if self._deck is None:
                orbit = (representative,)
            else:
                orbit = deck_orbit(self._space, self._deck, representative)
            for member in orbit:
                member_key = subgroup_key(self._space, member)
                self._verdicts[member_key] = odd.degree() == 0
                self._representatives[member_key] = key
        return key

    def passes(self, character):
        """Return whether ``P_chi`` is a square, computing it only for a new orbit.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character is zero or not a character of ``H_q``.
        """
        return self._verdicts[self._evaluate(character)]

    def passes_vector(self, vector):
        """Return the verdict for the order-``q`` character with these F_q coordinates."""
        return self.passes(self._space.character_from_vector(vector))

    def representative(self, character):
        """Return ``(representative, odd_part)`` of the orbit evaluated for ``character``.

        The odd part belongs to the representative; the queried character has
        a Galois-conjugate odd part of the same degree.
        """
        key = self._evaluate(character)
        return self._odd_parts[self._representatives[key]]
