r"""Twisted Alexander sliceness obstruction for GA-knots: square tests.

Theorem 1 of notes/ga-twisted-sliceness.tex, which applies the metabolicity
theorem of Miller and Powell [MP18]_ to GA-knots, states that a slice, or more
generally 2-solvable, GA-knot has, in each prime-power degree n, a
deck-invariant metabolizer L such that the zero-surgery order P_chi is a
square in F[t] for every nonzero character chi of prime-power order
vanishing on L. Every root of P_chi is a root of unity (Lemma 2), so by
Proposition 4 the square condition does not depend on the coefficient
field and is decided by the odd part of P_chi.

The module provides, in order:

* :class:`SquareCertificate` and :func:`square_certificate` implement the
  exact odd-part algorithm of Section 5 of the note, with a self-checking
  certificate.
* :class:`SurgeryOrderCache` computes odd(P_chi) for a character on a signed
  sum by combining memoized component odd parts. By equation (1) and the
  connected-sum formula of Section 5,

  .. math::

      P_\chi = D^{2\max(k-1, 0)} \prod_i P_{\chi_i} \quad\text{up to units,}

  so odd(P_chi) = odd(prod_i odd(P_(chi_i))).
* :class:`VerdictTable` stores the square verdict once per cyclic character
  subgroup and deck orbit (note, Section 7, "Orbit reductions").
* :func:`search_passing_subspace` decides one prime without a linking matrix
  (Corollary 5): if the knot is slice, the order-q characters vanishing on
  the metabolizer contain a subspace of dimension at least ceil(kappa/e),
  invariant under the deck action, all of whose lines pass. The prime is
  obstructed when no such subspace exists.
* :func:`search_passing_subgroup` tests characters of every order, looking
  for an invariant subgroup of order exactly q^kappa, optionally restricted
  by a supplied linking form.
* :func:`search_passing_block_subgroup` searches sums of submodules of the
  blocks of the deck action that satisfy the type condition of Lemma 6, the
  condition for their annihilator to be a metabolizer of some invariant
  linking form.
* :func:`twisted_sliceness_obstruction` runs the test in one prime-power
  degree and returns a :class:`TwistedSlicenessResult`, with one
  :class:`PrimeObstructionRecord` per prime and certificates that
  ``verify()`` rechecks from scratch. A self-dual block of odd length rules
  out an invariant metabolizer outright (Corollary 7). An obstruction shows
  that the knot is not 2-solvable, hence not slice; an inconclusive result
  is not evidence of sliceness.

Section 6.5 of the note explains every step of the driver exactly, with a
flowchart (Figure 1) that points each step to the result it rests on, and
Section 6.6 tabulates where the block analysis of Section 6.3 is implemented.
"""

import os
from dataclasses import dataclass
from itertools import product as cartesian_product

from sage.all import (
    CyclotomicField,
    GF,
    Integer,
    QQ,
    VectorSpace,
    ZZ,
    divisors,
    gcd,
    inverse_mod,
    is_prime,
    lcm,
    prod,
    vector,
)
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic

from gaknot.core.gaknot import GeneralizedAlgebraicKnot
from gaknot.invariants.H1_branched_cover import BranchedCoverHomology
from gaknot.invariants.character import Character
from gaknot.invariants.finite_characters import (
    DeckAction,
    PrimaryCharacterSpace,
    StructuralLinkingForm,
    canonical_generator,
    deck_action,
    deck_orbit,
    PrimaryBlock,
    _module_type,
    _span_invariants,
    homology_order,
    invariant_metabolizer_exists,
    odd_self_dual_blocks,
    primary_blocks,
    primary_character_spaces,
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

    Examples:
        ::

            sage: from gaknot import odd_part_and_root
            sage: R.<t> = QQ[]
            sage: odd_part_and_root((t - 1)^3 * (t + 1)^2 * (t^2 + t + 1))
            (t^3 - 1, t^2 - 1)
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

    Args:
        P: A nonzero univariate polynomial, as for :func:`odd_part_and_root`.

    Returns:
        The monic odd part of ``P``.

    Examples:
        The order of the order-three character of ``T(2,9)`` is the cyclotomic
        polynomial of order nine, which is square-free::

            sage: from gaknot import odd_part
            sage: R.<t> = QQ[]
            sage: odd_part(cyclotomic_polynomial(9)(t))
            t^6 + t^3 + 1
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

    Attributes:
        order: The monic polynomial certified.
        odd_part: Its monic, square-free odd part.
        square_root: The monic polynomial ``g`` with
            ``order == odd_part * g**2``.

    Examples:
        See :func:`square_certificate`.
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

    Args:
        P: A nonzero univariate polynomial, as for :func:`odd_part_and_root`.

    Returns:
        SquareCertificate: The certificate.

    Examples:
        ::

            sage: from gaknot import square_certificate
            sage: R.<t> = QQ[]
            sage: certificate = square_certificate((t - 1)^3 * (t + 1)^2 * (t^2 + t + 1))
            sage: certificate.odd_part, certificate.square_root
            (t^3 - 1, t^2 - 1)
            sage: certificate.is_square, certificate.verify()
            (False, True)
            sage: square_certificate((t^2 + 1)^2).is_square
            True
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
    the lcm of these fields makes the odd-part gcds needlessly expensive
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

    Examples:
        On ``T(2,5) # -T(2,5)``, the character supported on one summand
        fails the square test and the diagonal one passes::

            sage: from gaknot import BranchedCoverHomology, Character, GeneralizedAlgebraicKnot, SurgeryOrderCache
            sage: T25 = GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: H = BranchedCoverHomology(T25 - T25, 2)
            sage: cache = SurgeryOrderCache(2)
            sage: one_sided = Character(H, [[[1/5]], [[0]]])
            sage: cache.odd_part(one_sided)
            t^2 + (zeta5^3 + zeta5^2 + 1)*t + 1
            sage: cache.passes_square_test(Character(H, [[[1/5]], [[4/5]]]))
            True

        The order-three character of ``T(2,9)`` gives the cyclotomic
        polynomial of order nine::

            sage: chi = Character(BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(2, 9), 2), [[[1/3]]])
            sage: cache.full_certificate(chi)
            SquareCertificate(order=t^6 + t^3 + 1, odd_part=t^6 + t^3 + 1, square_root=1)
    """

    def __init__(self, cover_degree):
        """Create an empty cache for characters on n-fold covers.

        Args:
            cover_degree: The cyclic degree ``n >= 2`` of the characters.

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

        Returns:
            SquareCertificate: The certificate of the summand's order, over the
            smallest cyclotomic field containing its coefficients.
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

        Args:
            character: A
                :class:`~gaknot.invariants.character.Character` of degree
                ``cover_degree``.

        Returns:
            The monic odd part of the zero-surgery order.
        """
        character = self._validated_character(character)
        parts = [
            self.component_certificate(component).odd_part
            for component in character.iter_component_characters()
        ]
        return odd_part(prod(_to_common_field(parts)))

    def passes_square_test(self, character):
        """Return whether P_chi is a square, i.e. whether its odd part is constant.

        Args:
            character: A
                :class:`~gaknot.invariants.character.Character` of degree
                ``cover_degree``.

        Returns:
            bool: Whether the order is a square.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character has another cover degree.
        """
        return self.odd_part(character).degree() == 0

    def full_certificate(self, character):
        """Return the certificate of the full order P_chi, without component shortcuts.

        Use this for stored obstruction certificates: it depends only on
        twisted_alexander_h1_order for the whole knot.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character has another cover degree.

        Args:
            character: A
                :class:`~gaknot.invariants.character.Character` of degree
                ``cover_degree``.

        Returns:
            SquareCertificate: The certificate of the whole order.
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

    Examples:
        The six order-five characters of ``T(2,5) # -T(2,5)`` up to scalars
        lie on three lines, so after three queries every verdict is known::

            sage: from gaknot import (BranchedCoverHomology, Character, GeneralizedAlgebraicKnot,
            ....:     SurgeryOrderCache, VerdictTable, deck_action, primary_character_spaces)
            sage: T25 = GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: H = BranchedCoverHomology(T25 - T25, 2)
            sage: (space,) = primary_character_spaces(H)
            sage: table = VerdictTable(space, SurgeryOrderCache(2), deck_action(H))
            sage: table.passes(Character(H, [[[1/5]], [[4/5]]]))
            True
            sage: table.passes_vector((1, 0)), table.passes_vector((0, 1))
            (False, False)
            sage: table.evaluations
            3
    """

    def __init__(self, space, cache, deck=None):
        """Create an empty table.

        Args:
            space: The
                :class:`~gaknot.invariants.finite_characters.PrimaryCharacterSpace`
                of the characters to test.
            cache: A :class:`SurgeryOrderCache` for the same cover degree.
            deck: Optional
                :class:`~gaknot.invariants.finite_characters.DeckAction` on the
                same homology group.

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
    def deck(self):
        """Return the DeckAction used for orbit reduction, or None."""
        return self._deck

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

        Args:
            character: A nonzero character of the table's primary part.

        Returns:
            bool: Whether ``P_chi`` is a square.
        """
        return self._verdicts[self._evaluate(character)]

    def passes_vector(self, vector):
        """Return the verdict for the order-``q`` character with these F_q coordinates.

        Args:
            vector: Coordinates in ``F_q^rank`` of a nonzero order-``q``
                character.

        Returns:
            bool: Whether its order is a square.
        """
        return self.passes(self._space.character_from_vector(vector))

    def representative(self, character):
        """Return ``(representative, odd_part)`` of the orbit evaluated for ``character``.

        The odd part belongs to the representative; the queried character has
        a Galois-conjugate odd part of the same degree.

        Args:
            character: A nonzero character of the table's primary part.

        Returns:
            tuple: The orbit representative, a
            :class:`~gaknot.invariants.character.Character`, and its odd part.

        Raises:
            TypeError: The argument is not a Character.
            ValueError: The character is zero or not a character of ``H_q``.
        """
        key = self._evaluate(character)
        return self._odd_parts[self._representatives[key]]


# ----------------------------------------------------------------------
# Step 6: search for a passing subspace without a linking matrix
# ----------------------------------------------------------------------

class _SearchLimitReached(Exception):
    """Internal signal that the node budget of a subspace search is spent."""


def _normalized_line(entries, prime):
    """Scale an F_q vector, given by integer entries, so its first nonzero entry is one."""
    for entry in entries:
        if entry % prime:
            unit = inverse_mod(entry, prime)
            return tuple(int((x * unit) % prime) for x in entries)
    raise ValueError("The zero vector spans no line.")


def _line_tuples(prime, rank):
    """Return every normalized line of ``F_q^rank`` as an integer tuple, in increasing order.

    The order is that of projective_points, without building Sage vectors.
    """
    lines = []
    for lead in range(rank - 1, -1, -1):
        prefix = (0,) * lead + (1,)
        for rest in cartesian_product(range(int(prime)), repeat=rank - lead - 1):
            lines.append(prefix + rest)
    return lines


def _search_subspace(prime, rank, passing, target, dual=None, limit=10**5, candidates=None,
                     maximum=None):
    r"""Find a subspace of ``F_q^rank`` of dimension ``>= target`` with all lines passing.

    Args:
        prime: The prime ``q``.
        rank: The dimension of the ambient space.
        passing: Either a set of normalized passing lines (integer tuples),
            or a function returning whether a normalized line passes. A
            function is called only for lines the search reaches, so the
            caller can compute verdicts lazily.
        target: The required dimension, at least one.
        dual: An optional F_q matrix ``G``; if given, the subspace must be
            invariant under ``x -> x G``.
        limit: The maximal number of search nodes.
        candidates: With a verdict function, every normalized line in
            increasing order, e.g. ``_line_tuples(prime, rank)``.
        maximum: Optional largest admissible dimension; larger subspaces
            are pruned before their lines are tested.

    Returns:
        ``(witness, nodes)`` where ``witness`` is the echelonized subspace or
        None, and ``nodes`` counts the visited search nodes.

    Raises:
        _SearchLimitReached: More than ``limit`` nodes would be visited.

    The search is complete. Order the passing lines. A subspace ``U`` all of
    whose lines pass is reached by adding, at each step, the least passing
    line of ``U`` outside the current subspace ``W``; these lines increase,
    so it suffices to try lines after the last one added. In invariant mode
    each step adds the cyclic submodule of the new line; every invariant
    subspace is a sum of cyclic submodules, and the same argument applies.
    A subspace reached again is explored again only from an earlier start.
    Every new vector of an extension is checked, never only a basis,
    because the square condition is not linear (note, Section 6).

    With a verdict function the candidates are all lines and failing ones
    are skipped, which visits the passing lines in the same order. The run
    depends only on the verdicts it asks for: rerunning it with every
    unasked line counted as passing asks the same questions, so the
    failing lines it met certify a negative answer on their own.
    """
    space = VectorSpace(GF(prime), rank)
    if callable(passing):
        if candidates is None:
            raise ValueError("A verdict function needs the ordered candidate lines.")
        verdict = passing
        order = list(candidates)
    else:
        verdict = passing.__contains__
        order = sorted(passing)
    best_start = {}
    nodes = 0

    def extend(subspace, vector):
        generators = list(subspace.basis()) + [vector]
        if dual is not None:
            image = vector
            for _ in range(rank):
                image = image * dual
                generators.append(image)
        return space.subspace(generators)

    def new_lines_pass(old, new):
        for element in new:
            if element.is_zero() or element in old:
                continue
            if not verdict(_normalized_line([int(x) for x in element], prime)):
                return False
        return True

    def explore(subspace, start):
        nonlocal nodes
        nodes += 1
        if nodes > limit:
            raise _SearchLimitReached()
        if subspace.dimension() >= target:
            return subspace
        for index in range(start, len(order)):
            vector = space(list(order[index]))
            if vector in subspace or not verdict(order[index]):
                continue
            larger = extend(subspace, vector)
            if maximum is not None and larger.dimension() > maximum:
                continue
            key = tuple(tuple(int(x) for x in row) for row in larger.basis_matrix().rows())
            if best_start.get(key, len(order) + 1) <= index + 1:
                continue
            best_start[key] = index + 1
            if not new_lines_pass(subspace, larger):
                continue
            found = explore(larger, index + 1)
            if found is not None:
                return found
        return None

    witness = explore(space.subspace([]), 0)
    return witness, nodes


@dataclass(frozen=True)
class SubspaceSearchResult:
    """Outcome of the search of Corollary 5 for one prime.

    ``witness`` is the echelon basis, as integer tuples, of a subspace of
    order-``q`` characters of dimension at least ``target_dimension`` all of
    whose lines pass (and which is deck invariant when ``invariant``), or
    None. The prime is obstructed exactly when the search was complete and
    found no witness. A witness does not show that a metabolizer passes:
    the search ignores isotropy and higher-order characters.

    Admissible dimensions run from ``target_dimension`` to ``half_rank``:
    the annihilator of a metabolizer has order ``q^kappa``, so its
    order-``q`` part has dimension at most ``kappa``. When
    ``candidates_exist`` is false, no invariant subspace of an admissible
    dimension exists at all, and no square verdict was needed.

    ``passing_lines`` and ``failing_lines`` list the lines whose verdict the
    search asked for, out of ``total_lines``. A complete search without a
    witness asks for every line, since it tries each one from the empty
    subspace, unless no candidate subspace exists.

    Attributes:
        prime: The prime ``q``.
        rank: The dimension of the space of order-``q`` characters.
        half_rank: ``kappa``, with ``|H_q| = q^(2 kappa)``.
        exponent: ``e``, with exponent ``q^e`` of ``H_q``.
        target_dimension: ``ceil(kappa/e)``.
        invariant: Whether deck invariance was required.
        witness: The echelon basis of a passing subspace, or None.
        nodes: The number of search nodes visited.
        complete: Whether the search finished within its limit.
        passing_lines: The evaluated lines that pass.
        failing_lines: The evaluated lines that fail.
        total_lines: The number of order-``q`` lines.
        candidates_exist: Whether an admissible subspace exists at all.

    Examples:
        See :func:`search_passing_subspace`.
    """

    prime: Integer
    rank: Integer
    half_rank: Integer
    exponent: Integer
    target_dimension: Integer
    invariant: bool
    witness: object
    nodes: int
    complete: bool
    passing_lines: tuple
    failing_lines: tuple
    total_lines: int
    candidates_exist: bool = True

    @property
    def obstructed(self):
        """Return whether no admissible subspace exists for this prime."""
        return self.complete and self.witness is None

    @property
    def reason(self):
        """Return a short explanation of the outcome."""
        if not self.complete:
            return "search limit reached"
        if self.witness is not None:
            kind = "an invariant" if self.invariant else "a"
            return f"{kind} subspace of dimension {len(self.witness)} passes"
        if not self.candidates_exist:
            return (
                f"no invariant subspace of dimension between {self.target_dimension} "
                f"and {self.half_rank} exists, so H_1 has no invariant metabolizer"
            )
        if not self.passing_lines:
            return f"every order-{self.prime} character fails the square test"
        return (
            f"no {'invariant ' if self.invariant else ''}subspace of dimension "
            f">= {self.target_dimension} has all lines passing"
        )


def search_passing_subspace(table, *, invariant=True, limit=10**5):
    r"""Decide one prime by Corollary 5 of the note, without a linking matrix.

    Search for a subspace of order-``q`` characters of dimension between
    ``ceil(kappa/e)`` and ``kappa``, invariant under the dual deck action when
    ``invariant`` is true, all of whose lines pass. A line is evaluated
    through ``table``, whose deck orbits keep the number of twisted
    computations small, only when the search reaches it, so a witness found
    early leaves most lines unevaluated.

    Args:
        table: A VerdictTable; it must carry a deck action when
            ``invariant`` is true.
        invariant: Require deck invariance, as Theorem 1 allows.
        limit: The maximal number of search nodes; beyond it the result is
            incomplete and not an obstruction.

    Returns:
        A :class:`SubspaceSearchResult`.

    Raises:
        TypeError: ``table`` is not a VerdictTable.
        ValueError: Invariance is requested without a deck action, the
            limit is not a positive integer, or ``|H_q|`` is not a square
            (then no metabolizer exists, which callers report directly).

    Examples:
        On ``T(2,5) # -T(2,5)`` the diagonal line passes, after evaluating
        three of the six lines::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     SurgeryOrderCache, VerdictTable, deck_action, primary_character_spaces,
            ....:     search_passing_subspace)
            sage: def table(knot):
            ....:     H = BranchedCoverHomology(knot, 2)
            ....:     (space,) = primary_character_spaces(H)
            ....:     return VerdictTable(space, SurgeryOrderCache(2), deck_action(H))
            sage: T25 = GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: result = search_passing_subspace(table(T25 - T25))
            sage: result.obstructed, result.witness
            (False, ((1, 1),))
            sage: result.failing_lines, result.total_lines
            (((0, 1), (1, 0)), 6)

        For ``T(2,9)`` the only order-three line fails::

            sage: result = search_passing_subspace(table(GeneralizedAlgebraicKnot.torus_knot(2, 9)))
            sage: result.obstructed, result.reason
            (True, 'every order-3 character fails the square test')
    """
    if not isinstance(table, VerdictTable):
        raise TypeError(f"Expected a VerdictTable, got {type(table)}.")
    if isinstance(limit, bool) or not isinstance(limit, (int, Integer)) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    if invariant and table.deck is None:
        raise ValueError("An invariant search needs a VerdictTable with a deck action.")
    space = table.space
    kappa = space.half_rank
    target = (kappa + space.exponent - 1) // space.exponent

    ambient = space.order_q_space()
    verdicts = {}

    def passes(line):
        known = verdicts.get(line)
        if known is None:
            known = verdicts[line] = table.passes_vector(ambient(list(line)))
        return known

    candidates = _line_tuples(space.prime, space.rank)
    dual = table.deck.order_q_dual_matrix(space) if invariant else None
    exists = True
    if invariant:
        # A group-theoretic check first: without any invariant subspace of an
        # admissible dimension there is no invariant metabolizer.
        try:
            some, _ = _search_subspace(
                space.prime, space.rank, lambda line: True, target, dual, limit,
                candidates, kappa,
            )
            exists = some is not None
        except _SearchLimitReached:
            exists = True
    if exists:
        try:
            witness, nodes = _search_subspace(
                space.prime, space.rank, passes, target, dual, limit, candidates, kappa
            )
            complete = True
        except _SearchLimitReached:
            witness, nodes, complete = None, int(limit), False
    else:
        witness, nodes, complete = None, 0, True
    if witness is not None:
        witness = tuple(tuple(int(x) for x in row) for row in witness.basis_matrix().rows())
    return SubspaceSearchResult(
        prime=space.prime,
        rank=Integer(space.rank),
        half_rank=kappa,
        exponent=space.exponent,
        target_dimension=Integer(target),
        invariant=bool(invariant),
        witness=witness,
        nodes=nodes,
        complete=complete,
        passing_lines=tuple(sorted(line for line, ok in verdicts.items() if ok)),
        failing_lines=tuple(sorted(line for line, ok in verdicts.items() if not ok)),
        total_lines=len(candidates),
        candidates_exist=exists,
    )


# ----------------------------------------------------------------------
# Step 7: exact search over subgroups of the character group
# ----------------------------------------------------------------------

def _add(x, y, moduli):
    return tuple((a + b) % m for a, b, m in zip(x, y, moduli))


def _element_order(x, moduli):
    """Return the order of an element of ``⊕ Z/m_j`` given by residues ``x``."""
    return lcm([m // gcd(a, m) for a, m in zip(x, moduli)] or [1])


def _canonical_numerators(x, moduli):
    """Return the least unit multiple of ``x``: the canonical generator of ``<x>``.

    In numerator coordinates at the top level the order of tuples agrees
    with the order of character values, so this is the numerator tuple of
    :func:`~gaknot.invariants.finite_characters.canonical_generator`.
    """
    order = int(_element_order(x, moduli))
    if order == 1:
        raise ValueError("The zero element generates the trivial subgroup.")
    return min(
        tuple((u * a) % m for a, m in zip(x, moduli))
        for u in range(1, order)
        if gcd(u, order) == 1
    )


def _cyclic_subgroup_numerators(moduli):
    """Return the canonical generators of all nonzero cyclic subgroups, by order then value."""
    found = set()
    for x in cartesian_product(*[range(m) for m in moduli]):
        if any(x):
            found.add(_canonical_numerators(x, moduli))
    return sorted(found, key=lambda x: (_element_order(x, moduli), x))


def _apply_rows(x, rows, moduli):
    """Return ``x M`` for the integer matrix with the given rows, reduced entrywise."""
    return tuple(
        sum(a * row[j] for a, row in zip(x, rows)) % m for j, m in enumerate(moduli)
    )


def _search_subgroup(moduli, target_order, passing, candidates, deck_rows=None,
                     accept=None, limit=10**5, admissible=None):
    r"""Find a subgroup of ``⊕ Z/m_j`` of order exactly ``target_order`` whose elements pass.

    Args:
        moduli: The orders ``q^e_j`` of the cyclic factors.
        target_order: The required order ``q^kappa``.
        passing: A function deciding whether a nonzero element passes; it
            is called only for elements of subgroups the search builds.
        candidates: Canonical generators of cyclic subgroups, in a fixed
            order with nondecreasing element orders.
        deck_rows: Optional rows of an automorphism ``M``; the subgroup must
            then be invariant under ``x -> x M``.
        accept: Optional predicate on a complete subgroup (a frozenset of
            elements); a subgroup it rejects is not a witness.
        limit: The maximal number of search nodes.
        admissible: Optional predicate on intermediate subgroups. It must
            hold for every subgroup of an acceptable witness; a subgroup it
            rejects is pruned before its new elements are tested.

    Returns:
        ``(witness, generators, nodes)``: the witness as a frozenset of
        elements and the candidates added to build it, or ``(None, (), nodes)``.

    Raises:
        _SearchLimitReached: More than ``limit`` nodes would be visited.

    The argument of _search_subspace applies: a subgroup ``U`` of the
    required order whose elements pass is reached by adding, at each step,
    the least candidate in ``U`` outside the current subgroup ``W``, together
    with its deck translates. Each ``W`` lies in ``U``, so a subgroup larger
    than the target is pruned before its new elements are tested; in
    particular, characters of too large an order are never evaluated. The
    run depends only on the verdicts it asks for.
    """
    zero = tuple(0 for _ in moduli)
    best_start = {}
    nodes = 0

    def closure(elements, generator):
        generators = [generator]
        if deck_rows is not None:
            image = _apply_rows(generator, deck_rows, moduli)
            while image != generator:
                generators.append(image)
                image = _apply_rows(image, deck_rows, moduli)
        group = set(elements)
        for g in generators:
            if g in group:
                continue
            multiples = []
            x = g
            while x != zero:
                multiples.append(x)
                x = _add(x, g, moduli)
            group = group | {_add(w, m, moduli) for w in group for m in multiples}
            if len(group) > target_order:
                return None
        return frozenset(group)

    def explore(group, start, path):
        nonlocal nodes
        nodes += 1
        if nodes > limit:
            raise _SearchLimitReached()
        if len(group) == target_order:
            if accept is None or accept(group):
                return group, path
            return None
        for index in range(start, len(candidates)):
            candidate = candidates[index]
            if candidate in group:
                continue
            larger = closure(group, candidate)
            if larger is None:
                continue
            if best_start.get(larger, len(candidates) + 1) <= index + 1:
                continue
            best_start[larger] = index + 1
            if admissible is not None and not admissible(larger):
                continue
            if not all(passing(x) for x in sorted(larger - group)):
                continue
            found = explore(larger, index + 1, path + (candidate,))
            if found is not None:
                return found
        return None

    found = explore(frozenset([zero]), 0, ())
    if found is None:
        return None, (), nodes
    return found[0], found[1], nodes


@dataclass(frozen=True)
class SubgroupSearchResult:
    """Outcome of the exact search of Corollary 5 for one prime.

    Elements of the character group of ``H_q`` are numerator tuples at level
    ``exponent``, as in
    :meth:`~gaknot.invariants.finite_characters.PrimaryCharacterSpace.character`.
    The ``witness`` lists generators of an invariant (when ``invariant``)
    subgroup of order ``q^half_rank`` all of whose nonzero characters pass,
    or is None. ``passing_subgroups`` and ``failing_subgroups`` hold the
    canonical generators of the cyclic subgroups whose verdict was asked
    for, out of ``total_subgroups``. When ``candidates_exist`` is false, no
    invariant subgroup of order ``q^half_rank`` exists at all, so ``H_1`` has
    no invariant metabolizer and no square verdict was needed.

    With a supplied linking form (``uses_linking_form``), candidates must
    also have a metabolizer as annihilator. A witness is then a genuine
    invariant metabolizer all of whose characters at this prime pass; its
    generators, in structural coordinates, are ``metabolizer``.

    Attributes:
        prime: The prime ``q``.
        half_rank: ``kappa``, with ``|H_q| = q^(2 kappa)``.
        exponent: ``e``, with exponent ``q^e`` of ``H_q``.
        invariant: Whether deck invariance was required.
        witness: Generators of a passing subgroup, or None.
        nodes: The number of search nodes visited.
        complete: Whether the search finished within its limit.
        passing_subgroups: Canonical generators of the evaluated cyclic
            subgroups that pass.
        failing_subgroups: Those that fail.
        total_subgroups: The number of candidate cyclic subgroups.
        candidates_exist: Whether an admissible subgroup exists at all.
        uses_linking_form: Whether a supplied linking form restricted the
            candidates.
        metabolizer: Generators of the surviving metabolizer, or None.
        uses_rigidity: Whether the candidates were sums of block submodules
            filtered by the type condition of Lemma 6 of the note.

    Examples:
        See :func:`search_passing_subgroup` and
        :func:`search_passing_block_subgroup`.
    """

    prime: Integer
    half_rank: Integer
    exponent: Integer
    invariant: bool
    witness: object
    nodes: int
    complete: bool
    passing_subgroups: tuple
    failing_subgroups: tuple
    total_subgroups: int
    candidates_exist: bool = True
    uses_linking_form: bool = False
    metabolizer: object = None
    uses_rigidity: bool = False

    @property
    def obstructed(self):
        """Return whether no admissible subgroup exists for this prime."""
        return self.complete and self.witness is None

    @property
    def reason(self):
        """Return a short explanation of the outcome."""
        kind = "invariant " if self.invariant else ""
        if not self.complete:
            return "block search limit reached" if self.uses_rigidity else "subgroup search limit reached"
        if self.uses_rigidity:
            order = f"{self.prime}^{self.half_rank}"
            if self.witness is not None:
                return (
                    f"an invariant subgroup of order {order} that can annihilate a "
                    "metabolizer has every character passing"
                )
            if not self.candidates_exist:
                return (
                    f"no invariant subgroup of order {order} can annihilate a "
                    "metabolizer, so H_1 has no invariant metabolizer"
                )
            return (
                f"no invariant subgroup of order {order} that can annihilate a "
                "metabolizer has every character passing"
            )
        if self.uses_linking_form:
            if self.witness is not None:
                return (
                    f"an {kind}metabolizer of the supplied linking form has every "
                    f"order-{self.prime}-power character passing"
                )
            if not self.candidates_exist:
                return f"the supplied linking form has no {kind}metabolizer"
            return (
                f"no {kind}metabolizer of the supplied linking form has every "
                "character passing"
            )
        if self.witness is not None:
            article = "an" if self.invariant else "a"
            return (
                f"{article} {kind}subgroup of order {self.prime}^{self.half_rank} "
                "has every character passing"
            )
        if not self.candidates_exist:
            return (
                f"no invariant subgroup of order {self.prime}^{self.half_rank} exists, "
                "so H_1 has no invariant metabolizer"
            )
        return (
            f"no {kind}subgroup of order {self.prime}^{self.half_rank} "
            "has every character passing"
        )


def search_passing_subgroup(table, *, invariant=True, limit=10**5, accept=None,
                            linking_form=None):
    r"""Decide one prime by the exact condition of Corollary 5.

    If the knot is slice, the characters of ``H_q`` passing the square test,
    together with zero, contain a deck-invariant subgroup of order exactly
    ``q^kappa`` (the annihilator of a metabolizer). Search for one, testing
    every nonzero character at its own order. For elementary ``H_q`` this
    is the search of :func:`search_passing_subspace` with exact dimension
    ``kappa``; for higher exponents it is stronger, since characters of
    order above ``q`` count. Verdicts are evaluated lazily through ``table``.

    Args:
        table: A VerdictTable; it must carry a deck action when
            ``invariant`` is true.
        invariant: Require deck invariance, as Theorem 1 allows.
        limit: The node budget; beyond it the result is incomplete.
        accept: Optional predicate on complete candidate subgroups, given as
            frozensets of numerator tuples.
        linking_form: Optional StructuralLinkingForm on ``table``'s homology
            group. Candidates must then have a metabolizer as annihilator
            (note, Section 6); this prunes candidates and turns a witness
            into a genuine metabolizer.

    Returns:
        A :class:`SubgroupSearchResult`.

    Raises:
        TypeError: ``table`` or ``linking_form`` has the wrong type.
        ValueError: As for :func:`search_passing_subspace`, or the form
            lives on another homology group.

    Examples:
        For ``T(2,9)`` the group ``Z/9`` has one subgroup of order ``3``, and
        its generator fails::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     SurgeryOrderCache, VerdictTable, deck_action, primary_character_spaces,
            ....:     search_passing_subgroup)
            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(2, 9), 2)
            sage: (space,) = primary_character_spaces(H)
            sage: result = search_passing_subgroup(VerdictTable(space, SurgeryOrderCache(2), deck_action(H)))
            sage: result.obstructed, result.failing_subgroups, result.total_subgroups
            (True, ((3,),), 2)
    """
    if not isinstance(table, VerdictTable):
        raise TypeError(f"Expected a VerdictTable, got {type(table)}.")
    if linking_form is not None:
        if not isinstance(linking_form, StructuralLinkingForm):
            raise TypeError(
                f"Expected a StructuralLinkingForm or None, got {type(linking_form)}."
            )
        if linking_form.homology is not table.space.homology:
            raise ValueError("The linking form lives on a different homology group.")
        is_metabolic = linking_form.metabolizer_test(table.space)
        if accept is None:
            accept = is_metabolic
        else:
            extra = accept
            accept = lambda group: extra(group) and is_metabolic(group)
    if isinstance(limit, bool) or not isinstance(limit, (int, Integer)) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    if invariant and table.deck is None:
        raise ValueError("An invariant search needs a VerdictTable with a deck action.")
    space = table.space
    kappa = space.half_rank
    level = space.exponent
    moduli = tuple(int(space.prime ** e) for e in space.exponents)
    verdicts = {}

    def passes(x):
        key = _canonical_numerators(x, moduli)
        known = verdicts.get(key)
        if known is None:
            character = space.character([Integer(k) for k in key], level=level)
            known = verdicts[key] = table.passes(character)
        return known

    candidates = _cyclic_subgroup_numerators(moduli)
    deck_rows = table.deck.numerator_matrix(space) if invariant else None
    target = int(space.prime ** kappa)
    exists = True
    if invariant or linking_form is not None:
        # Group theory first: without an invariant subgroup of order q^kappa
        # (with a metabolizer as annihilator, given a form) there is no
        # invariant metabolizer.
        try:
            some, _, _ = _search_subgroup(
                moduli, target, lambda x: True, candidates, deck_rows,
                accept if linking_form is not None else None, limit,
            )
            exists = some is not None
        except _SearchLimitReached:
            exists = True
    if exists:
        try:
            group, generators, nodes = _search_subgroup(
                moduli, target, passes, candidates, deck_rows, accept, limit
            )
            complete = True
        except _SearchLimitReached:
            group, generators, nodes, complete = None, (), int(limit), False
    else:
        group, generators, nodes, complete = None, (), 0, True
    return SubgroupSearchResult(
        prime=space.prime,
        half_rank=kappa,
        exponent=level,
        invariant=bool(invariant),
        witness=None if group is None else tuple(generators),
        nodes=nodes,
        complete=complete,
        passing_subgroups=tuple(sorted(k for k, ok in verdicts.items() if ok)),
        failing_subgroups=tuple(sorted(k for k, ok in verdicts.items() if not ok)),
        total_subgroups=len(candidates),
        candidates_exist=exists,
        uses_linking_form=linking_form is not None,
        metabolizer=(
            None if group is None or linking_form is None
            else linking_form.annihilator(space, sorted(group))[0]
        ),
    )


# ----------------------------------------------------------------------
# Step 13: search over sums of block submodules with the rigidity filter
# ----------------------------------------------------------------------
#
# An invariant subgroup Xi of characters is the direct sum of its parts
# Xi_u = Xi ∩ C_u, where C_u holds the characters supported on the block
# H_u (plan Step 11). Its annihilator L = Ann(Xi) has parts
# L_u = Ann(Xi_u) in H_u, with H_u/L_u dual to Xi_u and L_u dual to
# C_u/Xi_u. If L is a metabolizer, H/L is the contragredient dual of L,
# whose u-part is dual to L_(-u); so type(Xi_u) = type(C_(-u)/Xi_(-u)) for
# every block u. This holds for every invariant nonsingular form, so it is
# a sound filter. On elementary blocks in odd degree it is also the best
# possible: it says xi_u + xi_(-u) = d_u, and by the rigidity of
# equivariant linking forms (Politarczyk, arXiv:2612.12781, Thm. 5.2.6)
# and Witt's theorem every subspace with these dimensions annihilates a
# metabolizer of the true form for a suitable identification.

def _block_elements(block):
    """Return every character supported on a block, as numerator tuples."""
    moduli = tuple(int(m) for m in block.moduli)
    zero = tuple(0 for _ in moduli)
    elements = {zero}
    for g in block.character_generators:
        g = tuple(int(x) for x in g)
        multiples = []
        x = g
        while x != zero:
            multiples.append(x)
            x = _add(x, g, moduli)
        elements |= {_add(e, m, moduli) for e in elements for m in multiples}
    return elements


def _block_candidates(blocks, moduli):
    """Return the canonical generators of the cyclic subgroups inside single blocks."""
    found = set()
    for block in blocks:
        for x in _block_elements(block):
            if any(x):
                found.add(_canonical_numerators(x, moduli))
    return sorted(found, key=lambda x: (_element_order(x, moduli), x))


def _quotient_invariants(big, small, moduli):
    """Return the invariant factors of ``<big>/<small>`` inside ``⊕ Z/moduli``."""
    size = len(moduli)
    ambient = ZZ ** size
    relations = [ambient.gen(j) * int(moduli[j]) for j in range(size)]
    outer = ambient.span([ambient(list(v)) for v in big] + relations)
    inner = ambient.span([ambient(list(v)) for v in small] + relations)
    return tuple(Integer(d) for d in (outer / inner).invariants())


class _RigidityFilter:
    """The blockwise type condition on a candidate group of characters."""

    def __init__(self, space, blocks):
        self._space = space
        self._blocks = tuple(blocks)
        self._moduli = tuple(int(m) for m in self._blocks[0].moduli) if blocks else ()
        self._by_label = {b.label: b for b in self._blocks}
        self._exponent = int(space.exponent)

    def _parts(self, group):
        return {b.label: {b.project_character(x) for x in group} for b in self._blocks}

    def admissible(self, group):
        """Length bound l(Xi_u) + l(Xi_(-u)) <= l_u, which every subgroup of a witness meets."""
        q = int(self._space.prime)
        parts = self._parts(group)
        lengths = {}
        for b in self._blocks:
            size = len(parts[b.label])
            lengths[b.label] = Integer(size).exact_log(q) // b.degree
        return all(lengths[b.label] + lengths[b.dual] <= b.length for b in self._blocks)

    def accept(self, group):
        """Return whether ``type(Xi_u) = type(C_(-u)/Xi_(-u))`` for every block."""
        q = self._space.prime
        parts = self._parts(group)
        for b in self._blocks:
            dual = self._by_label[b.dual]
            _, own = _span_invariants(parts[b.label], self._moduli)
            quotient = _quotient_invariants(
                dual.character_generators, parts[dual.label], self._moduli
            )
            if _module_type(own, q, b.degree, self._exponent) != _module_type(
                quotient, q, dual.degree, self._exponent
            ):
                return False
        return True


def _block_search(space, blocks, deck_rows, passes, limit):
    """Run the rigid block search; return ``(group, generators, nodes, candidates)``."""
    moduli = tuple(int(space.prime ** e) for e in space.exponents)
    candidates = _block_candidates(blocks, moduli)
    rigidity = _RigidityFilter(space, blocks)
    target = int(space.prime ** space.half_rank)
    group, generators, nodes = _search_subgroup(
        moduli, target, passes, candidates, deck_rows, rigidity.accept, limit,
        admissible=rigidity.admissible,
    )
    return group, generators, nodes, candidates


def _validated_blocks(table, blocks):
    blocks = tuple(blocks)
    if not all(isinstance(b, PrimaryBlock) for b in blocks):
        raise TypeError("Expected PrimaryBlock objects.")
    space = table.space
    moduli = tuple(space.prime ** e for e in space.exponents)
    if not blocks or any(b.prime != space.prime or tuple(b.moduli) != moduli for b in blocks):
        raise ValueError("The blocks do not belong to the table's primary part.")
    if sum(b.order_exponent for b in blocks) != space.order_exponent:
        raise ValueError("The blocks do not add up to the table's primary part.")
    return blocks


def search_passing_block_subgroup(table, blocks, *, limit=10**5):
    r"""Decide one prime by searching sums of block submodules.

    Candidates are deck-invariant subgroups ``Xi`` of order ``q^kappa``,
    built from cyclic subgroups inside single blocks of the deck action, that
    satisfy ``type(Xi_u) = type(C_(-u)/Xi_(-u))`` for every block ``u``: the
    condition of Lemma 6 of the note for ``Ann(Xi)`` to be a metabolizer of
    some invariant linking form. Every nonzero character of a candidate is
    tested, including characters that mix blocks. An obstruction is
    unconditional.

    This search is at least as strong as :func:`search_passing_subgroup`
    with invariance, and hence as :func:`search_passing_subspace`.

    Args:
        table: A :class:`VerdictTable` with a deck action.
        blocks: The
            :func:`~gaknot.invariants.finite_characters.primary_blocks` of
            ``table``'s primary part.
        limit: The node budget; beyond it the result is incomplete.

    Returns:
        A :class:`SubgroupSearchResult` with ``uses_rigidity`` set. Its
        ``total_subgroups`` counts the candidate cyclic subgroups inside
        single blocks; the verdicts asked for may also concern cyclic
        subgroups that mix blocks.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: The limit is invalid, the table has no deck action, the
            blocks do not match the table, or ``|H_q|`` is not a square.

    Examples:
        On ``T(2,5) # -T(2,5)`` the diagonal subgroup survives the filter and
        passes::

            sage: from gaknot import (BranchedCoverHomology, GeneralizedAlgebraicKnot,
            ....:     SurgeryOrderCache, VerdictTable, deck_action, primary_blocks,
            ....:     primary_character_spaces, search_passing_block_subgroup)
            sage: T25 = GeneralizedAlgebraicKnot.torus_knot(2, 5)
            sage: H = BranchedCoverHomology(T25 - T25, 2)
            sage: (space,) = primary_character_spaces(H)
            sage: deck = deck_action(H)
            sage: table = VerdictTable(space, SurgeryOrderCache(2), deck)
            sage: result = search_passing_block_subgroup(table, primary_blocks(space, deck))
            sage: result.obstructed, result.witness, result.uses_rigidity
            (False, ((1, 1),), True)
    """
    if not isinstance(table, VerdictTable):
        raise TypeError(f"Expected a VerdictTable, got {type(table)}.")
    if isinstance(limit, bool) or not isinstance(limit, (int, Integer)) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    if table.deck is None:
        raise ValueError("The block search needs a VerdictTable with a deck action.")
    blocks = _validated_blocks(table, blocks)
    space = table.space
    kappa = space.half_rank
    level = space.exponent
    moduli = tuple(int(space.prime ** e) for e in space.exponents)
    verdicts = {}

    def passes(x):
        key = _canonical_numerators(x, moduli)
        known = verdicts.get(key)
        if known is None:
            character = space.character([Integer(k) for k in key], level=level)
            known = verdicts[key] = table.passes(character)
        return known

    deck_rows = table.deck.numerator_matrix(space)
    try:
        some, _, _, candidates = _block_search(space, blocks, deck_rows, lambda x: True, limit)
        exists = some is not None
    except _SearchLimitReached:
        candidates = _block_candidates(blocks, moduli)
        exists = True
    if exists:
        try:
            group, generators, nodes, _ = _block_search(space, blocks, deck_rows, passes, limit)
            complete = True
        except _SearchLimitReached:
            group, generators, nodes, complete = None, (), int(limit), False
    else:
        group, generators, nodes, complete = None, (), 0, True
    return SubgroupSearchResult(
        prime=space.prime,
        half_rank=kappa,
        exponent=level,
        invariant=True,
        witness=None if group is None else tuple(generators),
        nodes=nodes,
        complete=complete,
        passing_subgroups=tuple(sorted(k for k, ok in verdicts.items() if ok)),
        failing_subgroups=tuple(sorted(k for k, ok in verdicts.items() if not ok)),
        total_subgroups=len(candidates),
        candidates_exist=exists,
        uses_rigidity=True,
    )


# ----------------------------------------------------------------------
# Step 9: driver, result records and verification
# ----------------------------------------------------------------------

CRITERION_VERSION = "ga-twisted-sliceness/2026-12-22"
DEFAULT_SEARCH_LIMIT = 10**5

_STRENGTH = (
    "An obstruction shows that the knot is not 2-solvable, hence not slice. "
    "An inconclusive result is not evidence of sliceness."
)


class _TextLog:
    """Optional deterministic UTF-8 text sink, without global logging state.

    Calls that request no path run the same computation through a no-op
    sink, as in genus_bounds.
    """

    def __init__(self, path, mode):
        if not isinstance(mode, str) or mode not in {"w", "a"}:
            raise ValueError("log_mode must be either 'w' or 'a'.")
        if path is not None:
            if not isinstance(path, (str, os.PathLike)):
                raise TypeError("log_path must be a string or path-like object.")
            path = os.fspath(path)
            if not isinstance(path, str):
                raise TypeError("log_path must resolve to a text path.")
            if not path.strip():
                raise ValueError("log_path must not be empty.")
        self._path = path
        self._mode = mode
        self._stream = None

    def __enter__(self):
        if self._path is not None:
            self._stream = open(self._path, self._mode, encoding="utf-8", newline="\n")
        return self

    def __exit__(self, exception_type, exception, traceback):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        return False

    def write(self, line=""):
        """Write one formatted line when logging is enabled."""
        if self._stream is not None:
            self._stream.write(f"{line}\n")


@dataclass(frozen=True)
class PrimeObstructionRecord:
    r"""The decision for one prime ``q`` of ``|H_1(Sigma_n K)|``.

    Either ``|H_q| = q^m`` with ``m`` odd, so no metabolizer exists, or the
    record holds the subspace search of Corollary 5. For an obstructed
    search, ``certificates`` pairs every failing order-``q`` line with the
    :class:`SquareCertificate` of the full zero-surgery order of its
    character, computed without component shortcuts. These are exactly the
    data :meth:`TwistedSlicenessResult.verify` needs: the passing lines only
    enlarge the search, so counting a line as passing never makes an
    obstruction unsound. Fields that do not apply to a nonsquare record are
    None or empty.

    With deck invariance required, the primary part is first split into the
    blocks of the deck action (note, Section 6). ``odd_blocks`` lists
    ``(f_u, length)`` for the self-dual blocks of odd length; any such block
    rules out an invariant metabolizer (Corollary 7), and the record is
    obstructed without a search. ``metabolizer_exists`` is True when an
    invariant metabolizer exists ([Pol26]_, Cor. 1.1.2), False when it does
    not, and None when undecided (a singular block in even degree) or when
    invariance is not required.

    With ``rigid``, a prime the subspace search leaves open is searched over
    sums of block submodules whose annihilator can be a metabolizer
    (:func:`search_passing_block_subgroup`); ``block_search`` holds that
    :class:`SubgroupSearchResult` and ``block_certificates`` the
    certificates of its failing cyclic subgroups when it obstructs. It
    subsumes the exact subgroup search, which is then skipped.

    With ``exact_subgroups``, a prime of exponent above ``q`` whose subspace
    search found a witness is also searched for an invariant subgroup of
    characters of order exactly ``q^kappa``
    (:func:`search_passing_subgroup`); ``subgroup_search`` holds that
    :class:`SubgroupSearchResult`, and ``subgroup_certificates`` pairs the
    canonical generator of every failing cyclic subgroup it met with the
    certificate of its full order when it obstructs.

    Attributes:
        prime: The prime ``q``.
        rank: The dimension of the space of order-``q`` characters.
        order_exponent: ``m``, with ``|H_q| = q^m``.
        exponent: ``e``, with exponent ``q^e`` of ``H_q``.
        nonsquare_order: Whether ``m`` is odd.
        half_rank: ``kappa = m/2``, or None for a nonsquare order.
        target_dimension: ``ceil(kappa/e)``, or None.
        invariant: Whether deck invariance was required.
        passing_lines: The evaluated order-``q`` lines that pass.
        failing_lines: The evaluated lines that fail.
        total_lines: The number of order-``q`` lines.
        certificates: ``(line, SquareCertificate)`` pairs for an obstructed
            subspace search.
        witness: The passing subspace found, or None.
        nodes: Search nodes visited.
        evaluations: Twisted orders computed, one per deck orbit met.
        search_complete: Whether the subspace search finished.
        obstructed: Whether this prime obstructs.
        reason: A short explanation of the outcome.
        subgroup_search: The exact subgroup search, or None.
        subgroup_certificates: Its certificates when it obstructs.
        odd_blocks: ``(f_u, length)`` for self-dual blocks of odd length.
        metabolizer_exists: True, False or None, as above.
        block_search: The block search, or None.
        block_certificates: Its certificates when it obstructs.

    Examples:
        See :func:`twisted_sliceness_obstruction`.
    """

    prime: Integer
    rank: Integer
    order_exponent: Integer
    exponent: Integer
    nonsquare_order: bool
    half_rank: object
    target_dimension: object
    invariant: bool
    passing_lines: tuple
    failing_lines: tuple
    total_lines: int
    certificates: tuple
    witness: object
    nodes: int
    evaluations: int
    search_complete: bool
    obstructed: bool
    reason: str
    subgroup_search: object = None
    subgroup_certificates: tuple = ()
    odd_blocks: tuple = ()
    metabolizer_exists: object = None
    block_search: object = None
    block_certificates: tuple = ()

    @property
    def tested_lines(self):
        """Return the number of order-q lines whose square verdict was computed.

        The search evaluates lines lazily, so this may be less than
        ``total_lines`` when a witness is found; an obstructed search has
        evaluated every line.
        """
        return len(self.passing_lines) + len(self.failing_lines)


def _uses_form(record):
    """Return whether a record's outcome rests on a supplied linking form."""
    search = record.subgroup_search
    return (
        search is not None and search.uses_linking_form and search.obstructed
        and not record.nonsquare_order
        and not (record.search_complete and record.witness is None)
    )


@dataclass(frozen=True)
class TwistedSlicenessResult:
    r"""The twisted Alexander sliceness test of one GA-knot in one degree.

    ``verdict`` is ``"obstructed"`` when some prime admits no candidate
    metabolizer part, and ``"inconclusive"`` otherwise. The criterion
    (Theorem 1 of the note) obstructs 2-solvability, hence sliceness. An
    inconclusive result is not evidence of sliceness; it never says
    ``slice``.

    When a linking form was supplied (``linking_form``), an obstruction that
    uses it holds only if the form is the linking form of the cover; the
    ``repr`` says so.

    Attributes:
        knot: The
            :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot` tested.
        cover_degree: The prime-power degree ``n``.
        homology_order: ``|H_1(Sigma_n K)|``.
        primes: One :class:`PrimeObstructionRecord` per tested prime.
        verdict: ``"obstructed"`` or ``"inconclusive"``.
        criterion_version: Reproducibility identifier of the criterion.
        linking_form: The supplied
            :class:`~gaknot.invariants.finite_characters.StructuralLinkingForm`,
            or None.

    Examples:
        See :func:`twisted_sliceness_obstruction`.
    """

    knot: object
    cover_degree: Integer
    homology_order: Integer
    primes: tuple
    verdict: str
    criterion_version: str
    linking_form: object = None

    @property
    def is_obstructed(self):
        """Return whether some prime obstructs 2-solvability."""
        return self.verdict == "obstructed"

    @property
    def obstructing_primes(self):
        """Return the primes whose records are obstructed."""
        return tuple(record.prime for record in self.primes if record.obstructed)

    def record(self, prime):
        """Return the record of ``prime``.

        Raises:
            KeyError: No record exists for this prime.

        Args:
            prime: A tested prime.

        Returns:
            PrimeObstructionRecord: The record of that prime.
        """
        for record in self.primes:
            if record.prime == prime:
                return record
        raise KeyError(f"No record for the prime {prime}.")

    def __repr__(self):
        if self.is_obstructed:
            primes = ", ".join(str(q) for q in self.obstructing_primes)
            meaning = f"obstructed at q = {primes}: not 2-solvable, hence not slice"
            if all(_uses_form(r) for r in self.primes if r.obstructed):
                meaning += ", if the supplied linking form is correct"
        else:
            meaning = "inconclusive: no obstruction found (not evidence of sliceness)"
        return (
            f"TwistedSlicenessResult({self.knot}, n={self.cover_degree}, "
            f"|H_1|={self.homology_order}, {meaning})"
        )

    def verify(self):
        r"""Recheck every obstructed record from scratch and return True.

        For a nonsquare record, recompute ``H_1`` and the ``q``-valuation of
        its order. For an obstructed search, recompute the full zero-surgery
        order of every certified failing line with twisted_alexander_h1_order,
        compare it with the stored certificate, recheck the certificate, and
        rerun the complete subspace search with all other lines counted as
        passing, using a freshly computed deck action.

        Raises:
            ValueError: A record or certificate does not check out.

        Returns:
            bool: ``True`` when every check passes.
        """
        homology = BranchedCoverHomology(self.knot, self.cover_degree)
        spaces = {space.prime: space for space in primary_character_spaces(homology)}
        if self.homology_order != homology_order(homology):
            raise ValueError("The stored order of H_1 is wrong.")
        expected = "obstructed" if any(r.obstructed for r in self.primes) else "inconclusive"
        if self.verdict != expected:
            raise ValueError(f"The verdict {self.verdict!r} contradicts the prime records.")
        deck = None
        for record in self.primes:
            if not record.obstructed:
                continue
            space = spaces.get(record.prime)
            if space is None:
                raise ValueError(f"{record.prime} does not divide |H_1|.")
            if record.nonsquare_order:
                if space.has_square_order:
                    raise ValueError(f"|H_{record.prime}| is a square after all.")
                continue
            if record.odd_blocks:
                deck = deck if deck is not None else deck_action(homology)
                odd = {
                    (str(b.factor), int(b.length))
                    for b in odd_self_dual_blocks(primary_blocks(space, deck))
                }
                if not set(record.odd_blocks) <= odd:
                    raise ValueError(
                        f"The blocks of {record.prime} recorded as self-dual of odd length are not."
                    )
                continue
            if record.search_complete and record.witness is None:
                deck = self._verify_subspace_record(record, space, homology, deck)
            elif record.block_search is not None and record.block_search.obstructed:
                deck = self._verify_block_record(record, space, homology, deck)
            elif record.subgroup_search is not None and record.subgroup_search.obstructed:
                deck = self._verify_subgroup_record(record, space, homology, deck)
            else:
                raise ValueError(f"The record of {record.prime} is not a complete failed search.")
        return True

    def _verify_subspace_record(self, record, space, homology, deck):
        failing = set()
        for line, certificate in record.certificates:
            character = space.character_from_vector(vector(GF(space.prime), line))
            order = twisted_alexander_h1_order(self.knot, character, zero_surgery=True)
            if order != certificate.order:
                raise ValueError(f"The stored order of the line {line} is wrong.")
            certificate.verify()
            if certificate.is_square:
                raise ValueError(f"The line {line} passes the square test.")
            failing.add(_normalized_line(line, space.prime))
        passing = set(_line_tuples(space.prime, space.rank)) - failing
        target = (space.half_rank + space.exponent - 1) // space.exponent
        if target != record.target_dimension:
            raise ValueError(f"The target dimension of {record.prime} is wrong.")
        dual = None
        if record.invariant:
            deck = deck if deck is not None else deck_action(homology)
            dual = deck.order_q_dual_matrix(space)
        limit = max(record.nodes, DEFAULT_SEARCH_LIMIT)
        try:
            witness, _ = _search_subspace(
                space.prime, space.rank, passing, target, dual, limit=limit,
                maximum=space.half_rank,
            )
        except _SearchLimitReached:
            raise ValueError(
                f"The search of {record.prime} does not finish within {limit} nodes."
            )
        if witness is not None:
            raise ValueError(f"A passing subspace exists for {record.prime}.")
        return deck

    def _verify_block_record(self, record, space, homology, deck):
        search = record.block_search
        level = space.exponent
        moduli = tuple(int(space.prime ** e) for e in space.exponents)
        failing = set()
        for key, certificate in record.block_certificates:
            character = space.character([Integer(k) for k in key], level=level)
            order = twisted_alexander_h1_order(self.knot, character, zero_surgery=True)
            if order != certificate.order:
                raise ValueError(f"The stored order of the subgroup {key} is wrong.")
            certificate.verify()
            if certificate.is_square:
                raise ValueError(f"The subgroup {key} passes the square test.")
            failing.add(_canonical_numerators(tuple(int(k) for k in key), moduli))
        deck = deck if deck is not None else deck_action(homology)
        blocks = primary_blocks(space, deck)
        limit = max(search.nodes, DEFAULT_SEARCH_LIMIT)
        try:
            group, _, _, _ = _block_search(
                space, blocks, deck.numerator_matrix(space),
                lambda x: _canonical_numerators(x, moduli) not in failing, limit,
            )
        except _SearchLimitReached:
            raise ValueError(
                f"The block search of {record.prime} does not finish within {limit} nodes."
            )
        if group is not None:
            raise ValueError(f"A passing block subgroup exists for {record.prime}.")
        return deck

    def _verify_subgroup_record(self, record, space, homology, deck):
        search = record.subgroup_search
        level = space.exponent
        moduli = tuple(int(space.prime ** e) for e in space.exponents)
        failing = set()
        for key, certificate in record.subgroup_certificates:
            if _canonical_numerators(key, moduli) != tuple(key):
                raise ValueError(f"{key} is not a canonical subgroup generator.")
            character = space.character([Integer(k) for k in key], level=level)
            order = twisted_alexander_h1_order(self.knot, character, zero_surgery=True)
            if order != certificate.order:
                raise ValueError(f"The stored order of the subgroup <{key}> is wrong.")
            certificate.verify()
            if certificate.is_square:
                raise ValueError(f"The subgroup <{key}> passes the square test.")
            failing.add(tuple(key))
        deck_rows = None
        if search.invariant:
            deck = deck if deck is not None else deck_action(homology)
            deck_rows = deck.numerator_matrix(space)
        accept = None
        if search.uses_linking_form:
            if self.linking_form is None:
                raise ValueError(f"The record of {record.prime} needs the supplied linking form.")
            accept = self.linking_form.transported_to(homology).metabolizer_test(space)
        limit = max(search.nodes, DEFAULT_SEARCH_LIMIT)
        try:
            group, _, _ = _search_subgroup(
                moduli,
                int(space.prime ** space.half_rank),
                lambda x: _canonical_numerators(x, moduli) not in failing,
                _cyclic_subgroup_numerators(moduli),
                deck_rows,
                accept,
                limit,
            )
        except _SearchLimitReached:
            raise ValueError(
                f"The subgroup search of {record.prime} does not finish within {limit} nodes."
            )
        if group is not None:
            raise ValueError(f"A passing subgroup exists for {record.prime}.")
        return deck


def _validated_prime_power(cover_degree):
    if isinstance(cover_degree, bool) or not isinstance(cover_degree, (int, Integer)):
        raise TypeError(f"cover_degree must be an integer, got {type(cover_degree)}.")
    degree = Integer(cover_degree)
    if degree < 2 or not degree.is_prime_power():
        raise ValueError(
            f"cover_degree must be a prime power at least two, got {cover_degree}. "
            "Theorem 1 needs finite H_1(Sigma_n K), which other degrees do not "
            "guarantee: the 6-fold cover of the trefoil has infinite H_1 (note, Section 2)."
        )
    return degree


def _validated_primes(primes, available):
    if primes is None:
        return tuple(sorted(available))
    if isinstance(primes, (int, Integer)) and not isinstance(primes, bool):
        primes = (primes,)
    try:
        requested = sorted({Integer(q) for q in primes})
    except TypeError:
        raise TypeError("primes must be None, a prime, or an iterable of primes.")
    for q in requested:
        if not is_prime(q):
            raise ValueError(f"{q} is not prime.")
        if q not in available:
            raise ValueError(
                f"{q} does not divide |H_1|; its primes are {sorted(available)}."
            )
    return tuple(requested)


def _format_line(line):
    return "(" + ", ".join(str(x) for x in line) + ")"


def _decide_prime(space, cache, deck, invariant, limit, log, exact=False, linking_form=None,
                  rigid=True):
    q = space.prime
    log.write(
        f"prime {q}: rank {space.rank}, |H_q| = {q}^{space.order_exponent}, "
        f"exponent {q}^{space.exponent}"
    )
    common = dict(
        prime=q,
        rank=Integer(space.rank),
        order_exponent=Integer(space.order_exponent),
        exponent=Integer(space.exponent),
        invariant=bool(invariant),
    )
    if not space.has_square_order:
        reason = f"|H_{q}| = {q}^{space.order_exponent} is not a square, so H_1 has no metabolizer"
        log.write(f"  obstructed: {reason}")
        return PrimeObstructionRecord(
            **common, nonsquare_order=True, half_rank=None, target_dimension=None,
            passing_lines=(), failing_lines=(), total_lines=0, certificates=(), witness=None,
            nodes=0, evaluations=0, search_complete=True, obstructed=True, reason=reason,
        )
    metabolizer_exists = None
    blocks = None
    if invariant:
        blocks = primary_blocks(space, deck)
        for block in blocks:
            partner = "self-dual" if block.self_dual else f"dual to {_block_factor(blocks, block.dual)}"
            kind = ", singular" if block.singular else ""
            log.write(
                f"  block {block.factor}: {partner}{kind}, residue degree {block.degree}, "
                f"type {tuple(int(m) for m in block.type)}, length {block.length}"
            )
        odd = odd_self_dual_blocks(blocks)
        metabolizer_exists = invariant_metabolizer_exists(blocks)
        if odd:
            first = odd[0]
            reason = (
                f"the self-dual block of {first.factor} has odd length {first.length}, "
                "so H_1 has no invariant metabolizer"
            )
            log.write(f"  obstructed: {reason}")
            return PrimeObstructionRecord(
                **common, nonsquare_order=False, half_rank=space.half_rank,
                target_dimension=None, passing_lines=(), failing_lines=(), total_lines=0,
                certificates=(), witness=None, nodes=0, evaluations=0, search_complete=True,
                obstructed=True, reason=reason,
                odd_blocks=tuple((str(b.factor), int(b.length)) for b in odd),
                metabolizer_exists=False,
            )
        if metabolizer_exists:
            log.write("  an invariant metabolizer exists (all self-dual blocks have even length)")
        else:
            log.write(
                "  self-dual blocks have even length; whether the singular block is "
                "metabolic is not decided here"
            )
    table = VerdictTable(space, cache, deck)
    result = search_passing_subspace(table, invariant=invariant, limit=limit)
    for line in sorted(result.passing_lines + result.failing_lines):
        # Lines in one orbit share the verdict; the odd part shown is that of
        # the orbit representative, a Galois conjugate of the line's own.
        representative, odd = table.representative(
            space.character_from_vector(vector(GF(q), line))
        )
        rep_line = _normalized_line(
            [int(x) for x in space.vector_from_character(representative)], q
        )
        verdict = "passes" if odd.degree() == 0 else "fails"
        log.write(
            f"  line {_format_line(line)}: {verdict}; orbit representative "
            f"{_format_line(rep_line)}, odd part {odd}"
        )
    certificates = ()
    if result.obstructed:
        certificates = tuple(
            (line, cache.full_certificate(space.character_from_vector(vector(GF(q), line))))
            for line in result.failing_lines
        )
    log.write(f"  evaluated {len(result.passing_lines) + len(result.failing_lines)} of {result.total_lines} lines")
    log.write(
        f"  kappa {result.half_rank}, target dimension {result.target_dimension}, "
        f"{result.nodes} search nodes: {'obstructed' if result.obstructed else 'not obstructed'}, "
        f"{result.reason}"
    )
    obstructed, reason = result.obstructed, result.reason
    block_search, block_certificates = None, ()
    if invariant and rigid and blocks is not None and not obstructed and _subspace_witness_is_rigid(
        space, blocks, result.witness
    ):
        log.write("  block search skipped: the subspace witness already satisfies the rigidity filter")
    elif invariant and rigid and blocks is not None and not obstructed:
        level = space.exponent
        block_search = search_passing_block_subgroup(table, blocks, limit=limit)
        if block_search.obstructed:
            block_certificates = tuple(
                (key, cache.full_certificate(space.character([Integer(k) for k in key], level=level)))
                for key in block_search.failing_subgroups
            )
        obstructed, reason = block_search.obstructed, block_search.reason
        log.write(
            f"  block search: evaluated "
            f"{len(block_search.passing_subgroups) + len(block_search.failing_subgroups)} "
            f"cyclic subgroups, from {block_search.total_subgroups} candidates inside blocks, "
            f"{block_search.nodes} search nodes: "
            f"{'obstructed' if obstructed else 'not obstructed'}, {reason}"
        )
    subgroup_search, subgroup_certificates = None, ()
    exact_needed = exact and space.exponent > 1 and block_search is None
    if (exact_needed or linking_form is not None) and not obstructed:
        level = space.exponent
        subgroup_search = search_passing_subgroup(
            table, invariant=invariant, limit=limit, linking_form=linking_form
        )
        if subgroup_search.obstructed:
            subgroup_certificates = tuple(
                (key, cache.full_certificate(space.character([Integer(k) for k in key], level=level)))
                for key in subgroup_search.failing_subgroups
            )
        obstructed, reason = subgroup_search.obstructed, subgroup_search.reason
        log.write(
            f"  exact subgroup search: evaluated "
            f"{len(subgroup_search.passing_subgroups) + len(subgroup_search.failing_subgroups)} "
            f"of {subgroup_search.total_subgroups} cyclic subgroups, {subgroup_search.nodes} "
            f"search nodes: {'obstructed' if obstructed else 'not obstructed'}, {reason}"
        )
        if subgroup_search.metabolizer is not None:
            generators = ", ".join(_format_line(g) for g in subgroup_search.metabolizer)
            log.write(f"  surviving metabolizer generated by {generators}")
    return PrimeObstructionRecord(
        **common,
        nonsquare_order=False,
        half_rank=result.half_rank,
        target_dimension=result.target_dimension,
        passing_lines=result.passing_lines,
        failing_lines=result.failing_lines,
        total_lines=result.total_lines,
        certificates=certificates,
        witness=result.witness,
        nodes=result.nodes,
        evaluations=table.evaluations,
        search_complete=result.complete,
        obstructed=obstructed,
        reason=reason,
        subgroup_search=subgroup_search,
        subgroup_certificates=subgroup_certificates,
        metabolizer_exists=metabolizer_exists,
        block_search=block_search,
        block_certificates=block_certificates,
    )


def _subspace_witness_is_rigid(space, blocks, witness):
    """Return whether an elementary H_q's subspace witness is a block-search witness.

    For exponent one every character has order q, so a passing invariant
    subspace of dimension kappa that satisfies the rigidity filter is a
    witness of the block search too, which can then be skipped.
    """
    if witness is None or space.exponent != 1 or len(witness) != space.half_rank:
        return False
    moduli = tuple(int(space.prime) for _ in range(space.rank))
    zero = tuple(0 for _ in moduli)
    group = {zero}
    for vector_ in witness:
        g = tuple(int(x) for x in vector_)
        multiples = []
        x = g
        while x != zero:
            multiples.append(x)
            x = _add(x, g, moduli)
        group |= {_add(e, m, moduli) for e in group for m in multiples}
    return _RigidityFilter(space, blocks).accept(frozenset(group))


def _block_factor(blocks, label):
    return next(str(b.factor) for b in blocks if b.label == label)


def twisted_sliceness_obstruction(
    knot,
    cover_degree,
    *,
    primes=None,
    require_invariance=True,
    exact_subgroups=False,
    linking_form=None,
    rigid=True,
    search_limit=DEFAULT_SEARCH_LIMIT,
    log_path=None,
    log_mode="w",
):
    r"""Test a GA-knot for the twisted Alexander obstruction of Theorem 1.

    For a prime-power degree ``n``, each prime ``q`` of ``|H_1(Sigma_n K)|``
    is decided separately (note, Section 6). It is obstructed when
    ``|H_q|`` is not a square; when, with deck invariance, a self-dual block
    of the deck action has odd length (Corollary 7); or when no candidate
    group of characters has every character passing the square test
    (Corollary 5). The candidates are first the deck-invariant subspaces of
    order-``q`` characters of dimension at least ``ceil(kappa/e)``
    (:func:`search_passing_subspace`); a prime this leaves open is searched
    again over sums of block submodules (:func:`search_passing_block_subgroup`)
    when ``rigid`` is set. One obstructed prime suffices. Section 6.5 of the
    note explains each of these steps exactly, with a flowchart (Figure 1).

    An obstruction shows that the knot is not 2-solvable, hence not slice.
    An inconclusive result is not evidence of sliceness: the search uses the
    module structure of ``H_q`` but not its linking form.

    Args:
        knot: A :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`.
        cover_degree: A prime power ``n >= 2``.
        primes: None for every prime of ``|H_1|``, or the primes to test.
        require_invariance: Require deck-invariant candidates, as Theorem 1
            allows. Turning it off only weakens the test.
        exact_subgroups: For primes of exponent above ``q`` that the
            subspace search leaves open, also search for an invariant
            subgroup of characters of order exactly ``q^kappa``, testing
            characters of every order (:func:`search_passing_subgroup`). This
            can only add obstructions; ``rigid`` subsumes it.
        linking_form: Optional verified
            :class:`~gaknot.invariants.finite_characters.StructuralLinkingForm`
            of this knot and degree. Every prime the subspace search leaves
            open is then searched for an invariant metabolizer whose
            characters all pass. An obstruction found this way holds only if
            the form is correct; a survivor is a genuine invariant
            metabolizer, and the verdict stays inconclusive.
        rigid: With ``require_invariance``, search every prime the subspace
            search leaves open over sums of block submodules whose
            annihilator can be a metabolizer of some invariant linking form
            (Lemma 6), testing characters of every order. Its obstructions
            are unconditional.
        search_limit: Node budget of each search. A prime whose search runs
            out is recorded as incomplete, never as obstructed.
        log_path: Optional destination of a deterministic UTF-8 log.
        log_mode: ``"w"`` to replace the log, ``"a"`` to append to it.

    Returns:
        A :class:`TwistedSlicenessResult`; call ``verify()`` to recheck an
        obstruction independently.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: The degree is not a prime power, a requested prime is
            not prime or does not divide ``|H_1|``, or the limit is invalid.

    Examples:
        The Hedden--Kirk--Livingston knot [HKL12]_ is obstructed at ``q = 3``,
        where all four order-three lines fail::

            sage: from gaknot import GeneralizedAlgebraicKnot, twisted_sliceness_obstruction
            sage: def cable(l):
            ....:     return GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, l)])
            sage: T = GeneralizedAlgebraicKnot.torus_knot
            sage: J = cable(13) + T(2, 15) - cable(15) - T(2, 13)
            sage: result = twisted_sliceness_obstruction(J, 2, primes=[3])
            sage: result.verdict, result.obstructing_primes, result.homology_order
            ('obstructed', (3,), 38025)
            sage: record = result.record(3)
            sage: record.failing_lines, record.reason
            (((0, 1), (1, 0), (1, 1), (1, 2)), 'every order-3 character fails the square test')
            sage: result.verify()
            True

        A ribbon knot is never obstructed::

            sage: result = twisted_sliceness_obstruction(T(2, 5) - T(2, 5), 2)
            sage: result.verdict, result.record(5).reason
            ('inconclusive', 'an invariant subspace of dimension 1 passes')

        ``T(2,9) # T(3,4)`` has a self-dual block of odd length in degree
        three, so it is obstructed without any twisted computation::

            sage: record = twisted_sliceness_obstruction(T(2, 9) + T(3, 4), 3).record(2)
            sage: record.odd_blocks, record.metabolizer_exists, record.tested_lines
            ((('t^2 + t + 1', 3),), False, 0)

        The trefoil's double cover has order ``3``, which is not a square::

            sage: twisted_sliceness_obstruction(T(2, 3), 2).record(3).reason
            '|H_3| = 3^1 is not a square, so H_1 has no metabolizer'

        The optional log records every line evaluated::

            sage: path = tmp_filename(ext='.log')
            sage: _ = twisted_sliceness_obstruction(T(2, 5) - T(2, 5), 2, log_path=path)
            sage: 'evaluated 3 of 6 lines' in open(path).read()
            True
    """
    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError(f"Expected a GeneralizedAlgebraicKnot, got {type(knot)}.")
    degree = _validated_prime_power(cover_degree)
    if not isinstance(require_invariance, bool):
        raise TypeError("require_invariance must be a bool.")
    if not isinstance(rigid, bool):
        raise TypeError("rigid must be a bool.")
    if not isinstance(exact_subgroups, bool):
        raise TypeError("exact_subgroups must be a bool.")
    if linking_form is not None and not isinstance(linking_form, StructuralLinkingForm):
        raise TypeError(
            f"linking_form must be a StructuralLinkingForm or None, got {type(linking_form)}."
        )
    if isinstance(search_limit, bool) or not isinstance(search_limit, (int, Integer)) or search_limit < 1:
        raise ValueError(f"search_limit must be a positive integer, got {search_limit!r}.")
    homology = BranchedCoverHomology(knot, degree)
    spaces = {space.prime: space for space in primary_character_spaces(homology)}
    selected = _validated_primes(primes, spaces)
    order = homology_order(homology)
    cache = SurgeryOrderCache(degree)
    deck = deck_action(homology)
    if linking_form is not None:
        linking_form = linking_form.transported_to(homology)
        if not linking_form.is_deck_invariant(deck):
            raise ValueError(
                "The supplied linking form is not invariant under the deck "
                "transformation, so it is not the linking form of the cover."
            )
    with _TextLog(log_path, log_mode) as log:
        log.write(f"twisted sliceness test {CRITERION_VERSION}")
        log.write(f"knot {knot}, cover degree {degree}, |H_1| = {order} = {order.factor()}")
        log.write(f"deck-invariant subspaces required: {require_invariance}")
        if rigid and require_invariance:
            log.write("block search with the rigidity filter: True")
        if exact_subgroups:
            log.write("exact subgroup search for higher exponents: True")
        if linking_form is not None:
            log.write("supplied linking form: used to require metabolizers")
        records = tuple(
            _decide_prime(
                spaces[q], cache, deck, require_invariance, search_limit, log,
                exact_subgroups, linking_form, rigid,
            )
            for q in selected
        )
        verdict = "obstructed" if any(r.obstructed for r in records) else "inconclusive"
        log.write(f"verdict: {verdict}. {_STRENGTH}")
    return TwistedSlicenessResult(
        knot=knot,
        cover_degree=degree,
        homology_order=order,
        primes=records,
        verdict=verdict,
        criterion_version=CRITERION_VERSION,
        linking_form=linking_form,
    )


def twisted_sliceness_obstructions(knot, cover_degrees, *, exhaustive=False, **options):
    """Run :func:`twisted_sliceness_obstruction` over several prime-power degrees.

    Stops after the first obstructed degree unless ``exhaustive``. The
    options are those of :func:`twisted_sliceness_obstruction`, except that
    a log is not supported here.

    Args:
        knot: A :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`.
        cover_degrees: An iterable of prime powers, run in order.
        exhaustive: Run every degree, even after an obstruction (keyword
            only, default ``False``).
        **options: Keyword options passed to
            :func:`twisted_sliceness_obstruction`.

    Returns:
        A tuple of :class:`TwistedSlicenessResult`, one per degree run, in
        order.

    Raises:
        TypeError: ``cover_degrees`` is not an iterable of integers.
        ValueError: A log is requested, or a single run raises it.

    Examples:
        ::

            sage: from gaknot import GeneralizedAlgebraicKnot, twisted_sliceness_obstructions
            sage: T29 = GeneralizedAlgebraicKnot.torus_knot(2, 9)
            sage: [(r.cover_degree, r.verdict) for r in twisted_sliceness_obstructions(T29, [3, 2, 4])]
            [(3, 'obstructed')]
            sage: len(twisted_sliceness_obstructions(T29, [3, 2, 4], exhaustive=True))
            3
    """
    if "log_path" in options or "log_mode" in options:
        raise ValueError("Logs are supported only by twisted_sliceness_obstruction.")
    try:
        degrees = list(cover_degrees)
    except TypeError:
        raise TypeError("cover_degrees must be an iterable of prime powers.")
    results = []
    for degree in degrees:
        result = twisted_sliceness_obstruction(knot, degree, **options)
        results.append(result)
        if result.is_obstructed and not exhaustive:
            break
    return tuple(results)
