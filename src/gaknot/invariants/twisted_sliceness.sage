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
* search_passing_subspace decides one prime without a linking matrix
  (Corollary 5): if the knot is slice, the order-q characters vanishing on
  the metabolizer contain a subspace of dimension at least ceil(kappa/e),
  invariant under the deck action, all of whose lines pass. The prime is
  obstructed when no such subspace exists.
"""

from dataclasses import dataclass

from sage.all import CyclotomicField, GF, Integer, QQ, VectorSpace, divisors, inverse_mod, lcm, prod
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic

from gaknot.invariants.character import Character
from gaknot.invariants.finite_characters import (
    DeckAction,
    PrimaryCharacterSpace,
    canonical_generator,
    deck_orbit,
    projective_points,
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


def _search_subspace(prime, rank, passing, target, dual=None, limit=10**5):
    r"""Find a subspace of ``F_q^rank`` of dimension ``>= target`` with all lines passing.

    Args:
        prime: The prime ``q``.
        rank: The dimension of the ambient space.
        passing: A set of normalized line representatives (integer tuples).
        target: The required dimension, at least one.
        dual: An optional F_q matrix ``G``; if given, the subspace must be
            invariant under ``x -> x G``.
        limit: The maximal number of search nodes.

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
    """
    space = VectorSpace(GF(prime), rank)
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
            if _normalized_line([int(x) for x in element], prime) not in passing:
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
            if vector in subspace:
                continue
            larger = extend(subspace, vector)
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
        if not self.passing_lines:
            return f"every order-{self.prime} character fails the square test"
        return (
            f"no {'invariant ' if self.invariant else ''}subspace of dimension "
            f">= {self.target_dimension} has all lines passing"
        )


def search_passing_subspace(table, *, invariant=True, limit=10**5):
    r"""Decide one prime by Corollary 5 of the note, without a linking matrix.

    Every order-``q`` line of ``H_q`` is evaluated through ``table``, whose
    deck orbits keep the number of twisted computations small. Then search
    for a subspace of dimension at least ``ceil(kappa/e)``, invariant under
    the dual deck action when ``invariant`` is true, all of whose lines pass.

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

    passing, failing = [], []
    for vector in projective_points(space):
        line = tuple(int(x) for x in vector)
        (passing if table.passes_vector(vector) else failing).append(line)

    dual = table.deck.order_q_dual_matrix(space) if invariant else None
    try:
        witness, nodes = _search_subspace(
            space.prime, space.rank, set(passing), target, dual, limit
        )
        complete = True
    except _SearchLimitReached:
        witness, nodes, complete = None, int(limit), False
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
        passing_lines=tuple(passing),
        failing_lines=tuple(failing),
    )
