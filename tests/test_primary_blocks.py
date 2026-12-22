"""Block decomposition of H_q under the deck action (plan Step 11).

q never divides the cover degree n, so Z_q[C_n] is a product of unramified
discrete valuation rings O_u, one for each irreducible factor f_u of
t^n - 1 over GF(q), and H_q splits as a direct sum of O_u-modules H_u
(Politarczyk, Rigidity of linking forms of higher branched covers,
arXiv:2612.12781, Remark 5.4.3). The O_u-length of H_u is
v_u(Delta(theta_u)) (ibid., (5.4.12)), which these tests recompute from the
Alexander polynomial with q-adic factorization.
"""

import itertools

import pytest
from sage.all import GF, Integer, PolynomialRing, Zmod, Zp

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    PrimaryBlock,
    deck_action,
    primary_blocks,
    primary_character_spaces,
)
from gaknot.invariants.finite_characters import (
    _block_idempotents,
    _element_numerator_matrix,
    _evaluate_on_matrix,
    _span_invariants,
)


T = Knot.torus_knot


def _cable(*pairs):
    return Knot.iterated_torus_knot([(2, 3)] + list(pairs))


def _blocks(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    deck = deck_action(homology)
    return space, deck, primary_blocks(space, deck)


def _alexander_lengths(knot, n, prime, precision=60):
    """Return {f_u mod q: v_u(Delta(theta_u))} from q-adic factors of t^n - 1."""
    ring = PolynomialRing(Zp(prime, prec=precision), "t")
    t = ring.gen()
    delta = ring(knot.alexander_polynomial())
    lengths = {}
    for factor, _ in (t ** n - 1).factor():
        valuation = factor.resultant(delta).valuation()
        lengths[factor.change_ring(GF(prime)).monic()] = Integer(valuation) / factor.degree()
    return lengths


def _structural(space, coordinates):
    factors = [Integer(d) for d in space.homology.all_invariant_factors]
    values = [Integer(0)] * len(factors)
    for index, exponent, c in zip(space.indices, space.exponents, coordinates):
        modulus = space.prime ** exponent
        values[index] = (Integer(c) * (factors[index] // modulus)) % factors[index]
    return values


def _moduli(space):
    return [space.prime ** e for e in space.exponents]


CASES = [
    (T(3, 4), 3, 2),
    (T(2, 3), 2, 3),
    (T(2, 3) + T(2, 3) + T(2, 3), 3, 2),
    (_cable((2, 9)) + T(4, 9), 2, 3),
    (_cable((2, 9)) + T(4, 9), 4, 3),
    (T(2, 5) + (-T(2, 5)), 2, 5),
    (T(2, 3) + T(3, 4), 3, 2),
    (T(3, 4) + T(2, 5), 5, 2),
    (T(2, 7), 7, 2),
    (T(2, 7) + T(2, 7), 7, 2),
    (T(4, 5), 4, 5),
    (T(4, 5) + (-T(4, 5)), 4, 5),
    (T(4, 5) + T(3, 4), 4, 3),
    (_cable((2, 7)), 7, 2),
    (T(3, 8), 9, 2),
    (T(4, 9), 8, 3),
]
IDS = [f"{knot}-n{n}-q{q}" for knot, n, q in CASES]


@pytest.mark.parametrize("knot, n, prime", CASES, ids=IDS)
def test_block_lengths_match_the_alexander_polynomial(knot, n, prime):
    space, _, blocks = _blocks(knot, n, prime)
    lengths = _alexander_lengths(knot, n, prime)
    assert {b.factor: b.length for b in blocks} == {f: l for f, l in lengths.items() if l}
    assert sum(b.order_exponent for b in blocks) == space.order_exponent


@pytest.mark.parametrize("knot, n, prime", CASES, ids=IDS)
def test_projectors_split_h_q_and_commute_with_the_deck(knot, n, prime):
    space, deck, blocks = _blocks(knot, n, prime)
    moduli = _moduli(space)
    size = space.rank
    A = _element_numerator_matrix(space, deck)
    elements = list(itertools.islice(itertools.product(*[range(m) for m in moduli]), 300))
    for c in elements:
        pieces = [b.project(c) for b in blocks]
        total = tuple(sum(p[j] for p in pieces) % moduli[j] for j in range(size))
        assert total == tuple(Integer(x) % m for x, m in zip(c, moduli))
        for b, piece in zip(blocks, pieces):
            assert b.project(piece) == piece
            for other in blocks:
                if other is not b:
                    assert not any(other.project(piece))
            # epsilon_u(s) commutes with s.
            image = [sum(A[j][k] * c[k] for k in range(size)) % moduli[j] for j in range(size)]
            projected_image = [
                sum(A[j][k] * piece[k] for k in range(size)) % moduli[j] for j in range(size)
            ]
            assert b.project(image) == tuple(projected_image)


@pytest.mark.parametrize("knot, n, prime", CASES, ids=IDS)
def test_character_blocks_are_dual_to_element_blocks(knot, n, prime):
    space, deck, blocks = _blocks(knot, n, prime)
    homology = space.homology
    level = space.exponent
    by_label = {b.label: b for b in blocks}
    moduli = _moduli(space)
    # chi o epsilon_u(s) equals epsilon_{-u}(t) chi, where t chi = chi o s^(-1).
    translate = deck.numerator_matrix(space, 1)
    for b in blocks:
        dual = by_label[b.dual]
        expected = _evaluate_on_matrix(dual.idempotent, translate, moduli, rows=False)
        assert tuple(tuple(int(x) for x in row) for row in expected.rows()) == b.character_projector
    # A character supported on H_u vanishes on every other block.
    for b in blocks:
        for k in b.character_generators:
            chi = space.character(list(k), level=level)
            for other in blocks:
                for g in other.generators:
                    value = chi(homology.element(_structural(space, g)))
                    if other is not b:
                        assert value == 0
    # ... and every character of H_q is the sum of its block parts.
    for k in itertools.islice(itertools.product(*[range(m) for m in moduli]), 100):
        parts = [b.project_character(k) for b in blocks]
        assert tuple(sum(p[j] for p in parts) % moduli[j] for j in range(len(k))) == tuple(
            Integer(x) % m for x, m in zip(k, moduli)
        )


@pytest.mark.parametrize("knot, n, prime", CASES, ids=IDS)
def test_s_acts_on_h_u_mod_q_through_f_u(knot, n, prime):
    space, deck, blocks = _blocks(knot, n, prime)
    moduli = _moduli(space)
    A = _element_numerator_matrix(space, deck)
    for b in blocks:
        coefficients = [Integer(c) for c in b.factor.change_ring(GF(prime)).list()]
        F = _evaluate_on_matrix(coefficients, A, moduli, rows=True)
        for g in b.generators:
            image = [sum(F[j, k] * g[k] for k in range(len(g))) % moduli[j] for j in range(len(g))]
            assert all(x % prime == 0 for x in image)
        assert _span_invariants(b.generators, moduli) == _span_invariants(
            [b.project(g) for g in b.generators], moduli
        )


def test_known_block_structures():
    _, _, (block,) = _blocks(T(3, 4), 3, 2)
    assert block.self_dual and not block.singular and not block.elementary
    assert block.degree == 2 and block.type == (0, 1) and block.length == 2 and block.rank == 1
    assert "self-dual" in repr(block) and "type (0, 1)" in repr(block)

    for knot, prime in [(T(2, 3), 3), (T(2, 5) + (-T(2, 5)), 5), (Knot.torus_knot(2, 9), 3)]:
        _, _, (block,) = _blocks(knot, 2, prime)
        assert block.singular and block.self_dual and block.degree == 1

    _, _, blocks = _blocks(T(2, 7) + T(2, 7), 7, 2)
    assert [b.degree for b in blocks] == [3, 3]
    assert [b.dual for b in blocks] == [blocks[1].label, blocks[0].label]
    assert all(not b.self_dual and b.elementary and b.rank == 2 for b in blocks)

    _, _, blocks = _blocks(T(4, 5), 4, 5)
    singular = [b for b in blocks if b.singular]
    paired = [b for b in blocks if not b.self_dual]
    assert len(singular) == 1 and len(paired) == 2
    assert {str(b.factor) for b in paired} == {"t + 2", "t + 3"}


@pytest.mark.parametrize("prime, n, precision", [(2, 7, 1), (2, 9, 3), (3, 4, 2), (5, 4, 3), (3, 8, 4), (7, 9, 2)])
def test_idempotents_are_orthogonal_and_lift_the_crt_ones(prime, n, precision):
    factors, idempotents = _block_idempotents(prime, n, precision)
    ring = PolynomialRing(Zmod(prime ** precision), "t")
    t = ring.gen()
    modulus = t ** n - 1
    polys = [ring(list(e)) for e in idempotents]
    for a, b in itertools.combinations_with_replacement(range(len(polys)), 2):
        product = (polys[a] * polys[b]) % modulus
        assert product == (polys[a] if a == b else 0)
    assert sum(polys) % modulus == 1
    base = factors[0].parent()
    for factor, e in zip(factors, idempotents):
        reduced = base([Integer(c) for c in e])
        for other in factors:
            assert reduced % other == (1 if other == factor else 0)
    assert list(factors) == sorted(factors, key=lambda f: (f.degree(), [int(c) for c in reversed(f.list())]))


def test_blocks_are_frozen_records():
    _, _, (block,) = _blocks(T(3, 4), 3, 2)
    assert isinstance(block, PrimaryBlock)
    with pytest.raises(AttributeError):
        block.label = 5
    with pytest.raises(ValueError, match="Expected 2 coordinates"):
        block.project((1,))
    with pytest.raises(ValueError, match="Expected 2 numerators"):
        block.project_character((1, 2, 3))


def test_primary_blocks_validation():
    homology = BranchedCoverHomology(T(3, 4), 3)
    (space,) = primary_character_spaces(homology)
    with pytest.raises(TypeError):
        primary_blocks(homology, deck_action(homology))
    with pytest.raises(TypeError):
        primary_blocks(space, homology)
    with pytest.raises(ValueError, match="different homology"):
        primary_blocks(space, deck_action(BranchedCoverHomology(T(3, 4), 3)))
