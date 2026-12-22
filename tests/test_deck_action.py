"""The deck action on structural coordinates (plan Step 4).

The deck generator s is built from the torus Smith data and the companion
copies of the satellite formula. A wrong wrap-around exponent would leave
every twisted order unchanged, since companion torsions are themselves
deck invariant, so the companion recursion is checked against its
defining relation s^p iota_0 = iota_0 s_K (notes/ga-torsion.tex,
Proposition 2) in a case where the exponent u = (p/h)^(-1) mod d is 2.
"""

import itertools
import random

import pytest
from sage.all import GF, QQ, ZZ, gcd, matrix

from gaknot import (
    BranchedCoverHomology,
    Character,
    DeckAction,
    GeneralizedAlgebraicKnot as Knot,
    PrimaryCharacterSpace,
    character_from_flat_values,
    deck_action,
    primary_character_spaces,
    twisted_alexander_h1_order,
)
from gaknot.invariants.torus_character import torus_pattern_phase_orbit


KNOTS = {
    "T(2,3)": Knot.torus_knot(2, 3),
    "T(3,4)": Knot.torus_knot(3, 4),
    "T(2,5)": Knot.torus_knot(2, 5),
    "C(2,3;2,5)": Knot.iterated_torus_knot([(2, 3), (2, 5)]),
    "C(2,3;6,5)": Knot.iterated_torus_knot([(2, 3), (6, 5)]),
    "C(2,3;2,5;2,7)": Knot.iterated_torus_knot([(2, 3), (2, 5), (2, 7)]),
    "sum": Knot.torus_knot(3, 4) + (-Knot.iterated_torus_knot([(2, 3), (2, 5)])),
}
DEGREES = (2, 3, 4, 5, 7, 8, 9)


def _random_character(homology, rng):
    return character_from_flat_values(
        homology,
        [QQ(rng.randrange(d)) / d if d else 0 for d in homology.all_invariant_factors],
    )


def _equal_mod(first, second, factors):
    """Compare two homomorphisms of ⊕ Z/factors[i] given row by row."""
    return all(
        (first[i, j] - second[i, j]) % factors[i] == 0
        for i in range(len(factors))
        for j in range(first.ncols())
    )


def _finite_cases():
    for name, knot in KNOTS.items():
        for n in DEGREES:
            homology = BranchedCoverHomology(knot, n)
            if homology.betti_number == 0:
                yield name, n, homology


@pytest.mark.parametrize("name, n, homology", list(_finite_cases()))
def test_deck_matrix_is_a_well_defined_automorphism_of_order_n(name, n, homology):
    S = deck_action(homology)
    factors = S.factors
    identity = matrix.identity(ZZ, len(factors))
    # Each column respects the relation d_j e_j = 0.
    assert all(
        S.matrix[i, j] * factors[j] % factors[i] == 0
        for i in range(len(factors))
        for j in range(len(factors))
    )
    assert _equal_mod(S.power(n), identity, factors)
    assert _equal_mod(S.power(0), identity, factors)
    assert _equal_mod(S.power(-1) * S.matrix, identity, factors)
    # The deck norm 1 + s + ... + s^(n-1) vanishes on H (note, Section 2).
    norm = sum((S.power(k) for k in range(n)), matrix(ZZ, len(factors), len(factors)))
    assert _equal_mod(norm, matrix(ZZ, len(factors), len(factors)), factors)
    if n == 2:
        # s^2 = 1 and s - 1 is invertible, so s = -1 (note, Section 7).
        assert _equal_mod(S.matrix, -identity, factors)


@pytest.mark.parametrize(
    "knot, n",
    [
        (Knot.torus_knot(3, 4), 3),
        (Knot.iterated_torus_knot([(2, 3), (6, 5)]), 9),
        (Knot.iterated_torus_knot([(2, 3), (2, 5)]), 8),
    ],
)
def test_s_minus_one_has_no_fixed_points(knot, n):
    """s - 1 is invertible on H, so s fixes only zero; checked by brute force."""
    homology = BranchedCoverHomology(knot, n)
    S = deck_action(homology)
    fixed = [
        values
        for values in itertools.product(*[range(d) for d in S.factors])
        if S.apply(homology.element(list(values))) == homology.element(list(values))
    ]
    assert fixed == [tuple(0 for _ in S.factors)]


@pytest.mark.parametrize(
    "knot",
    [
        Knot.torus_knot(3, 4),
        Knot.torus_knot(2, 5),
        Knot.iterated_torus_knot([(2, 3), (6, 5)]),
        Knot.iterated_torus_knot([(2, 3), (3, 4)]),
    ],
)
def test_pattern_block_matches_the_torus_phase_orbit(knot):
    """chi(s^j x_0) equals the independently computed torus phase a_j."""
    rng = random.Random(11)
    p, q = knot.description[0][1][-1]
    for n in (2, 3, 4, 5, 8, 9):
        homology = BranchedCoverHomology(knot, n)
        if homology.betti_number or not homology.all_invariant_factors:
            continue
        S = deck_action(homology)
        width = len(homology.decomposition[0]["layers"][0]["base_factors"])
        for _ in range(3):
            chi = _random_character(homology, rng)
            orbit = torus_pattern_phase_orbit(p, q, n, chi.restrict_to_layer(0, 0)[0])
            padding = [0] * (len(S.factors) - width)
            x0 = homology.element(list(orbit.smith_coordinates[0]) + padding)
            assert [chi(S.apply(x0, j)) for j in range(n)] == list(orbit.phase_arguments)


@pytest.mark.parametrize(
    "cables, n, u",
    [
        ([(2, 3), (6, 5)], 9, 2),
        ([(2, 3), (2, 5)], 4, 1),
        ([(2, 3), (2, 5)], 8, 1),
        ([(2, 3), (3, 4)], 9, 1),
        ([(2, 3), (2, 5), (2, 7)], 8, 1),
    ],
)
def test_companion_copies_satisfy_the_lifted_meridian_relation(cables, n, u):
    """s^p maps every companion copy to itself by the companion deck matrix."""
    knot = Knot.iterated_torus_knot(cables)
    homology = BranchedCoverHomology(knot, n)
    S = deck_action(homology)
    p = cables[-1][0]
    h = gcd(n, p)
    d = n // h
    assert (u * (p // h) - 1) % d == 0
    companion = deck_action(
        BranchedCoverHomology(Knot.iterated_torus_knot(cables[:-1]), d)
    )
    layers = homology.decomposition[0]["layers"]
    pattern_width = len(layers[0]["base_factors"])
    widths = [layer["multiplicity"] * len(layer["base_factors"]) // h for layer in layers[1:]]

    def copy_indices(copy):
        indices, start = [], pattern_width
        for width in widths:
            indices += [start + copy * width + offset for offset in range(width)]
            start += h * width
        return indices

    power = S.power(p)
    for copy in range(h):
        indices = copy_indices(copy)
        block = power.matrix_from_rows_and_columns(indices, indices)
        assert _equal_mod(block, companion.matrix, companion.factors)
        outside = [i for i in range(len(S.factors)) if i not in indices]
        assert all(power[i, c] % S.factors[i] == 0 for i in outside for c in indices)


@pytest.mark.parametrize(
    "knot, n",
    [
        (Knot.iterated_torus_knot([(2, 3), (6, 5)]), 9),
        (Knot.iterated_torus_knot([(2, 3), (2, 5)]), 8),
        (Knot.torus_knot(3, 4) + (-Knot.iterated_torus_knot([(2, 3), (2, 5)])), 3),
        (Knot.torus_knot(3, 4), 9),
    ],
)
def test_deck_translates_have_equal_twisted_orders(knot, n):
    """A deck translate conjugates the representation (note, Section 7)."""
    rng = random.Random(5)
    homology = BranchedCoverHomology(knot, n)
    S = deck_action(homology)
    for _ in range(4):
        chi = _random_character(homology, rng)
        translate = S.translate_character(chi)
        first = twisted_alexander_h1_order(knot, chi, zero_surgery=True)
        second = twisted_alexander_h1_order(knot, translate, zero_surgery=True)
        field = max(first.base_ring(), second.base_ring(), key=lambda F: F.degree())
        assert first.change_ring(field) == second.change_ring(field)
        assert S.translate_character(chi, n) == chi
        assert S.translate_character(S.translate_character(chi, 2), -2) == chi


def test_order_q_dual_matrix_matches_character_translation():
    knot = Knot.iterated_torus_knot([(2, 3), (6, 5)])
    homology = BranchedCoverHomology(knot, 9)
    S = deck_action(homology)
    for space in primary_character_spaces(homology):
        G = S.order_q_dual_matrix(space)
        assert G.base_ring() == GF(space.prime)
        for vector in space.order_q_space():
            chi = space.character_from_vector(vector)
            expected = space.vector_from_character(S.translate_character(chi))
            assert vector * G == expected
        assert G ** 9 == 1


def test_mirror_uses_the_same_matrix():
    cable = Knot.iterated_torus_knot([(2, 3), (2, 5)])
    assert deck_action(BranchedCoverHomology(cable, 8)).matrix == deck_action(
        BranchedCoverHomology(-cable, 8)
    ).matrix


def test_deck_action_validation():
    homology = BranchedCoverHomology(Knot.torus_knot(3, 4), 3)
    other = BranchedCoverHomology(Knot.torus_knot(2, 5), 2)
    S = DeckAction(homology)
    with pytest.raises(TypeError, match="BranchedCoverHomology"):
        DeckAction("H")
    with pytest.raises(TypeError, match="integer"):
        S.power(QQ(1) / 2)
    with pytest.raises(TypeError, match="BranchedCoverHomologyElement"):
        S.apply([1, 0])
    with pytest.raises(ValueError, match="different homology"):
        S.apply(other.element([1]))
    with pytest.raises(TypeError, match="Character"):
        S.translate_character("chi")
    with pytest.raises(ValueError, match="different homology"):
        S.translate_character(Character(other, [[[0]]]))
    with pytest.raises(TypeError, match="PrimaryCharacterSpace"):
        S.order_q_dual_matrix("space")
    with pytest.raises(ValueError, match="different homology"):
        S.order_q_dual_matrix(PrimaryCharacterSpace(other, 5))
