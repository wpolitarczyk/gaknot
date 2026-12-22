"""Orbit reduction of characters and the verdict table (plan Step 5).

Section 7 of notes/ga-twisted-sliceness.tex: rescaling a character by a
unit applies a Galois automorphism to its order, and a deck translate
conjugates the representation. One twisted computation per deck orbit of
cyclic character subgroups therefore suffices, but nonunit multiples must
be tested separately.
"""

import pytest
from sage.all import GF, QQ, gcd

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SurgeryOrderCache,
    VerdictTable,
    canonical_generator,
    character_order,
    cyclic_subgroup_generators,
    deck_action,
    deck_orbit,
    deck_orbits,
    primary_character_spaces,
    projective_points,
    subgroup_key,
)


def _hkl():
    cable = lambda l: Knot.iterated_torus_knot([(2, 3), (2, l)])
    return cable(13) + Knot.torus_knot(2, 15) + (-cable(15)) + (-Knot.torus_knot(2, 13))


def _space(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    return space


# ----------------------------------------------------------------------
# Lines and cyclic subgroups
# ----------------------------------------------------------------------

def test_hkl_has_exactly_four_order_three_lines():
    """Section 8: up to scaling there are four order-three characters."""
    space = _space(_hkl(), 2, 3)
    lines = projective_points(space)
    assert [tuple(v) for v in lines] == [(0, 1), (1, 0), (1, 1), (1, 2)]
    assert all(v.is_immutable() for v in lines)


@pytest.mark.parametrize(
    "knot, n, prime, count",
    [
        (Knot.torus_knot(3, 4), 3, 2, 3),        # F_2^2
        (Knot.torus_knot(2, 5), 5, 2, 15),       # F_2^4
        (Knot.iterated_torus_knot([(2, 3), (2, 5)]), 8, 3, 4),
    ],
)
def test_line_count_and_agreement_with_level_one_subgroups(knot, n, prime, count):
    space = _space(knot, n, prime)
    lines = projective_points(space)
    assert len(lines) == count == (prime**space.rank - 1) // (prime - 1)
    subgroups = cyclic_subgroup_generators(space, level=1)
    from_subgroups = [tuple(space.vector_from_character(chi)) for chi in subgroups]
    assert len(from_subgroups) == len(lines)
    assert set(from_subgroups) == {tuple(v) for v in lines}


def test_cyclic_subgroups_of_z9_and_z4_squared():
    """Z/9 has subgroups of orders 3 and 9; (Z/4)^2 has 3 of order 2 and 6 of order 4."""
    z9 = _space(Knot.torus_knot(2, 9), 2, 3)
    assert [chi.values for chi in cyclic_subgroup_generators(z9)] == [[QQ(1) / 3], [QQ(1) / 9]]
    assert [chi.values for chi in cyclic_subgroup_generators(z9, level=1)] == [[QQ(1) / 3]]

    z4 = _space(Knot.torus_knot(3, 4), 3, 2)
    generators = cyclic_subgroup_generators(z4)
    assert [character_order(chi) for chi in generators] == [2] * 3 + [4] * 6


def test_canonical_generator_is_unit_invariant():
    space = _space(Knot.torus_knot(3, 4), 3, 2)
    chi = space.character([1, 3], level=2)
    canonical = canonical_generator(space, chi)
    for unit in (1, 3):
        scaled = space.character([unit * 1, unit * 3], level=2)
        assert canonical_generator(space, scaled) == canonical
        assert subgroup_key(space, scaled) == subgroup_key(space, chi)
    # Doubling is not a unit: it generates a different subgroup.
    assert subgroup_key(space, space.character([2, 2], level=2)) != subgroup_key(space, chi)
    with pytest.raises(ValueError, match="trivial subgroup"):
        canonical_generator(space, space.character([0, 0], level=2))


# ----------------------------------------------------------------------
# Deck orbits
# ----------------------------------------------------------------------

def test_degree_two_deck_orbits_are_single_lines():
    """For n = 2 the deck action is -1, which fixes every line."""
    space = _space(_hkl(), 2, 3)
    deck = deck_action(space.homology)
    characters = [space.character_from_vector(v) for v in projective_points(space)]
    assert [len(orbit) for orbit in deck_orbits(space, deck, characters)] == [1, 1, 1, 1]


def test_t34_lines_form_one_deck_orbit_with_equal_orders():
    """On H/2H = F_4 the deck generator is multiplication by a cube root of unity."""
    space = _space(Knot.torus_knot(3, 4), 3, 2)
    deck = deck_action(space.homology)
    characters = [space.character_from_vector(v) for v in projective_points(space)]
    (orbit,) = deck_orbits(space, deck, characters)
    assert len(orbit) == 3
    cache = SurgeryOrderCache(3)
    odd_parts = {cache.odd_part(chi) for chi in orbit}
    assert len(odd_parts) == 1


def test_deck_orbits_partition_all_subgroups():
    space = _space(Knot.iterated_torus_knot([(2, 3), (2, 5)]), 8, 3)
    deck = deck_action(space.homology)
    generators = cyclic_subgroup_generators(space)
    orbits = deck_orbits(space, deck, generators)
    members = [subgroup_key(space, chi) for orbit in orbits for chi in orbit]
    assert len(members) == len(set(members)) == len(generators)
    assert deck_orbit(space, deck, generators[0])[0] == generators[0]


# ----------------------------------------------------------------------
# Verdict table
# ----------------------------------------------------------------------

def test_hkl_table_evaluates_each_line_once_and_all_fail():
    space = _space(_hkl(), 2, 3)
    table = VerdictTable(space, SurgeryOrderCache(2), deck_action(space.homology))
    assert [table.passes_vector(v) for v in projective_points(space)] == [False] * 4
    assert table.evaluations == 4 and len(table) == 4
    # Asking again computes nothing new.
    assert not table.passes_vector(projective_points(space)[0])
    assert table.evaluations == 4


def test_t34_one_evaluation_for_three_lines_and_nonunit_multiples():
    """Section 7: (2,1,1) fails, its double (0,2,2) passes."""
    space = _space(Knot.torus_knot(3, 4), 3, 2)
    deck = deck_action(space.homology)
    table = VerdictTable(space, SurgeryOrderCache(3), deck)
    assert all(table.passes_vector(v) for v in projective_points(space))
    assert table.evaluations == 1 and len(table) == 3
    assert not table.passes(space.character([1, 1], level=2))
    assert table.passes(space.character([2, 2], level=2))
    generators = cyclic_subgroup_generators(space)
    for chi in generators:
        table.passes(chi)
    assert table.evaluations == len(deck_orbits(space, deck, generators))
    assert len(table) == len(generators)


def test_without_deck_each_subgroup_is_evaluated():
    space = _space(Knot.torus_knot(3, 4), 3, 2)
    table = VerdictTable(space, SurgeryOrderCache(3))
    for v in projective_points(space):
        table.passes_vector(v)
    assert table.evaluations == 3


def test_unit_rescaling_gives_galois_conjugate_odd_parts():
    """Faithful characters 1/9 and 2/9 on T(2,9): odd(2 chi) = sigma_2(odd(chi))."""
    space = _space(Knot.torus_knot(2, 9), 2, 3)
    cache = SurgeryOrderCache(2)
    chi = space.character([1], level=2)
    doubled = space.character([2], level=2)
    first, second = cache.odd_part(chi), cache.odd_part(doubled)
    field = first.base_ring()
    assert field.gen().multiplicative_order() == 9
    sigma = field.hom([field.gen() ** 2])
    assert second == first.map_coefficients(sigma)
    assert first != second and first.degree() == second.degree() == 6
    table = VerdictTable(space, cache)
    representative, odd = table.representative(doubled)
    assert representative == canonical_generator(space, chi) and odd == first


def test_verdict_table_validation():
    space = _space(Knot.torus_knot(3, 4), 3, 2)
    other = _space(Knot.torus_knot(2, 5), 2, 5)
    with pytest.raises(TypeError, match="PrimaryCharacterSpace"):
        VerdictTable("space", SurgeryOrderCache(3))
    with pytest.raises(TypeError, match="SurgeryOrderCache"):
        VerdictTable(space, "cache")
    with pytest.raises(ValueError, match="cover degrees"):
        VerdictTable(space, SurgeryOrderCache(2))
    with pytest.raises(TypeError, match="DeckAction"):
        VerdictTable(space, SurgeryOrderCache(3), "deck")
    with pytest.raises(ValueError, match="different homology"):
        VerdictTable(space, SurgeryOrderCache(3), deck_action(other.homology))
    with pytest.raises(ValueError, match="different homology"):
        deck_orbit(space, deck_action(other.homology), space.character([1, 0]))
    with pytest.raises(TypeError, match="PrimaryCharacterSpace"):
        projective_points("space")
    table = VerdictTable(space, SurgeryOrderCache(3))
    with pytest.raises(ValueError, match="trivial subgroup"):
        table.passes(space.character([0, 0]))
