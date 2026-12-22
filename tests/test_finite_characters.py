"""Primary character spaces in the structural basis (plan Step 3).

The examples are those of notes/ga-twisted-sliceness.tex: the
Hedden-Kirk-Livingston knot of Section 8, T(2,9) and T(3,4) from
Section 7, and the nonsquare-order obstruction of Section 6.
"""

from itertools import product as cartesian

import pytest
from sage.all import GF, QQ, Integer, vector

from gaknot import (
    BranchedCoverHomology,
    Character,
    GeneralizedAlgebraicKnot as Knot,
    PrimaryCharacterSpace,
    character_from_flat_values,
    character_order,
    homology_order,
    primary_character_spaces,
)


def _hkl_homology():
    cable = lambda l: Knot.iterated_torus_knot([(2, 3), (2, l)])
    knot = cable(13) + Knot.torus_knot(2, 15) + (-cable(15)) + (-Knot.torus_knot(2, 13))
    return BranchedCoverHomology(knot, 2)


# ----------------------------------------------------------------------
# Flat character values
# ----------------------------------------------------------------------

def test_flat_values_round_trip_with_empty_and_repeated_layers():
    """The HKL cables have empty companion layers; the degree-4 cable repeats one."""
    cable = Knot.iterated_torus_knot([(2, 3), (2, 5)])
    cases = [
        (_hkl_homology(), [QQ(1) / 13, QQ(1) / 3, QQ(2) / 5, 0]),
        (BranchedCoverHomology(cable + (-cable), 4),
         [QQ(1) / 5, QQ(1) / 3, 0, QQ(2) / 5, 0, QQ(2) / 3]),
    ]
    for homology, flat in cases:
        chi = character_from_flat_values(homology, flat)
        assert chi.values == [QQ(v) for v in flat]
        assert character_from_flat_values(homology, chi.values) == chi
        assert character_from_flat_values(homology, tuple(flat)) == chi


def test_flat_values_validation():
    homology = _hkl_homology()
    with pytest.raises(ValueError, match="Expected 4 structural values"):
        character_from_flat_values(homology, [0, 0, 0])
    with pytest.raises(TypeError, match="list or tuple"):
        character_from_flat_values(homology, "0000")
    with pytest.raises(TypeError, match="BranchedCoverHomology"):
        character_from_flat_values("H", [0, 0, 0, 0])
    with pytest.raises(ValueError, match="not compatible"):
        character_from_flat_values(homology, [QQ(1) / 2, 0, 0, 0])


# ----------------------------------------------------------------------
# Orders
# ----------------------------------------------------------------------

def test_homology_and_character_orders():
    homology = _hkl_homology()
    assert homology_order(homology) == 13**2 * 15**2
    assert character_order(character_from_flat_values(homology, [0, QQ(1) / 3, QQ(2) / 3, 0])) == 3
    assert character_order(character_from_flat_values(homology, [QQ(1) / 13, QQ(1) / 3, 0, 0])) == 39
    assert character_order(character_from_flat_values(homology, [0, 0, 0, 0])) == 1
    with pytest.raises(TypeError, match="Character"):
        character_order([0])


def test_free_homology_is_rejected():
    """The six-fold trefoil cover has first Betti number two (note, Section 2)."""
    homology = BranchedCoverHomology(Knot.torus_knot(2, 3), 6)
    with pytest.raises(ValueError, match="finite"):
        homology_order(homology)
    with pytest.raises(ValueError, match="finite"):
        primary_character_spaces(homology)
    with pytest.raises(ValueError, match="finite"):
        PrimaryCharacterSpace(homology, 2)


def test_trivial_homology_has_no_primary_parts():
    """The five-fold cover of the trefoil is the Poincare homology sphere."""
    homology = BranchedCoverHomology(Knot.torus_knot(2, 3), 5)
    assert homology_order(homology) == 1
    assert primary_character_spaces(homology) == ()


# ----------------------------------------------------------------------
# Primary spaces
# ----------------------------------------------------------------------

def test_hkl_primary_spaces():
    """Section 8: the 3-primary part is (Z/3)^2 on the middle summands."""
    spaces = primary_character_spaces(_hkl_homology())
    assert [space.prime for space in spaces] == [3, 5, 13]
    three, five, thirteen = spaces
    for space, indices in ((three, (1, 2)), (five, (1, 2)), (thirteen, (0, 3))):
        assert space.indices == indices
        assert space.exponents == (1, 1)
        assert space.rank == 2 and space.half_rank == 1 and space.exponent == 1
        assert space.has_square_order
    chi = three.character([1, 2])
    assert chi.values == [0, QQ(1) / 3, QQ(2) / 3, 0]
    assert three.numerators(chi) == (1, 2)


def test_t34_degree_three_has_exponent_two():
    """Section 7: H_1(Sigma_3 T(3,4)) = (Z/4)^2, so kappa = 2 and e = 2."""
    homology = BranchedCoverHomology(Knot.torus_knot(3, 4), 3)
    (space,) = primary_character_spaces(homology)
    assert space.prime == 2 and space.exponents == (2, 2)
    assert space.half_rank == 2 and space.exponent == 2
    # Smith values (1/4, 1/4) give the sheet exponents (2,1,1) mod 4 of the
    # note, as in test_orientation_reversed_mirror_does_not_negate_character.
    chi = space.character([1, 1], level=2)
    assert chi.values == [QQ(1) / 4, QQ(1) / 4]
    assert character_order(chi) == 4
    assert space.numerators(chi) == (1, 1)
    assert space.numerators(space.character([2, 1], level=2)) == (2, 1)
    assert space.character([1, 0], level=1).values == [QQ(1) / 2, 0]


def test_t29_levels_and_numerators():
    """Section 7: H = Z/9 in degree two; 1/3 kills 3H, 1/9 is faithful."""
    (space,) = primary_character_spaces(BranchedCoverHomology(Knot.torus_knot(2, 9), 2))
    assert space.exponents == (2,) and space.half_rank == 1 and space.exponent == 2
    third = space.character([1], level=1)
    ninth = space.character([1], level=2)
    assert third.values == [QQ(1) / 3] and ninth.values == [QQ(1) / 9]
    assert space.numerators(third) == (3,)
    assert space.numerators(third, level=1) == (1,)
    with pytest.raises(ValueError, match="not killed by 3\\^1"):
        space.numerators(ninth, level=1)


def test_nonsquare_order_has_no_half_rank():
    """Section 6: |H_3| = 3 for the trefoil double cover, so no metabolizer exists."""
    (space,) = primary_character_spaces(BranchedCoverHomology(Knot.torus_knot(2, 3), 2))
    assert not space.has_square_order and space.order_exponent == 1
    with pytest.raises(ValueError, match="not a square"):
        space.half_rank


def test_order_q_vectors_round_trip():
    space = primary_character_spaces(_hkl_homology())[0]
    F = space.order_q_space()
    assert F.base_ring() == GF(3) and F.dimension() == 2
    for entries in cartesian(range(3), repeat=2):
        v = F(list(entries))
        chi = space.character_from_vector(v)
        assert space.vector_from_character(chi) == v
        assert character_order(chi) == (1 if v.is_zero() else 3)


def test_primary_space_validation():
    homology = _hkl_homology()
    with pytest.raises(ValueError, match="does not divide"):
        PrimaryCharacterSpace(homology, 7)
    with pytest.raises(ValueError, match="prime integer"):
        PrimaryCharacterSpace(homology, 9)
    with pytest.raises(ValueError, match="prime integer"):
        PrimaryCharacterSpace(homology, True)
    space = PrimaryCharacterSpace(homology, 3)
    with pytest.raises(ValueError, match="Expected 2 numerators"):
        space.character([1])
    with pytest.raises(TypeError, match="integers"):
        space.character([QQ(1) / 2, 0])
    with pytest.raises(ValueError, match="level"):
        space.character([1, 0], level=0)
    with pytest.raises(ValueError, match="not supported on H_3"):
        space.numerators(character_from_flat_values(homology, [QQ(1) / 13, 0, 0, 0]))
    other = BranchedCoverHomology(Knot.torus_knot(2, 15), 2)
    with pytest.raises(ValueError, match="different homology"):
        space.numerators(Character(other, [[[0]]]))
    with pytest.raises(ValueError, match="Expected a vector"):
        space.character_from_vector([1, 2, 0])


@pytest.mark.parametrize("degree", [2, 3, 4, 5, 7, 8, 9])
def test_prime_power_degrees_have_order_prime_to_p(degree):
    """Section 2: in degree p^nu the order of H_1 is prime to p."""
    knots = [
        Knot.torus_knot(2, 3),
        Knot.torus_knot(3, 4),
        Knot.iterated_torus_knot([(2, 3), (2, 5)]),
        Knot.torus_knot(2, 5) + (-Knot.torus_knot(3, 5)),
    ]
    p = Integer(degree).prime_factors()[0]
    for knot in knots:
        spaces = primary_character_spaces(BranchedCoverHomology(knot, degree))
        assert all(space.prime != p for space in spaces)
