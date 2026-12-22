"""Metabelian torsion in the transported Smith marking of signed summands.

Propositions 3 and 4 of notes/ga-torsion.tex distinguish the joining
factors for torsions from those for first-homology orders. These tests
fix the exact sign of the torsion representatives in addition to checking
their divisors.
"""

import pytest
from sage.all import QQ, CyclotomicField
from gaknot import (
    BranchedCoverHomology, Character, GeneralizedAlgebraicKnot as Knot,
    twisted_alexander_h1_order, twisted_alexander_polynomial, zero_surgery_twisted_alexander,
)


def test_orientation_reversed_mirror_does_not_negate_character():
    """Distinguish transported and negated markings by their zeros at i and -i.

    For T(3,4) the deck exponents (2,1,1) give one factor -t-1 and two
    factors it-1 in the denominator of the divisor-cover formula.
    """
    knot = Knot.torus_knot(3, 4)
    a = QQ(1)/4
    chi = Character(BranchedCoverHomology(-knot, 3), [[[a, a]]])
    exterior = twisted_alexander_polynomial(-knot, chi)
    t = exterior.parent().gen()
    i = exterior.parent().base_ring().gen()
    # Orbit (2,1,1) has a double zero at i. Negation moves it to -i.
    assert exterior == (1-t**4)**2 / ((-t-1)*(i*t-1)**2)
    assert exterior(i) == 0 and exterior(-i) != 0
    with pytest.raises(ValueError, match="supplied knot"):
        twisted_alexander_polynomial(knot, chi)


def test_signed_sum_mixed_orders_and_repeated_components():
    """Combine third and fifth roots in one field without identifying trefoil copies.

    The double-cover trefoil factors are 1-t and (1+t+t^2)/(1-t).
    Their denominators cancel in the product, leaving the two joining
    factors (1-t)^2 from Proposition 3 of the note.
    """
    trefoil = Knot.torus_knot(2, 3)
    knot = trefoil + (-Knot.torus_knot(2, 5)) + trefoil
    chi = Character(BranchedCoverHomology(knot, 2), [[[QQ(1)/3]], [[QQ(1)/5]], [[0]]])
    exterior = chi.twisted_alexander_polynomial()
    t = exterior.parent().gen()
    field = exterior.parent().base_ring()
    assert field == CyclotomicField(15)
    z = field.gen()**3
    # The two trefoils have different restrictions. Only one meridian remains.
    middle = (1-t**5) / ((z*t-1)*(t/z-1))
    assert exterior == (1-t)**2 * (1+t+t**2) * middle
    assert zero_surgery_twisted_alexander(knot, chi) == exterior / (1-t)


def test_inverse_cable_pair_retains_both_factors_and_copy_order():
    """Proposition 3 gives (1-t)E^2 for this inverse pair in degree four.

    The transported character keeps the nonzero restriction on the first
    copy. Filling divides by 1-t and leaves the square of the cable torsion.
    """
    cable = Knot.iterated_torus_knot([(2, 3), (2, 5)])
    values = [[QQ(1)/5], [QQ(1)/3, 0]]
    pos = Character(BranchedCoverHomology(cable, 4), [values])
    neg = Character(BranchedCoverHomology(-cable, 4), [values])
    component = pos.twisted_alexander_polynomial()
    assert neg.twisted_alexander_polynomial() == component
    knot = cable + (-cable)
    chi = Character(BranchedCoverHomology(knot, 4), [values, values])
    t = component.parent().gen()
    assert chi.twisted_alexander_polynomial() == (1-t)*component**2
    assert zero_surgery_twisted_alexander(knot, chi) == component**2


def test_signed_sum_odd_degree_no_smith_generators():
    """Fifth powers permute the two primitive sixth roots of the trefoil.

    The zero-character resultant is therefore the square of the original
    trefoil polynomial for this pair. One shared denominator t-1 remains.
    """
    trefoil = Knot.torus_knot(2, 3)
    knot = -trefoil + trefoil
    chi = Character(BranchedCoverHomology(knot, 5), [[[]], [[]]])
    exterior = chi.twisted_alexander_polynomial()
    t = exterior.parent().gen()
    assert exterior == (1-t+t**2)**2 / (t-1)


@pytest.mark.parametrize("nonzero", range(4))
def test_h1_order_counts_nonzero_restrictions(nonzero):
    """Test Proposition 4 with zero through three nonzero restrictions.

    Only after the first nonzero restriction does each further one add
    a factor of t-1 to the exterior order and two to the filled order.
    """
    trefoil = Knot.torus_knot(2, 3)
    knot = trefoil + (-trefoil) + trefoil
    values = [[[QQ(1)/3 if i < nonzero else 0]] for i in range(3)]
    chi = Character(BranchedCoverHomology(knot, 2), values)
    exterior = twisted_alexander_h1_order(knot, chi)
    surgery = twisted_alexander_h1_order(knot, chi, zero_surgery=True)
    t = exterior.parent().gen()
    # A single trefoil gives orders (t-1, 1) for a nonzero character
    # and (Phi_3, Phi_3) for the trivial character.
    trivial = (t**2+t+1)**(3-nonzero)
    correction = (t-1)**max(nonzero-1, 0)
    assert exterior == trivial * (t-1)**nonzero * correction
    assert surgery == trivial * correction**2


def test_free_rank_can_cancel_both_trivial_character_poles():
    """Both trefoil roots have sixth power one, giving resultant (t-1)^2.

    Filling cancels both factors in torsion. Recovering the homology
    order must still use the trivial-character correction.
    """
    knot = Knot.torus_knot(2, 3)
    chi = Character(BranchedCoverHomology(knot, 6), [[[0, 0]]])
    assert zero_surgery_twisted_alexander(knot, chi) == 1
    for filled in (False, True):
        order = twisted_alexander_h1_order(knot, chi, zero_surgery=filled)
        assert order == (order.parent().gen()-1)**2
    with pytest.raises(TypeError, match="boolean"):
        twisted_alexander_h1_order(knot, chi, zero_surgery="False")
