"""Metabelian torsion in the transported Smith marking of signed summands."""

import pytest
from sage.all import QQ, CyclotomicField
from gaknot import (
    BranchedCoverHomology, Character, GeneralizedAlgebraicKnot as Knot,
    twisted_alexander_polynomial, zero_surgery_twisted_alexander,
)


def test_orientation_reversed_mirror_does_not_negate_character():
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
    trefoil = Knot.torus_knot(2, 3)
    knot = -trefoil + trefoil
    chi = Character(BranchedCoverHomology(knot, 5), [[[]], [[]]])
    exterior = chi.twisted_alexander_polynomial()
    t = exterior.parent().gen()
    assert exterior == (1-t+t**2)**2 / (t-1)
