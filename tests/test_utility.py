"""Unit tests for shared algebraic utilities in ``gaknot.utils.utility``."""

import pytest
from sage.all import QQ, ZZ

from gaknot.utils.utility import (
    alexander_polynomial_iterated_knot,
    alexander_polynomial_torus_knot,
    mod_one,
)


def test_mod_one_exact_and_float_boundaries():
    """mod_one returns values in [0, 1) for exact rationals and boundary floats."""
    assert mod_one(0) == 0
    assert mod_one(1) == 0
    assert mod_one(-1) == 0
    assert mod_one(QQ(9) + QQ(3) / 4) == QQ(3) / 4
    assert mod_one(-QQ(9) + QQ(3) / 4) == QQ(3) / 4
    assert mod_one(-QQ(3) / 4) == QQ(1) / 4

    tiny_neg = mod_one(-1e-17)
    assert 0 <= tiny_neg < 1


def test_alexander_polynomial_torus_knot_properties():
    """Torus-knot Alexander polynomials are symmetric, monic, and exact in ZZ[t]."""
    for p, q in ((2, 3), (2, 5), (3, 4), (3, 5)):
        poly_pq = alexander_polynomial_torus_knot(p, q)
        poly_qp = alexander_polynomial_torus_knot(q, p)
        assert poly_pq.base_ring() is ZZ
        assert poly_pq == poly_qp
        assert poly_pq(0) == 1
        assert poly_pq(1) == 1
        assert poly_pq.degree() == (p - 1) * (q - 1)
        assert poly_pq.leading_coefficient() == 1
        assert poly_pq.list() == list(reversed(poly_pq.list()))

    assert alexander_polynomial_torus_knot(1, 5) == 1


@pytest.mark.parametrize("p, q, exc", [
    (2, 4, ValueError),
    (0, 3, ValueError),
    (-2, 3, ValueError),
    (True, 3, TypeError),
    (2.5, 3, TypeError),
])
def test_alexander_polynomial_torus_knot_rejects_invalid_inputs(p, q, exc):
    """Non-coprime, non-positive, or non-integer parameters raise cleanly."""
    with pytest.raises(exc):
        alexander_polynomial_torus_knot(p, q)


def test_alexander_polynomial_iterated_knot_empty_and_degree():
    """Empty cable sequence gives 1; iterated cables satisfy the degree formula."""
    assert alexander_polynomial_iterated_knot([]) == 1

    poly = alexander_polynomial_iterated_knot([(2, 3), (2, 5), (3, 4)])
    assert poly.base_ring() is ZZ
    assert poly(0) == 1
    assert poly(1) == 1
    # deg(Delta_{T(2,3)}) = 2; cabled by (2,5): 2*2 + 4 = 8; cabled by (3,4): 3*8 + 6 = 30.
    assert poly.degree() == 30
