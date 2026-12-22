"""Square certificates for zero-surgery orders (plan Step 1).

The examples come from notes/ga-twisted-sliceness.tex: the odd-part
algorithm of Section 5 and the T(2,9) and T(3,4) checks of Section 7.
"""

from itertools import product as cartesian

import pytest
from sage.all import QQ, ZZ, CyclotomicField, GF, PolynomialRing, cyclotomic_polynomial, prod

from gaknot import (
    SquareCertificate,
    odd_part,
    odd_part_and_root,
    square_certificate,
)


# ----------------------------------------------------------------------
# Step 1: odd parts and certificates
# ----------------------------------------------------------------------

def test_phi9_is_not_a_square():
    """Section 7: the order-three character on T(2,9) has order Phi_9."""
    R = PolynomialRing(QQ, "t")
    cert = square_certificate(R(cyclotomic_polynomial(9)))
    assert cert.odd_part == R(cyclotomic_polynomial(9))
    assert cert.square_root == 1 and not cert.is_square
    assert cert.verify()


def test_t34_order_and_its_double():
    """Section 7: (1-t^2)(1+it)^2 has odd part t^2-1; (1+t^2)^2 is a square."""
    K = CyclotomicField(4)
    i = K.gen()
    R = PolynomialRing(K, "t")
    t = R.gen()
    odd, root = odd_part_and_root((1 - t**2) * (1 + i * t) ** 2)
    assert odd == t**2 - 1 and root == t - i
    cert = square_certificate((1 + t**2) ** 2)
    assert cert.is_square and cert.square_root == t**2 + 1
    assert cert.verify()


def test_constants_normalize_to_one():
    R = PolynomialRing(QQ, "t")
    for constant in (R(1), R(-3)):
        cert = square_certificate(constant)
        assert cert.order == 1 and cert.odd_part == 1 and cert.square_root == 1
        assert cert.is_square and cert.verify()


def test_integer_coefficients_move_to_rationals():
    t = PolynomialRing(ZZ, "t").gen()
    cert = square_certificate(2 * (t - 1) ** 3 * (t + 1) ** 2)
    assert cert.field == QQ
    assert cert.odd_part == cert.order.parent()(t - 1)
    assert cert.verify()


def test_odd_part_matches_squarefree_decomposition():
    """Toggle every exponent pattern of four cyclotomic factors up to five."""
    K = CyclotomicField(12)
    R = PolynomialRing(K, "t")
    t, z = R.gen(), K.gen()
    factors = [t - 1, t + 1, t - z**3, t**2 - t + 1]
    for exponents in cartesian(range(6), repeat=len(factors)):
        P = prod(f**e for f, e in zip(factors, exponents))
        cert = square_certificate(P)
        expected = prod(
            (f for f, e in P.squarefree_decomposition() if e % 2), R.one()
        ).monic()
        assert cert.odd_part == expected
        assert cert.verify()


def test_verify_rejects_tampered_certificates():
    R = PolynomialRing(QQ, "t")
    t = R.gen()
    good = square_certificate((t - 1) ** 3)
    with pytest.raises(ValueError, match="identity"):
        SquareCertificate(good.order, good.odd_part, t + 1).verify()
    with pytest.raises(ValueError, match="square-free"):
        SquareCertificate((t - 1) ** 2, (t - 1) ** 2, R.one()).verify()
    with pytest.raises(ValueError, match="monic"):
        SquareCertificate(2 * (t - 1), t - 1, R.one()).verify()


def test_polynomial_validation():
    R = PolynomialRing(QQ, "t")
    with pytest.raises(ValueError, match="zero polynomial"):
        odd_part(R.zero())
    with pytest.raises(TypeError, match="univariate polynomial"):
        odd_part(QQ(3))
    with pytest.raises(TypeError, match="univariate polynomial"):
        odd_part(1 / R.gen())
    with pytest.raises(TypeError, match="univariate polynomial"):
        odd_part(PolynomialRing(QQ, "x,y").gen())
    with pytest.raises(ValueError, match="characteristic zero"):
        odd_part(PolynomialRing(GF(5), "t").gen() + 1)
