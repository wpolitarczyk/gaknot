"""Independent Fox calculations for signed sums of marked T(3,4) braids.

Use a shared meridian, the inverse disk automorphism for negative signs,
and a single longitude relation for the filled manifold. No CKP matrices
or component torsions are used to construct the expected values.
"""

import pytest
from sage.all import (
    QQ, CyclotomicField, PolynomialRing, block_matrix, diagonal_matrix,
    identity_matrix, matrix, zero_matrix,
)

from gaknot import (
    BranchedCoverHomology, Character, GeneralizedAlgebraicKnot,
    twisted_alexander_h1_order, zero_surgery_twisted_alexander,
)


FIELD = CyclotomicField(4)
R = PolynomialRing(FIELD, "t")
F = R.fraction_field()
T = F.gen()
I = identity_matrix(F, 3)
M = matrix(F, [[0, 1, 0], [0, 0, 1], [T, 0, 0]])


# Each word carries its image and the block row of all evaluated Fox derivatives.
def _multiply(left, right):
    x, dx = left
    y, dy = right
    return x * y, dx + x * dy


def _inverse(word):
    x, dx = word
    inv = x.inverse()
    return inv, -inv * dx


def _power(word, exponent):
    result = (I, 0 * word[1])
    for _ in range(exponent):
        result = _multiply(result, word)
    return result


def _conjugate(x, y):
    return _multiply(_multiply(x, y), _inverse(x))


def _braid_step(words, sign):
    """Apply the disk automorphism for one third of a full twist, or its inverse.

    The positive action sends (x,y,w) to (xyx^-1,xwx^-1,x).
    Both actions preserve the boundary word xyw. Four iterations close
    the three-strand braid for T(3,4) or its marked inverse.
    """
    x, y, w = words
    if sign == 1:
        return _conjugate(x, y), _conjugate(x, w), x
    return w, _conjugate(_inverse(w), x), _conjugate(_inverse(w), y)


def _differentials(description):
    """Build the exterior and surgery Fox matrices with one shared meridian M.

    Write Z=xyw for the axis and x=M. The cube of the positive braid
    action conjugates by Z, so the first closure relation after four
    steps reads M=(ZM)y(ZM)^-1. Solve for y and set w=(My)^-1 Z.
    The inverse braid fixes the same disk generators at closure.

    In the torus presentation X=MZ and X^3=Z^4 is the central fiber.
    Removing its linking number 12 gives the preferred longitude.
    Reflection inverts this longitude while preserving M. The signed
    product of longitudes is the single zero-surgery relation.
    """
    # The first block column is the common meridian. Each braid adds two.
    size = 1 + 2 * len(description)
    basis = identity_matrix(F, 3 * size)
    boundary = M - I
    rows = []
    filling = zero_matrix(F, 3, 3 * size)
    for j, (sign, a) in enumerate(description):
        # Smith coordinates (a/4,a/4) have deck entries a*(2,1,1) modulo 4.
        z = FIELD.gen() ** a
        axis = T * diagonal_matrix(F, [z**2, z, z])
        y = (axis * M).inverse() * M * (axis * M)
        w = (M * y).inverse() * axis
        boundary = boundary.stack(y - I).stack(w - I)
        generators = tuple(
            (image, basis[3*i:3*i+3, :])
            for i, image in zip((0, 2*j+1, 2*j+2), (M, y, w))
        )
        words = generators
        for _ in range(4):
            words = _braid_step(words, sign)
        # The third closure relation follows from invariance of the axis.
        for index, (word, generator) in enumerate(zip(words, generators)):
            image, derivative = _multiply(word, _inverse(generator))
            assert image == I
            if index < 2:
                rows.append(derivative)

        # The preferred longitude is (x * axis)^3 x^(-12). Its image is
        # identity, so the derivative of the product is the signed sum.
        x, b, c = generators
        axis_word = _multiply(_multiply(x, b), c)
        longitude = _multiply(_power(_multiply(x, axis_word), 3), _power(_inverse(x), 12))
        assert longitude[0] == I
        filling += sign * longitude[1]

    exterior = block_matrix([[row] for row in rows])
    closed = exterior.stack(filling)
    assert (closed * boundary).is_zero()
    return exterior, closed


def _normalize(value):
    """Remove Laurent units from a nonzero rational function."""
    def normalize_poly(poly):
        return (poly // R.gen()**poly.valuation()).monic()

    return F(normalize_poly(value.numerator())) / normalize_poly(value.denominator())


def _h1_order(differential, rank, bound):
    """Compute local Smith valuations using ranks over the fourth cyclotomic field.

    A maximal minor of the exterior also bounds the filled determinantal gcd.
    At a root of multiplicity m in that minor, reduce modulo (t-root)^m.
    The rank defect is the sum of Smith valuations truncated at m, which
    loses nothing since their sum is at most m.
    """
    shift = max(entry.denominator().degree() for entry in differential.list())
    polynomial = (T**shift * differential).change_ring(R)
    zero = zero_matrix(FIELD, polynomial.nrows(), polynomial.ncols())
    result = R.one()
    covered = 0
    for j in range(4):
        root = FIELD.gen()**j
        factor = R.gen() - root
        m = bound.valuation(factor)
        if not m:
            continue
        covered += m
        shifted = polynomial.apply_map(lambda f: f(R.gen() + root))
        coeff = [shifted.apply_map(lambda f: f[k], R=FIELD) for k in range(m)]
        truncated = block_matrix([
            [coeff[i-k] if i >= k else zero for k in range(m)] for i in range(m)
        ])
        result *= factor**(rank*m - truncated.rank())
    assert covered == bound.degree()
    return result


@pytest.mark.parametrize("description", [
    ((-1, 0),), ((-1, 1),), ((-1, 2),), ((-1, -1),),
    ((1, 1), (-1, 1)), ((1, 1), (-1, -1)), ((1, 1), (-1, 0)),
    ((1, 0), (-1, 0)), ((1, 1), (-1, 2)), ((-1, 1), (1, -1), (-1, 0)),
])
def test_marked_braid_closure_and_filling(description):
    """Compare both public torsions and both orders with a single braid presentation.

    Each pair gives the orientation sign and the character multiplier a.
    The common meridian column contributes one denominator. Appending
    the signed longitude row tests the filled order independently of
    dividing the exterior quotient by a second meridian determinant.
    """
    knot = GeneralizedAlgebraicKnot([(sign, [(3, 4)]) for sign, _ in description])
    values = [[[QQ(a)/4]*2] for _, a in description]
    chi = Character(BranchedCoverHomology(knot, 3), values)
    exterior, closed = _differentials(description)
    minor = exterior[:, 3:].det()
    meridian = (M - I).det()
    assert _normalize(minor / meridian) == _normalize(chi.twisted_alexander_polynomial())
    assert _normalize(minor / meridian**2) == _normalize(zero_surgery_twisted_alexander(knot, chi))

    # H_1 is the torsion of coker(d_2), since im(d_1) is free.
    bound = R(_normalize(minor))
    rank = exterior.nrows()
    for filled, differential in [(False, exterior), (True, closed)]:
        expected = _h1_order(differential, rank, bound)
        assert twisted_alexander_h1_order(knot, chi, zero_surgery=filled) == expected
