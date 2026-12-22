"""Exact cabling, phase and normalization checks for twisted exterior torsion.

References are to notes/ga-torsion.tex. Proposition 1 gives the pattern
Fox quotient and Proposition 2 pairs each companion character with a
closed meridian cycle. The matrix and resultant tests check these
substitutions without using the recursive formula for the expected value.
"""

import pytest
from sage.all import (
    QQ, ZZ, CyclotomicField, PolynomialRing, diagonal_matrix, identity_matrix,
    matrix, prod,
)

from gaknot import (
    BranchedCoverHomology,
    Character,
    GeneralizedAlgebraicKnot,
    ckp_torus_knot_data,
    twisted_alexander_iterated_torus_knot,
    zero_surgery_twisted_alexander_iterated_torus_knot,
)


def _character(pairs, n, layers):
    knot = GeneralizedAlgebraicKnot.iterated_torus_knot(pairs)
    return knot, Character(BranchedCoverHomology(knot, n), [layers])


@pytest.mark.parametrize(
    "inner,p,q,n,values",
    [
        ([(2, 3)], 2, 5, 2, [QQ(1)/5]),
        ([(3, 5), (2, 3)], 4, 3, 2, [QQ(1)/3]),
        ([(2, 3)], 12, 5, 6, [QQ(1)/5, QQ(2)/5, 0, 0, 0]),
        ([(2, 5)], 9, 4, 3, [QQ(1)/4, 0]),
    ],
)
def test_divisible_cable_is_ckp_times_shifted_classical_factors(inner, p, q, n, values):
    """Check Proposition 2 when each companion block has dimension one.

    The factor det(Y-I) cancels the companion denominators, leaving
    one classical Alexander factor per diagonal entry of Y.
    """
    knot, chi = _character(inner + [(p, q)], n, [values] + [[] for _ in inner])
    pattern, restriction = _character([(p, q)], n, [values])
    data = ckp_torus_knot_data(pattern, restriction)
    delta = GeneralizedAlgebraicKnot.iterated_torus_knot(inner).alexander_polynomial()
    factors = prod(delta(u) for u in data.c2_image.diagonal())
    assert chi.twisted_alexander_polynomial() == data.exterior_twisted_alexander * factors
    assert zero_surgery_twisted_alexander_iterated_torus_knot(knot, chi) == (
        data.zero_surgery_twisted_alexander * factors
    )


def test_four_cover_pairs_the_full_meridian_cycles_with_their_own_characters():
    """Distinguish the ordered substitutions in Proposition 2 by swapping children."""
    # For T(2,5) the phase sequence is (-1,1,-1,1)/5. The two
    # meridian blocks have products zeta^(-2)*t and zeta^2*t.
    pairs = [(2, 3), (2, 5)]
    knot, chi = _character(pairs, 4, [[QQ(1)/5], [QQ(1)/3, 0]])
    _, swapped = _character(pairs, 4, [[QQ(1)/5], [0, QQ(1)/3]])
    result = twisted_alexander_iterated_torus_knot(knot, chi)
    t = result.parent().gen()
    z = CyclotomicField(15).gen() ** 3
    u, v = z**(-2) * t, z**2 * t
    # The first trefoil character is nonzero and the second trivial.
    assert result == (1 - t**5) * (1 - u) * (1 - v**3) / (v - 1)**2
    assert result.denominator() == 1
    assert result != swapped.twisted_alexander_polynomial()


def test_four_cover_direct_fox_minor_of_the_cable_group():
    """Verify Proposition 2 independently with the unsplit cable presentation."""
    # Present the cable by X^2=Y^3 and Z^2=lambda_K^2 M^5 where M=X Y^-1
    # and lambda_K=X^2 M^-6. Deleting the Y column leaves a triangular
    # Fox minor with diagonal blocks I+X and I+Z. Work on all four
    # sheets, without splitting the determinant into cycle factors.
    _, chi = _character(
        [(2, 3), (2, 5)], 4, [[QQ(1)/5], [QQ(1)/3, 0]]
    )
    result = chi.twisted_alexander_polynomial()
    F = result.parent()
    t = F.gen()
    z = CyclotomicField(15).gen()
    A = matrix(F, [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [t, 0, 0, 0]])
    M = A**2 * diagonal_matrix(F, [z**(-3), z**3, z**(-3), z**3])
    Z = A * M**2
    Y = M**2 * diagonal_matrix(F, [z**(-5), 1, z**5, 1])
    X = M * Y
    assert X**2 == Y**3 == M**6
    assert Z**2 == M**5
    I = identity_matrix(F, 4)
    assert result == (I + Z).det() * (I + X).det() / (Y - I).det()


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 12])
def test_trivial_character_agrees_with_cyclic_resultant(n):
    """Cross-check recursive gluing against the zero-character norm in Section 1."""
    # The determinant of the ordinary Alexander polynomial evaluated
    # at the cyclic shift is the product over all n-th roots of t.
    pairs = [(2, 3), (3, 4), (2, 5)]
    knot = GeneralizedAlgebraicKnot.iterated_torus_knot(pairs)
    homology = BranchedCoverHomology(knot, n)
    layers = [
        [0] * (len(layer["base_factors"]) * layer["multiplicity"])
        for layer in homology[0]["layers"]
    ]
    chi = Character(homology, [layers])
    result = chi.twisted_alexander_polynomial()
    t = result.parent().gen()
    x = PolynomialRing(result.parent(), "x").gen()
    norm = (x**n - t).resultant(knot.alexander_polynomial()(x))
    assert result == (-1)**n * norm / (1 - t)


def test_two_successive_splittings_preserve_the_innermost_copy_order():
    """Track one nonzero innermost character through two uses of Proposition 2."""
    # The outer split produces two four-fold covers. At the next split
    # each yields two trefoil double covers. Only copy (1,0) is nonzero.
    pairs = [(2, 3), (2, 5), (2, 7)]
    _, chi = _character(pairs, 8, [
        [QQ(1)/7], [0, QQ(1)/5], [0, 0, QQ(1)/3, 0],
    ])
    result = chi.twisted_alexander_polynomial()
    t = result.parent().gen()
    z = CyclotomicField(105).gen()
    a, b = z**(-15*4) * t, z**(15*4) * t
    u, v = z**(-21*2) * b, z**(21*2) * b
    def trivial(x):
        return (1 - x**3) / (x - 1)**2

    first = (1 - a**5) * trivial(a)**2
    second = (1 - b**5) * (1 - u) * trivial(v)
    assert result == (1 - t**7) * first * second


@pytest.mark.parametrize("p,q,n,outer", [
    (3, 5, 5, [0, 0, QQ(1)/3, QQ(1)/3]),
    (4, 3, 6, [0, 0, 0, QQ(1)/2]),  # two free Smith factors
    (5, 6, 3, [0, QQ(1)/5]),
])
def test_general_pattern_matches_matrix_fox_sum_with_trivial_companion(p, q, n, outer):
    """Test the cycle weights in Propositions 1 and 2 beyond divisor covers."""
    # For a trivial companion character the companion correction is
    # det(Delta_K(Y)). Rebuild X and Y from the group presentation, without
    # using the cycle-counting formulas in the implementation.
    knot = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (p, q)])
    homology = BranchedCoverHomology(knot, n)
    inner = [0] * (len(homology.all_invariant_factors) - len(outer))
    chi = Character(homology, [[outer, inner]])
    result = chi.twisted_alexander_polynomial()
    F = result.parent()
    t = F.gen()
    z = F.base_ring().gen()
    phases = chi.outer_torus_pattern_phase_orbit().phase_arguments
    A = matrix(F, n)
    for i in range(n - 1):
        A[i, i+1] = 1
    A[n-1, 0] = t
    I = identity_matrix(F, n)
    Y = A**p * diagonal_matrix(F, [z**ZZ(z.multiplicative_order()*v) for v in phases])
    k = ZZ(q).inverse_mod(p)
    length = (q*k - 1) // p
    X = (A * Y**length)**q * Y**(-q*length)
    assert X**p == Y**q
    assert X**k * Y**(-length) == A
    fox = sum((X**i for i in range(p)), 0 * I)
    assert result == fox.det() * (I - Y + Y**2).det() / (Y - I).det()


def test_single_layer_delegates_and_mismatched_character_is_rejected():
    """Preserve the exact CKP representative and reject a different cable domain."""
    pattern, chi = _character([(2, 5)], 2, [[QQ(1)/5]])
    assert twisted_alexander_iterated_torus_knot(pattern, chi) == (
        ckp_torus_knot_data(pattern, chi).exterior_twisted_alexander
    )
    cable = pattern.cable(2, 5)
    with pytest.raises(ValueError, match="supplied knot"):
        twisted_alexander_iterated_torus_knot(cable, chi)
