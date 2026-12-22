"""Square certificates and cached zero-surgery orders (plan Steps 1-2).

The examples come from notes/ga-twisted-sliceness.tex: the odd-part
algorithm of Section 5, the T(2,9) and T(3,4) checks of Section 7, the
ribbon control, and the table of odd parts for the Hedden-Kirk-Livingston
knot in Section 8.
"""

from itertools import product as cartesian

import pytest
from sage.all import QQ, ZZ, CyclotomicField, GF, PolynomialRing, cyclotomic_polynomial, prod

from gaknot import (
    BranchedCoverHomology,
    Character,
    GeneralizedAlgebraicKnot as Knot,
    SquareCertificate,
    SurgeryOrderCache,
    odd_part,
    odd_part_and_root,
    square_certificate,
    twisted_alexander_h1_order,
)
from gaknot.invariants.twisted_sliceness import (
    _cyclotomic_order,
    _descend_to_minimal_field,
)


def _character(homology, flat):
    """Nest flat structural values by component, layer and copy."""
    nested, position = [], 0
    for component in homology.decomposition:
        layers = []
        for layer in component["layers"]:
            width = layer["multiplicity"] * len(layer["base_factors"])
            layers.append(list(flat[position:position + width]))
            position += width
        nested.append(layers)
    assert position == len(flat)
    return Character(homology, nested)


def _cyclotomic(parent, *indices):
    """Return prod Phi_j in the given polynomial ring."""
    return prod((parent(cyclotomic_polynomial(j)) for j in indices), parent.one())


def _same_field(first, second):
    """Coerce two polynomials over nested cyclotomic fields into the larger one."""
    big = max(first.base_ring(), second.base_ring(), key=lambda field: field.degree())
    return first.change_ring(big), second.change_ring(big)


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


# ----------------------------------------------------------------------
# Step 2: cached odd parts of zero-surgery orders
# ----------------------------------------------------------------------

def _hkl():
    """J = C_13 # T(2,15) # -C_15 # -T(2,13), with C_l the (2,l)-cable of the trefoil."""
    cable = lambda l: Knot.iterated_torus_knot([(2, 3), (2, l)])
    return cable(13) + Knot.torus_knot(2, 15) + (-cable(15)) + (-Knot.torus_knot(2, 13))


@pytest.mark.parametrize(
    "line, expected",
    [((1, 0), (3,)), ((0, 1), (3, 6)), ((1, 1), (6,)), ((1, -1), (6,))],
)
def test_hkl_odd_parts_match_the_note_table(line, expected):
    """Section 8: the four order-three character lines on the middle summands."""
    knot = _hkl()
    homology = BranchedCoverHomology(knot, 2)
    assert list(homology.all_invariant_factors) == [13, 15, 15, 13]
    a, b = line
    chi = _character(homology, [0, QQ(a) / 3, QQ(b) / 3, 0])
    cache = SurgeryOrderCache(2)
    combined = cache.odd_part(chi)
    assert combined == _cyclotomic(combined.parent(), *expected)
    assert not cache.passes_square_test(chi)
    full = cache.full_certificate(chi)
    assert full.verify()
    assert _same_field(full.odd_part, combined)[0] == _same_field(full.odd_part, combined)[1]


def test_descent_finds_the_smallest_cyclotomic_field():
    """Component orders move to the least Q(zeta_d) holding their coefficients."""
    K = CyclotomicField(15)
    z = K.gen()
    t = PolynomialRing(K, "t").gen()
    L = CyclotomicField(12)
    s = PolynomialRing(L, "s").gen()
    cases = [
        (t**2 + (z**3 + z**12) * t + 1, 5),   # zeta_15^3 = zeta_5
        (t**2 - (z**5 + z**10), 1),           # z^5 + z^10 = -1
        (t + z**5, 3),
        (t - z, 15),
        (s - L.gen() ** 2, 3),                # zeta_6 lies in Q(zeta_3)
    ]
    for P, expected in cases:
        Q = _descend_to_minimal_field(P)
        assert _cyclotomic_order(Q.base_ring()) == expected
        assert Q.change_ring(P.base_ring()) == P


def test_hkl_order_thirteen_line_is_combined_over_its_own_field():
    """Torus shortcuts work over the knot's own Q(zeta_m), even for trivial
    restrictions. Without descent the order-13 lines of J are combined over
    Q(zeta_195), where PARI's gcd exhausts its stack."""
    homology = BranchedCoverHomology(_hkl(), 2)
    chi = _character(homology, [QQ(1) / 13, 0, 0, 0])
    cache = SurgeryOrderCache(2)
    for component in chi.iter_component_characters():
        assert cache.component_certificate(component).field.degree() in (1, 12)
    combined = cache.odd_part(chi)
    assert _cyclotomic_order(combined.base_ring()) == 13
    assert not cache.passes_square_test(chi)
    full = cache.full_certificate(chi)
    assert full.verify()
    assert _same_field(full.odd_part, combined)[0] == _same_field(full.odd_part, combined)[1]


def test_combined_odd_part_matches_full_order():
    """Repeated summands, inverse cable pairs and mixed fields."""
    trefoil = Knot.torus_knot(2, 3)
    cable = Knot.iterated_torus_knot([(2, 3), (2, 5)])
    cases = [
        (trefoil + (-Knot.torus_knot(2, 5)) + trefoil, 2,
         [[[QQ(1) / 3]], [[QQ(1) / 5]], [[0]]]),
        (cable + (-cable), 4, [[[QQ(1) / 5], [QQ(1) / 3, 0]]] * 2),
        (Knot.torus_knot(3, 4) + Knot.torus_knot(2, 3), 3,
         [[[QQ(1) / 4, QQ(1) / 4]], [[QQ(1) / 2, 0]]]),
    ]
    for knot, n, values in cases:
        chi = Character(BranchedCoverHomology(knot, n), values)
        cache = SurgeryOrderCache(n)
        combined = cache.odd_part(chi)
        full = odd_part(twisted_alexander_h1_order(knot, chi, zero_surgery=True))
        first, second = _same_field(full, combined)
        assert first == second


def test_zero_restrictions_still_contribute():
    """Ribbon control: T(2,5) # -T(2,5) with an order-five character on one side.

    The surgery order is P_5(w) P_5(1). These differ by the simple roots
    w^(+1) and w^(-1), so the order fails the square test although the knot
    is ribbon. The diagonal character (chi, -chi) passes.
    """
    knot = Knot.torus_knot(2, 5) + (-Knot.torus_knot(2, 5))
    homology = BranchedCoverHomology(knot, 2)
    cache = SurgeryOrderCache(2)
    one_sided = _character(homology, [QQ(1) / 5, 0])
    odd = cache.odd_part(one_sided)
    w = odd.base_ring().gen() ** (odd.base_ring().gen().multiplicative_order() // 5)
    t = odd.parent().gen()
    assert odd == (t - w) * (t - w**-1)
    assert cache.passes_square_test(_character(homology, [QQ(1) / 5, QQ(4) / 5]))


def test_cache_ignores_summand_sign_and_reuses_restrictions():
    trefoil = Knot.torus_knot(2, 3)
    knot = trefoil + (-trefoil) + trefoil
    homology = BranchedCoverHomology(knot, 2)
    cache = SurgeryOrderCache(2)
    cache.odd_part(_character(homology, [QQ(1) / 3, QQ(1) / 3, QQ(1) / 3]))
    assert len(cache) == 1
    cache.odd_part(_character(homology, [QQ(1) / 3, 0, QQ(2) / 3]))
    assert len(cache) == 3


def test_t29_order_three_character_fails():
    """Section 7: degree two, value 1/3 on a generator of Z/9."""
    knot = Knot.torus_knot(2, 9)
    chi = _character(BranchedCoverHomology(knot, 2), [QQ(1) / 3])
    odd = SurgeryOrderCache(2).odd_part(chi)
    assert odd == odd.parent()(cyclotomic_polynomial(9))


def test_cache_validation():
    cache = SurgeryOrderCache(2)
    knot = Knot.torus_knot(2, 3)
    chi3 = Character(BranchedCoverHomology(knot, 3), [[[0, 0]]])
    with pytest.raises(TypeError, match="Character"):
        cache.odd_part("chi")
    with pytest.raises(ValueError, match="degree 3"):
        cache.odd_part(chi3)
    two = knot + knot
    chi = Character(BranchedCoverHomology(two, 2), [[[0]], [[0]]])
    with pytest.raises(ValueError, match="single connected-sum component"):
        cache.component_certificate(chi)
    with pytest.raises(ValueError, match="at least two"):
        SurgeryOrderCache(1)
    with pytest.raises(TypeError, match="integer"):
        SurgeryOrderCache(True)
