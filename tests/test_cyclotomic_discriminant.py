#!/usr/bin/env sage -python

r"""Tests for cyclotomic support, relative inertness, valuations, and discriminants.

These tests verify the arithmetic building blocks in
:mod:`gaknot.invariants.cyclotomic_discriminant` against independent
polynomial factorizations, prime-ideal factorizations in cyclotomic fields,
and explicit Seifert-matrix eigencomponents.
"""

import pytest
from sage.all import (
    CyclotomicField,
    Integer,
    PolynomialRing,
    QQ,
    RR,
    ZZ,
    cyclotomic_polynomial,
    prod,
)

from gaknot import (
    cyclotomic_discriminant_representative,
    cyclotomic_hermitian_scalar,
    cyclotomic_prime_power_valuation_term,
    cyclotomic_scalar_valuation,
    cyclotomic_support,
    cyclotomic_valuation_parity,
    cyclotomic_valuation_sum,
    is_relative_inert_prime,
    relative_prime_decomposition,
    seifert_matrix_primary_check,
)
from gaknot.invariants.cyclotomic_discriminant import (
    CyclotomicDiscriminantRepresentative,
    RelativePrimeDecomposition,
    cabled_torus_seifert_matrix,
    collect_coordinate_mapping,
    cyclotomic_field_cached,
    generator_prime_divisors,
    is_totally_positive_in_real_subfield,
    normalize_cabling_generator,
)
from gaknot.utils.utility import alexander_polynomial_torus_knot


R30_TERMS = (
    (1, (1, 2, 3)),
    (1, (1, 2, 5)),
    (1, (1, 3, 5)),
    (-1, (1, 5, 6)),
    (1, (5, 2, 3)),
)

PSI2_R30_TERMS = (
    (1, (2, 2, 3)),
    (1, (2, 2, 5)),
    (1, (2, 3, 5)),
    (-1, (2, 5, 6)),
    (1, (10, 2, 3)),
)

B180_1_TERMS = (
    (-1, (1, 3, 10)),
    (1, (1, 3, 20)),
    (1, (1, 5, 6)),
    (-1, (1, 5, 12)),
    (1, (2, 2, 3)),
    (1, (2, 2, 5)),
    (1, (2, 3, 5)),
    (-1, (2, 3, 10)),
    (1, (3, 2, 3)),
    (-1, (3, 2, 5)),
    (-1, (3, 3, 4)),
    (-1, (3, 3, 10)),
    (1, (3, 3, 20)),
    (1, (3, 4, 5)),
    (1, (3, 5, 6)),
    (-1, (3, 5, 12)),
    (1, (5, 2, 3)),
    (-1, (5, 3, 4)),
    (1, (6, 2, 3)),
    (1, (6, 2, 5)),
    (1, (6, 3, 5)),
    (-1, (6, 3, 10)),
    (-1, (9, 2, 5)),
    (1, (9, 4, 5)),
)

B240_TERMS = (
    (-2, (1, 2, 3)),
    (-2, (1, 2, 5)),
    (-2, (1, 3, 5)),
    (1, (1, 4, 15)),
    (2, (1, 5, 6)),
    (-1, (1, 5, 12)),
    (-1, (2, 2, 3)),
    (-1, (2, 2, 5)),
    (-1, (2, 2, 15)),
    (-1, (2, 3, 5)),
    (1, (2, 4, 15)),
    (2, (2, 5, 6)),
    (-1, (2, 5, 12)),
    (1, (4, 2, 3)),
    (-1, (4, 2, 5)),
    (-1, (4, 3, 10)),
    (1, (4, 5, 6)),
    (-1, (5, 3, 4)),
    (1, (8, 2, 15)),
    (2, (8, 3, 5)),
    (-1, (8, 3, 10)),
    (-1, (8, 5, 6)),
    (-1, (10, 3, 4)),
    (1, (16, 3, 5)),
)


# ---------------------------------------------------------------------------
# Cyclotomic support vs. exact polynomial factorization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "M, p, q",
    [
        (1, 2, 3),
        (5, 2, 3),
        (2, 2, 3),
        (10, 2, 3),
        (1, 2, 5),
        (1, 3, 5),
        (1, 5, 6),
        (2, 5, 6),
        (3, 3, 4),
        (1, 3, 10),
        (1, 2, 9),
        (1, 3, 8),
        (1, 4, 9),
    ],
)
def test_cyclotomic_support_matches_substituted_alexander_factorization(
    M,
    p,
    q,
):
    r"""Verify :math:`\Delta_{T(p,q)}(t^M) = \prod_{d\in\mathcal S_{M,p,q}} \Phi_d(t)`."""
    support = cyclotomic_support(M, p, q)
    assert all(d >= 3 for d in support)
    assert cyclotomic_support(M, q, p) == support

    R = PolynomialRing(ZZ, "t")
    t = R.gen()
    substituted = alexander_polynomial_torus_knot(p, q)(t ** M)
    product_cyclotomic = prod(
        (R(cyclotomic_polynomial(d)) for d in support),
        R.one(),
    )
    assert substituted == product_cyclotomic


def test_distinct_cyclotomic_indices_with_isomorphic_fields_stay_separate():
    r"""Keep ``d=15`` and ``d=30`` distinct as separate primary components."""
    assert cyclotomic_support(1, 3, 5) == (15,)
    assert cyclotomic_support(1, 5, 6) == (10, 15, 30)


# ---------------------------------------------------------------------------
# Relative CM prime decomposition and inertness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "d, ell, expected_behavior, expected_ramifies_over_q",
    [
        # For d = 2 mod 4 (such as 6, 10, 14, 18, 30) and ell = 2, v_2(d) = 1
        # so phi(2^1) = 1 and 2 does NOT ramify in Q(zeta_d)/Q.
        (6, 2, "inert", False),
        (6, 3, "ramified", True),
        (6, 5, "inert", False),
        (6, 7, "split", False),
        (10, 2, "inert", False),
        (14, 2, "split", False),
        (18, 2, "inert", False),
        # (12, 2) and (12, 3) both ramify over Q (phi(4)=2>1, phi(3)=2>1) while
        # remaining relative unramified inert in Q(zeta_12)/Q(zeta_12)^+; 5 has
        # order 2 mod 12 with 5^1 != -1 mod 12, so (12, 5) splits.
        (12, 2, "inert", True),
        (12, 3, "inert", True),
        (12, 5, "split", False),
        # (15, 2): order of 2 mod 15 is 4 (even), but 2^2 = 4 != -1 mod 15.
        (15, 2, "split", False),
        (15, 3, "inert", True),
        (15, 5, "inert", True),
        # (20, 3): order of 3 mod 20 is 4 (even), but 3^2 = 9 != -1 mod 20.
        (20, 2, "inert", True),
        (20, 3, "split", False),
        (20, 5, "split", True),
        # d=30 and d=60 behavior at 2, 3, 5 (for d=30, v_2(30)=1 so 2 is unramified over Q).
        (30, 2, "split", False),
        (30, 3, "inert", True),
        (30, 5, "inert", True),
        (60, 2, "split", True),
        (60, 3, "split", True),
        (60, 5, "split", True),
        # Prime powers and 2*prime powers where m_ell <= threshold: ramified in CM.
        (4, 2, "ramified", True),
        (8, 2, "ramified", True),
        (9, 3, "ramified", True),
        (10, 5, "ramified", True),
        (18, 3, "ramified", True),
    ],
)
def test_relative_prime_decomposition_cases(
    d,
    ell,
    expected_behavior,
    expected_ramifies_over_q,
):
    """Distinguish Q-ramification, CM-ramification, and noncyclic even order."""
    decomp = relative_prime_decomposition(d, ell)
    assert decomp.behavior == expected_behavior
    assert decomp.is_inert is (expected_behavior == "inert")
    assert decomp.is_split is (expected_behavior == "split")
    assert decomp.is_ramified_in_cm is (expected_behavior == "ramified")
    assert decomp.ramifies_over_rationals is expected_ramifies_over_q
    assert is_relative_inert_prime(d, ell) is (expected_behavior == "inert")


def test_ramifies_over_rationals_matches_number_field_discriminant():
    r"""Verify ``ramifies_over_rationals`` against ``CyclotomicField(d).discriminant()``.

    In particular, for ``d == 2 (mod 4)`` (including ``d = 6, 10, 14, 18, 30``),
    ``Q(zeta_d) = Q(zeta_{d/2})`` has odd discriminant and ``ell = 2`` is
    unramified over ``Q`` because ``phi(2^1) = 1``.
    """
    for d in range(3, 41):
        disc = CyclotomicField(d).discriminant()
        for ell in (2, 3, 5, 7):
            decomp = relative_prime_decomposition(d, ell)
            expected = bool(disc % ell == 0)
            assert decomp.ramifies_over_rationals is expected, (
                f"Mismatch at (d={d}, ell={ell}): "
                f"got {decomp.ramifies_over_rationals}, expected {expected}"
            )


def test_even_multiplicative_order_without_minus_one_is_not_inert():
    """Confirm that even order in (Z/mZ)^* is insufficient when 2^2 != -1."""
    d15_2 = relative_prime_decomposition(15, 2)
    assert d15_2.multiplicative_order == 4
    assert not d15_2.minus_one_in_decomposition
    assert d15_2.is_split

    d60_5 = relative_prime_decomposition(60, 5)
    assert d60_5.multiplicative_order == 2
    assert not d60_5.minus_one_in_decomposition
    assert d60_5.is_split


def test_prime_power_valuation_term_handles_composite_prime_powers():
    """Composite prime powers r=4, 8, 9 are prime powers and contribute E_ell(r)."""
    # For d=36, ell=3: a=2, phi(9)=6. At r=9, E_3(9) = 6/6 = 1; at r=6, E_3(6) = 0.
    assert cyclotomic_prime_power_valuation_term(36, 3, 9) == 1
    assert cyclotomic_prime_power_valuation_term(36, 3, 3) == 3
    assert cyclotomic_prime_power_valuation_term(36, 3, 6) == 0


# ---------------------------------------------------------------------------
# Direct prime-ideal valuation checks in Q(zeta_d)
# ---------------------------------------------------------------------------

AUDIT_SAMPLE_TRIPLES = (
    (1, 2, 3),
    (5, 2, 3),
    (2, 2, 3),
    (10, 2, 3),
    (2, 2, 5),
    (2, 3, 5),
    (2, 5, 6),
    (3, 3, 4),
    (1, 3, 10),
)


def test_scalar_valuation_formula_matches_all_66_direct_prime_ideal_valuations():
    r"""Verify Lemma 4.3 against direct prime-ideal factorizations in :math:`\mathbb Q(\zeta_d)`."""
    checked = 0
    for M, p, q in AUDIT_SAMPLE_TRIPLES:
        primes = ZZ(M * p * q).prime_divisors()
        for d in cyclotomic_support(M, p, q):
            F = CyclotomicField(d)
            scalar = cyclotomic_hermitian_scalar(M, p, q, d)
            assert scalar != 0
            assert scalar == scalar.conjugate()
            scalar_ideal = F.ideal(scalar)
            for ell in primes:
                expected = cyclotomic_scalar_valuation(M, p, q, d, ell)
                primes_above = F.primes_above(ell)
                assert len(primes_above) >= 1
                for P in primes_above:
                    actual = Integer(scalar_ideal.valuation(P))
                    assert actual == expected, (M, p, q, d, ell, actual, expected)
                    checked += 1
    assert checked == 66


def test_negative_and_outside_d_valuations_are_preserved():
    """Check primes not dividing d and negative valuations explicitly."""
    # For (5, 2, 3) at d=6, ell=5 does not divide d=6 but divides M*p*q=30.
    assert cyclotomic_scalar_valuation(5, 2, 3, 6, 5) == 1
    # For (1, 5, 6) at d=30, ell=5: scalar valuation is 5, contribution with coeff -1 is -5.
    assert cyclotomic_scalar_valuation(1, 5, 6, 30, 5) == 5
    assert cyclotomic_valuation_sum([(-1, (1, 5, 6))], 30, 5) == -5
    # For R30 at (6, 5), parity is 1.
    assert cyclotomic_valuation_parity(R30_TERMS, 6, 5) == 1


# ---------------------------------------------------------------------------
# Exact discriminant representatives and total positivity
# ---------------------------------------------------------------------------

def test_exact_discriminant_representatives_match_manuscript_values():
    """Reproduce all rational and cyclotomic discriminant values in the manuscript."""
    assert cyclotomic_discriminant_representative(R30_TERMS, 6).representative == 720
    assert (
        cyclotomic_discriminant_representative(R30_TERMS, 10).representative
        == QQ(1) / 3
    )
    assert (
        cyclotomic_discriminant_representative(R30_TERMS, 15).representative
        == QQ(1) / 2
    )

    assert (
        cyclotomic_discriminant_representative(PSI2_R30_TERMS, 12).representative
        == 8640
    )
    assert (
        cyclotomic_discriminant_representative(PSI2_R30_TERMS, 15).representative
        == QQ(1) / 2
    )
    assert (
        cyclotomic_discriminant_representative(PSI2_R30_TERMS, 20).representative
        == QQ(1) / 3
    )
    assert (
        cyclotomic_discriminant_representative(PSI2_R30_TERMS, 30).representative
        == QQ(1) / 2
    )

    for d in (6, 10, 18):
        assert (
            cyclotomic_discriminant_representative(B180_1_TERMS, d).representative
            == 1
        )

    assert (
        cyclotomic_discriminant_representative(B240_TERMS, 6).representative
        == QQ(1) / 144
    )
    assert (
        cyclotomic_discriminant_representative(B240_TERMS, 10).representative
        == 9
    )


def test_discriminants_are_totally_positive_and_match_ideal_valuations():
    """Verify total positivity and exact ideal valuations for R30 and Psi_2(R30)."""
    for d in (6, 10, 15, 30):
        rep = cyclotomic_discriminant_representative(R30_TERMS, d)
        assert rep.is_conjugation_invariant
        assert rep.is_totally_positive()
        for ell in (2, 3, 5):
            expected = cyclotomic_valuation_sum(R30_TERMS, d, ell)
            vals = rep.ideal_valuations_above(ell)
            assert all(v == expected for v in vals)

    # Specifically verify the d=60 component of Psi_2(R30) highlighted in the plan.
    rep_60 = cyclotomic_discriminant_representative(PSI2_R30_TERMS, 60)
    assert rep_60.is_totally_positive()
    assert rep_60.ideal_valuations_above(2) == (2, 2)
    assert rep_60.ideal_valuations_above(3) == (1, 1)
    assert rep_60.ideal_valuations_above(5) == (-1, -1)
    for ell in (2, 3, 5):
        assert relative_prime_decomposition(60, ell).is_split


def test_negative_signed_rank_sum_uses_exact_integer_prefactor():
    """Negative s_d/2 must produce an exact Sage Integer sign_prefactor, not float."""
    negated_terms = [(-2, (1, 2, 3))]
    rep = cyclotomic_discriminant_representative(negated_terms, 6)
    assert rep.signed_rank_sum == -2
    assert rep.sign_prefactor == Integer(-1)
    assert isinstance(rep.sign_prefactor, Integer)


# ---------------------------------------------------------------------------
# Direct Seifert-matrix eigencomponent checks
# ---------------------------------------------------------------------------

def test_seifert_matrix_primary_checks_match_all_8_audit_cases():
    r"""Verify :math:`\Gamma_m^T u_m = -\xi_m \Gamma_m u_m` and :math:`\widetilde v^*(A+A^T)\widetilde v = h_t(z)\operatorname{N}(1+z)`."""
    checked = 0
    for M, p, q in [(1, 2, 3), (2, 2, 3), (5, 2, 3), (1, 3, 4), (2, 3, 5)]:
        for d in cyclotomic_support(M, p, q):
            check = seifert_matrix_primary_check(M, p, q, d)
            assert check.gamma_p_identity_holds
            assert check.gamma_q_identity_holds
            assert check.eigenvalue_equation_holds
            assert check.scalar_identity_holds
            checked += 1
    assert checked == 8


def test_cyclotomic_discriminant_helpers_and_validation():
    """Cover helper functions, warm-cache validation, and error paths."""
    assert normalize_cabling_generator(2, 5, 3) == (2, 3, 5)
    assert generator_prime_divisors(6, 2, 5) == (2, 3, 5)
    assert collect_coordinate_mapping([(1, (2, 5, 3)), (-1, (2, 3, 5))]) == {}

    V, A = cabled_torus_seifert_matrix(1, 3, 2)
    assert V.is_immutable()
    assert A.is_immutable()
    check = seifert_matrix_primary_check(1, 3, 2, 6)
    assert (check.p, check.q) == (2, 3)
    assert check.scalar_identity_holds is True

    # Warm-cache validation must still reject float/bool:
    F6 = cyclotomic_field_cached(6)
    assert F6.degree() == 2
    for bad_d in (6.0, True):
        with pytest.raises(TypeError, match="integer"):
            cyclotomic_field_cached(bad_d)

    # normalize_cabling_generator validation:
    with pytest.raises(ValueError, match="M must be >= 1"):
        normalize_cabling_generator(0, 2, 3)
    with pytest.raises(ValueError, match="must be > 1"):
        normalize_cabling_generator(1, 1, 3)
    with pytest.raises(ValueError, match="coprime"):
        normalize_cabling_generator(1, 2, 4)
    with pytest.raises(TypeError, match="integer"):
        normalize_cabling_generator(True, 2, 3)

    # cyclotomic_prime_power_valuation_term r >= 1 and r | d:
    with pytest.raises(ValueError, match="r must be >= 1"):
        cyclotomic_prime_power_valuation_term(6, 2, 0)
    with pytest.raises(ValueError, match="does not divide"):
        cyclotomic_prime_power_valuation_term(5, 2, 2)
    with pytest.raises(ValueError, match="does not divide"):
        cyclotomic_prime_power_valuation_term(6, 2, 4)

    # is_totally_positive_in_real_subfield on exact rationals, mixed-sign, and inexact:
    from fractions import Fraction

    assert is_totally_positive_in_real_subfield(Integer(2)) is True
    assert is_totally_positive_in_real_subfield(Integer(0)) is False
    assert is_totally_positive_in_real_subfield(Integer(-2)) is False
    assert is_totally_positive_in_real_subfield(QQ(3) / 4) is True
    assert is_totally_positive_in_real_subfield(Fraction(3, 4)) is True
    F5 = cyclotomic_field_cached(5)
    z5 = F5.gen()
    assert is_totally_positive_in_real_subfield(3 + z5 + z5 ** (-1)) is True
    assert is_totally_positive_in_real_subfield(z5 + z5 ** (-1)) is False
    for bad_elem in (RR(1.0), 1.0, True):
        with pytest.raises(TypeError):
            is_totally_positive_in_real_subfield(bad_elem)

    # Unsupported d, non-inert parity, and odd signed_rank_sum:
    assert cyclotomic_valuation_sum([(1, (1, 2, 3))], 5, 2) == 0
    with pytest.raises(ValueError, match="not an unramified inert pair"):
        cyclotomic_valuation_parity([(1, (1, 2, 3))], 7, 2)
    with pytest.raises(ValueError, match="not supported"):
        cyclotomic_discriminant_representative(R30_TERMS, 7)
    with pytest.raises(ValueError, match="is odd"):
        cyclotomic_discriminant_representative([(1, (1, 2, 3))], 6)

    # Dataclass invariant checks:
    with pytest.raises(ValueError, match=r"ell\^a"):
        RelativePrimeDecomposition(
            d=Integer(6),
            ell=Integer(2),
            a=Integer(0),
            m_ell=Integer(6),
            multiplicative_order=Integer(1),
            minus_one_in_decomposition=True,
            behavior="ramified",
            ramifies_over_rationals=False,
        )
    with pytest.raises(ValueError, match="signed_rank_sum"):
        CyclotomicDiscriminantRepresentative(
            d=Integer(6),
            field=F6,
            signed_rank_sum=Integer(4),
            reduced_rank=Integer(2),
            sign_prefactor=Integer(1),
            representative=F6.one(),
            term_scalars=(),
        )
