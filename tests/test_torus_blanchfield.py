#!/usr/bin/env sage -python

r"""Tests for Yanagida's ordinary Blanchfield formula and primary localization.

Covers:

* exact Laurent-polynomial construction via finite geometric sums, modular
  Hermitian symmetry, and nonsingularity for ``T(p,q)`` and cabled blocks;
* primary localization :math:`(b Q_d^{-1} \bmod \pi_d)` at self-reciprocal
  cyclotomic factors :math:`\pi_d(t) = t^{-\varphi(d)/2}\Phi_d(t)`;
* detection of omitted primary cofactors :math:`Q_d(t)` when a torus or cabled
  polynomial has multiple cyclotomic factors;
* the derived conversion identity
  :math:`\beta_{t,d}(z) = \kappa_d(z)\operatorname{N}(\alpha_{t,d}(z))h_t(z)`;
* direct comparisons with Seifert matrices for torus and cabled torus knots; and
* cross-backend agreement of discriminant norm classes and local obstruction
  parities for ``R30``, ``2*R30``, ``Psi_2(R30)``, ``Psi_3(R30)``, ``J``, and
  slice relations.
"""

import pytest
from sage.all import CyclotomicField, Integer, LaurentPolynomialRing, PolynomialRing, QQ, RR, ZZ

from gaknot import (
    GeneralizedAlgebraicKnot,
    algebraic_cabling_coordinates,
    cabled_torus_blanchfield_block,
    cyclotomic_support,
    laurent_involution,
    seifert_blanchfield_primary_check,
    uniformizer_conversion_factor,
    yanagida_discriminant_comparison,
    yanagida_reduced_witt_blocks,
    yanagida_satellite_blanchfield_blocks,
    yanagida_torus_blanchfield,
)
from gaknot.invariants.torus_blanchfield import (
    _laurent_exact_quotient,
    _laurent_is_divisible_by,
)
import sys
from pathlib import Path

_tests_dir = Path(__file__).resolve().parent
if str(_tests_dir) not in sys.path:
    sys.path.insert(0, str(_tests_dir))

try:
    from tests.test_algebraic_concordance import (
        B180_1_TERMS,
        B240_TERMS,
        PSI2_R30_TERMS,
        R30_TERMS,
    )
except ImportError:
    from test_algebraic_concordance import (
        B180_1_TERMS,
        B240_TERMS,
        PSI2_R30_TERMS,
        R30_TERMS,
    )


# ---------------------------------------------------------------------------
# Ordinary torus-knot Blanchfield properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "p, q",
    [
        (2, 3),
        (2, 5),
        (3, 4),
        (3, 5),
        (5, 6),
        (2, 9),
        (3, 8),
        (3, 10),
        (4, 9),
    ],
)
def test_yanagida_ordinary_torus_blanchfield_symmetry_and_nonsingularity(p, q):
    r"""Verify :math:`\Delta(t^{-1})=\Delta(t)`, :math:`B(t^{-1})=b(t)`, and :math:`b(t^{-1})\equiv b(t)\pmod\Delta`."""
    bl = yanagida_torus_blanchfield(p, q)

    assert bl.p == p
    assert bl.q == q
    assert p * bl.r + q * bl.s == 1
    assert -q < bl.r < 0 < bl.s < p
    assert bl.hermitian_symmetry_holds is True
    assert bl.is_nonsingular is True
    assert bl.involution(bl.symmetric_alexander) == bl.symmetric_alexander
    assert bl.involution(bl.B_polynomial) == bl.numerator
    assert (
        bl.involution(bl.numerator) - bl.numerator
        == bl.hermitian_defect_quotient * bl.symmetric_alexander
    )


# ---------------------------------------------------------------------------
# Primary localization and nontrivial cofactor Q_d gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "M, p, q, expected_support",
    [
        (1, 2, 9, (6, 18)),
        (1, 3, 8, (6, 12, 24)),
        (1, 3, 10, (6, 15, 30)),
        (1, 5, 6, (10, 15, 30)),
        (5, 2, 3, (6, 30)),
        (2, 5, 6, (15, 20, 30, 60)),
    ],
)
def test_multi_factor_polynomials_require_nontrivial_primary_cofactor(
    M,
    p,
    q,
    expected_support,
):
    r"""Verify that :math:`Q_d(t) \ne 1` when multiple cyclotomic factors occur."""
    block = cabled_torus_blanchfield_block(M, p, q)
    assert block.supported_cyclotomic_indices == expected_support
    assert len(expected_support) >= 2

    for d in expected_support:
        loc = block.localize_at(d)
        assert loc.cofactor_is_nontrivial is True
        assert loc.cofactor_at_root != 1
        assert loc.raw_numerator_at_root != loc.localized_coefficient
        assert loc.conversion_identity_holds is True
        assert (
            loc.trace_normalized_scalar
            == loc.generator_change_norm * loc.manuscript_scalar
        )
        assert (
            loc.localized_coefficient
            == loc.uniformizer_conversion_factor
            * loc.generator_change_norm
            * loc.manuscript_scalar
        )


def test_omitting_primary_cofactor_changes_inert_valuation_parity_on_r30():
    r"""Demonstrate that replacing :math:`b Q_d^{-1}` by raw :math:`b(z)` corrupts parities.

    For ``R30`` at ``(d, ell) = (6, 5)``, the contributing generators are
    ``(1, 2, 3)`` (where ``Q_6 = 1``) and ``(5, 2, 3)`` (where
    ``D(t) = pi_6(t) pi_{30}(t)`` so ``Q_6(zeta_6) = pi_{30}(zeta_6) = 5``).
    Dividing by ``Q_6(zeta_6) = 5`` shifts the 5-adic valuation by ``-1`` and
    creates the true obstruction at ``(6, 5)``; omitting ``Q_6`` would falsely
    give 5-adic valuation ``0`` and miss the ``(6, 5)`` obstruction.
    """
    loc_1_2_3 = cabled_torus_blanchfield_block(1, 2, 3).localize_at(6)
    loc_5_2_3 = cabled_torus_blanchfield_block(5, 2, 3).localize_at(6)

    assert not loc_1_2_3.cofactor_is_nontrivial
    assert loc_5_2_3.cofactor_is_nontrivial
    assert loc_5_2_3.cofactor_at_root in (5, -5)

    F6 = CyclotomicField(6)
    prime_5 = F6.primes_above(5)[0]

    # True localized product has 5-adic valuation -1 (odd -> obstruction 1).
    true_prod = loc_1_2_3.localized_coefficient * loc_5_2_3.localized_coefficient
    assert F6.ideal(true_prod).valuation(prime_5) % 2 == 1

    # Naive product without Q_6^-1 has 5-adic valuation 0 (even -> misses (6,5)).
    naive_prod = (
        loc_1_2_3.raw_numerator_at_root * loc_5_2_3.raw_numerator_at_root
    )
    assert F6.ideal(naive_prod).valuation(prime_5) % 2 == 0


# ---------------------------------------------------------------------------
# Direct Seifert-matrix to Yanagida Blanchfield comparisons
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "M, p, q",
    [
        (1, 2, 3),
        (2, 2, 3),
        (5, 2, 3),
        (1, 2, 5),
        (1, 3, 4),
        (1, 3, 5),
        (2, 3, 5),
        (1, 2, 9),
    ],
)
def test_seifert_matrix_and_yanagida_blanchfield_agree_at_all_primary_factors(
    M,
    p,
    q,
):
    r"""Verify Seifert determinant and primary Hermitian bridge at every ``d``."""
    for d in cyclotomic_support(M, p, q):
        check = seifert_blanchfield_primary_check(M, p, q, d)
        assert check.seifert_alexander_matches_denominator is True
        assert check.seifert_to_yanagida_identity_holds is True


# ---------------------------------------------------------------------------
# Cross-backend discriminant norm classes and obstruction agreement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name, terms, expected_obstructions, expected_order",
    [
        ("R30", R30_TERMS, ((6, 5), (10, 3), (30, 3), (30, 5)), Integer(2)),
        (
            "2*R30",
            (2 * algebraic_cabling_coordinates(R30_TERMS)).terms,
            (),
            Integer(1),
        ),
        ("PSI2_R30", PSI2_R30_TERMS, (), Integer(1)),
        (
            "PSI3_R30",
            algebraic_cabling_coordinates(R30_TERMS).cable(3).terms,
            ((10, 3), (18, 5), (90, 3), (90, 5)),
            Integer(2),
        ),
        ("B180_1", B180_1_TERMS, (), Integer(1)),
        ("B240", B240_TERMS, (), Integer(1)),
    ],
)
def test_yanagida_discriminant_comparison_agrees_with_manuscript_criterion(
    name,
    terms,
    expected_obstructions,
    expected_order,
):
    """Verify norm witnesses and ideal-valuation parities across backends."""
    comp = yanagida_discriminant_comparison(terms)

    assert comp.all_norm_relations_hold is True, name
    assert comp.all_parities_agree is True, name
    assert comp.manuscript_obstruction_pairs == expected_obstructions, name
    assert comp.yanagida_obstruction_pairs == expected_obstructions, name
    assert comp.algebraic_order == expected_order, name
    assert comp.is_algebraically_slice is (expected_order == 1), name


def test_yanagida_comparison_on_actual_ga_knot_j():
    """Verify satellite block assembly and comparison on the knot J and J+J."""
    J = (
        GeneralizedAlgebraicKnot.torus_knot(2, 3)
        + GeneralizedAlgebraicKnot.torus_knot(2, 5)
        + GeneralizedAlgebraicKnot.torus_knot(3, 5)
        - GeneralizedAlgebraicKnot.torus_knot(5, 6)
        + GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (5, 31)])
        - GeneralizedAlgebraicKnot.torus_knot(5, 31)
    )
    # J has 7 uncollected structural satellite blocks (including +T(5,31) from
    # the outer layer of T(2,3; 5,31) and -T(5,31)), and 5 collected reduced
    # Witt blocks after opposite T(5,31) blocks cancel in the Witt group.
    uncollected_blocks = yanagida_satellite_blanchfield_blocks(J)
    assert len(uncollected_blocks) == 7

    witt_blocks = yanagida_reduced_witt_blocks(J)
    assert len(witt_blocks) == 5
    assert yanagida_satellite_blanchfield_blocks(J, reduce_witt=True) == witt_blocks

    comp_j = yanagida_discriminant_comparison(J)
    assert comp_j.blocks == witt_blocks
    assert comp_j.reduced_witt_blocks == witt_blocks
    assert comp_j.all_norm_relations_hold is True
    assert comp_j.all_parities_agree is True
    assert comp_j.yanagida_obstruction_pairs == (
        (6, 5),
        (10, 3),
        (30, 3),
        (30, 5),
    )
    assert comp_j.algebraic_order == Integer(2)

    comp_two_j = yanagida_discriminant_comparison(J + J)
    assert comp_two_j.all_norm_relations_hold is True
    assert comp_two_j.all_parities_agree is True
    assert comp_two_j.yanagida_obstruction_pairs == ()
    assert comp_two_j.is_algebraically_slice is True


def test_trefoil_plus_inverse_distinguishes_witt_triviality_from_alexander_module():
    r"""Distinguish Witt triviality of ``K + (-K)`` from its nonzero Alexander module.

    For ``K = T(2, 3)``, ``K # -K`` is algebraically slice and its reduced Witt
    representative is empty ``()``, but its actual rational Blanchfield pairing
    is the nonzero metabolic direct sum of ``+Bl_{T(2,3)}`` and ``-Bl_{T(2,3)}``
    on an Alexander module with polynomial ``(t^2 - t + 1)^2 != 1``.
    """
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    pair = trefoil + (-trefoil)

    alex = pair.alexander_polynomial()
    t_poly = alex.parent().gen()
    assert alex == (t_poly ** 2 - t_poly + 1) ** 2
    assert alex != 1

    # Uncollected structural satellite blocks preserve both +T(2,3) and -T(2,3).
    uncollected = yanagida_satellite_blanchfield_blocks(pair)
    block_2_3 = cabled_torus_blanchfield_block(1, 2, 3)
    assert uncollected == ((Integer(1), block_2_3), (Integer(-1), block_2_3))

    laurent_ring = block_2_3.base_blanchfield.laurent_ring
    t_laurent = laurent_ring.gen()
    combined_sym_den = (
        uncollected[0][1].symmetric_denominator
        * uncollected[1][1].symmetric_denominator
    )
    assert combined_sym_den == (t_laurent ** -2) * laurent_ring(alex)

    # Reduced Witt blocks cancel the opposite pair in the Witt group.
    assert yanagida_reduced_witt_blocks(pair) == ()
    assert yanagida_satellite_blanchfield_blocks(pair, reduce_witt=True) == ()

    # Test all supported input representations across both modes:
    # 1. CablingExpansionTerm sequence (from pair.algebraic_cabling_coordinates().expanded_terms)
    expanded_seq = pair.algebraic_cabling_coordinates().expanded_terms
    assert len(expanded_seq) == 2
    assert algebraic_cabling_coordinates(expanded_seq) == pair.algebraic_cabling_coordinates()
    assert algebraic_cabling_coordinates(expanded_seq).expanded_terms == expanded_seq
    assert (
        yanagida_satellite_blanchfield_blocks(expanded_seq, reduce_witt=False)
        == ((Integer(1), block_2_3), (Integer(-1), block_2_3))
    )
    assert (
        yanagida_satellite_blanchfield_blocks(expanded_seq, reduce_witt=True)
        == ()
    )
    assert yanagida_reduced_witt_blocks(expanded_seq) == ()

    # 2. Raw knot description [(1, [(2, 3)]), (-1, [(2, 3)])]
    raw_desc = pair.description
    assert (
        yanagida_satellite_blanchfield_blocks(raw_desc, reduce_witt=False)
        == ((Integer(1), block_2_3), (Integer(-1), block_2_3))
    )
    assert (
        yanagida_satellite_blanchfield_blocks(raw_desc, reduce_witt=True)
        == ()
    )
    assert yanagida_reduced_witt_blocks(raw_desc) == ()

    # 3. Collected coordinate inputs (AlgebraicCablingCoordinates, pair list, dict)
    collected_coords = pair.algebraic_cabling_coordinates()
    assert (
        yanagida_satellite_blanchfield_blocks(
            collected_coords,
            reduce_witt=False,
        )
        == ()
    )
    assert (
        yanagida_satellite_blanchfield_blocks(
            collected_coords,
            reduce_witt=True,
        )
        == ()
    )
    assert (
        yanagida_satellite_blanchfield_blocks(
            [(1, (1, 2, 3)), (-1, (1, 2, 3))],
            reduce_witt=False,
        )
        == ()
    )
    assert (
        yanagida_satellite_blanchfield_blocks(
            [(1, (1, 2, 3)), (-1, (1, 2, 3))],
            reduce_witt=True,
        )
        == ()
    )
    assert (
        yanagida_satellite_blanchfield_blocks(
            {(1, 2, 3): 1},
            reduce_witt=False,
        )
        == ((Integer(1), block_2_3),)
    )
    assert (
        yanagida_satellite_blanchfield_blocks(
            {(1, 2, 3): 1},
            reduce_witt=True,
        )
        == ((Integer(1), block_2_3),)
    )

    comp = yanagida_discriminant_comparison(pair)
    assert comp.coordinates.is_empty is True
    assert comp.blocks == ()
    assert comp.reduced_witt_blocks == ()
    assert comp.is_algebraically_slice is True
    assert comp.algebraic_order == Integer(1)


def test_torus_blanchfield_validation_and_edge_cases():
    """Cover laurent_involution, quotient guards, warm-cache validation, and p > q."""
    L_zz = LaurentPolynomialRing(ZZ, "t")
    t = L_zz.gen()
    assert laurent_involution(t ** 2 - 3 * t ** (-1)) == t ** (-2) - 3 * t

    F5 = CyclotomicField(5)
    z5 = F5.gen()
    L_f5 = LaurentPolynomialRing(F5, "t")
    t5 = L_f5.gen()
    assert laurent_involution(z5 * t5) == (z5 ** (-1)) * (t5 ** (-1))

    # Reject non-Laurent, inexact, and scalar inputs:
    P_zz = PolynomialRing(ZZ, "t")
    L_rr = LaurentPolynomialRing(RR, "t")
    for bad_elem in (P_zz.gen(), L_rr.gen(), 1):
        with pytest.raises(TypeError, match="LaurentPolynomialRing"):
            laurent_involution(bad_elem)

    # Zero-divisor and mismatched-ring guards:
    assert _laurent_is_divisible_by(L_zz.zero(), L_zz.zero()) is True
    assert _laurent_is_divisible_by(t - 1, L_zz.zero()) is False
    with pytest.raises(ZeroDivisionError):
        _laurent_exact_quotient(t - 1, L_zz.zero())
    L_qq = LaurentPolynomialRing(QQ, "t")
    with pytest.raises(TypeError, match="same Laurent ring"):
        _laurent_is_divisible_by(t - 1, L_qq.gen() - 1)

    # uniformizer_conversion_factor & warm-cache validation:
    kappa_6 = uniformizer_conversion_factor(6)
    assert kappa_6 == kappa_6.conjugate()
    with pytest.raises(ValueError, match=">= 3"):
        uniformizer_conversion_factor(2)

    tb_23 = yanagida_torus_blanchfield(2, 3)
    assert tb_23.genus == 1
    with pytest.raises(TypeError, match="integer"):
        yanagida_torus_blanchfield(2.0, 3)

    # p > q ordering and invalid parameter guards:
    tb_32 = yanagida_torus_blanchfield(3, 2)
    assert tb_32.hermitian_symmetry_holds is True
    assert tb_32.is_nonsingular is True
    block_32 = cabled_torus_blanchfield_block(2, 3, 2)
    assert (block_32.p, block_32.q) == (2, 3)

    with pytest.raises(ValueError, match="greater than one"):
        yanagida_torus_blanchfield(1, 3)
    with pytest.raises(ValueError, match=">= 1"):
        cabled_torus_blanchfield_block(0, 2, 3)
    with pytest.raises(ValueError, match="not in the support"):
        seifert_blanchfield_primary_check(1, 2, 3, 5)
