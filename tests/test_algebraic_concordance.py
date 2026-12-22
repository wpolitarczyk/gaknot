#!/usr/bin/env sage -python

r"""Tests for cabling coordinates, algebraic concordance, and relation lattices.

Covers:

* outer-to-inner coordinate collection with original longitudinal winding;
* formal cancellation ``K + (-K)`` without mutating knot descriptions;
* exact signature screening and infinite-order witnesses;
* the level-30 relation ``R30``, its double ``2*R30``, the cabling dichotomy
  ``psi_k(R30)`` for ``1 <= k <= 30``, the actual GA-knot realization ``J``,
  and the five higher-level slice relations from the manuscript;
* certificate integrity checks preventing incomplete calculations from
  reporting slice status; and
* saturated integer signature kernels and slice sublattices at divisibility
  levels ``N < 30`` and ``N in {30, 60, 180, 210, 240, 420}``.
"""

from dataclasses import replace

import pytest
from sage.all import Infinity, Integer, QQ, RR

from gaknot import (
    AlgebraicCablingCoordinates,
    AlgebraicConcordanceResult,
    GeneralizedAlgebraicKnot,
    SignatureFunction,
    SignatureJumpWitness,
    algebraic_cabling_coordinates,
    algebraic_concordance_invariants,
    algebraic_concordance_lattice,
    divisibility_level_generators,
    signature_from_cabling_coordinates,
)
from gaknot.invariants.algebraic_concordance import (
    AlgebraicConcordanceLatticeResult,
    PrimaryConcordanceComponent,
)


# ---------------------------------------------------------------------------
# Structured manuscript fixtures (transcribed directly, no runtime parsing)
# ---------------------------------------------------------------------------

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

B180_2_TERMS = (
    (1, (2, 2, 3)),
    (1, (2, 2, 5)),
    (1, (2, 3, 5)),
    (-1, (2, 3, 10)),
    (-1, (3, 2, 15)),
    (1, (3, 4, 15)),
    (1, (3, 5, 6)),
    (-1, (3, 5, 12)),
    (1, (6, 2, 3)),
    (-1, (6, 2, 15)),
    (-1, (6, 3, 5)),
    (1, (6, 5, 6)),
    (1, (15, 2, 3)),
    (-1, (15, 3, 4)),
    (1, (18, 2, 5)),
)

B210_TERMS = (
    (1, (1, 5, 14)),
    (-1, (1, 5, 21)),
    (-1, (1, 7, 10)),
    (1, (1, 7, 15)),
    (1, (1, 7, 30)),
    (1, (1, 10, 21)),
    (-2, (1, 14, 15)),
    (1, (5, 2, 3)),
    (1, (5, 2, 7)),
    (1, (5, 3, 7)),
    (-1, (5, 6, 7)),
    (2, (7, 2, 3)),
    (1, (7, 2, 5)),
    (-2, (7, 2, 15)),
    (-3, (7, 3, 5)),
    (2, (7, 3, 10)),
    (1, (7, 5, 6)),
    (-1, (15, 2, 7)),
    (1, (21, 2, 5)),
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

B420_TERMS = (
    (-1, (2, 2, 3)),
    (-1, (2, 2, 5)),
    (-1, (2, 3, 5)),
    (1, (2, 5, 6)),
    (2, (2, 5, 14)),
    (-1, (2, 5, 42)),
    (-2, (2, 7, 10)),
    (1, (2, 7, 30)),
    (1, (2, 10, 21)),
    (-1, (2, 14, 15)),
    (1, (5, 2, 21)),
    (-1, (5, 4, 21)),
    (-1, (5, 6, 7)),
    (1, (5, 7, 12)),
    (1, (7, 2, 15)),
    (-1, (7, 4, 15)),
    (-1, (7, 5, 6)),
    (1, (7, 5, 12)),
    (1, (10, 2, 21)),
    (2, (10, 3, 7)),
    (-1, (10, 3, 14)),
    (-1, (10, 6, 7)),
    (-1, (14, 3, 5)),
    (1, (14, 3, 10)),
)


@pytest.fixture(scope="module")
def r30_knot_j():
    r"""Return the six-summand GA-knot realization ``J`` of ``R30``."""
    return (
        GeneralizedAlgebraicKnot.torus_knot(2, 3)
        + GeneralizedAlgebraicKnot.torus_knot(2, 5)
        + GeneralizedAlgebraicKnot.torus_knot(3, 5)
        - GeneralizedAlgebraicKnot.torus_knot(5, 6)
        + GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (5, 31)])
        - GeneralizedAlgebraicKnot.torus_knot(5, 31)
    )


# ---------------------------------------------------------------------------
# Coordinate collection and provenance
# ---------------------------------------------------------------------------

def test_outer_winding_uses_original_first_parameter_while_sorting_emitted_keys():
    """Accumulate outer winding from original p_j before sorting (p_j, q_j)."""
    # In T(3,2; 5,4), the outer cabling is (5,4) with winding 5, so the inner
    # T(3,2) receives M=5 and is emitted as (5,2,3).
    knot_a = GeneralizedAlgebraicKnot.iterated_torus_knot([(3, 2), (5, 4)])
    coords_a = knot_a.algebraic_cabling_coordinates()
    assert coords_a.coordinates == (((1, 4, 5), 1), ((5, 2, 3), 1))

    # In T(2,3; 4,5), the outer cabling is (4,5) with winding 4, so the inner
    # T(2,3) receives M=4 and is emitted as (4,2,3).
    knot_b = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (4, 5)])
    coords_b = knot_b.algebraic_cabling_coordinates()
    assert coords_b.coordinates == (((1, 4, 5), 1), ((4, 2, 3), 1))

    # Three-layer mixed winding: [(3,2), (5,3), (2,7)]
    # Layer 2 (outermost): M=1, key=(1,2,7), next M=2
    # Layer 1 (middle):    M=2, key=(2,3,5), next M=2*5=10
    # Layer 0 (innermost): M=10, key=(10,2,3)
    knot_c = GeneralizedAlgebraicKnot.iterated_torus_knot(
        [(3, 2), (5, 3), (2, 7)]
    )
    coords_c = knot_c.algebraic_cabling_coordinates()
    assert coords_c.coordinates == (
        ((1, 2, 7), 1),
        ((2, 3, 5), 1),
        ((10, 2, 3), 1),
    )


def test_k_plus_minus_k_cancels_in_coordinates_without_modifying_knot():
    """Formal cancellation produces empty coordinates and leaves description intact."""
    k = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (3, 29)])
    k_inv = -k
    pair = k + k_inv
    original_desc = pair.description

    coords = pair.algebraic_cabling_coordinates()
    assert coords.is_empty
    assert coords.coordinates == ()
    assert len(coords.expanded_terms) == 4
    assert pair.description == original_desc

    result = pair.algebraic_concordance_invariants()
    assert result.is_algebraically_slice is True
    assert result.algebraic_order == Integer(1)
    assert result.reason == "formal_cancellation"
    assert pair.is_algebraically_slice() is True


def test_repeated_positive_and_negative_coefficients_collect_accurately():
    """Negative and multi-copy coefficients are preserved without Counter truncation."""
    coords = algebraic_cabling_coordinates([
        (3, (1, 2, 3)),
        (-5, (1, 3, 2)),
        (-2, (4, 5, 3)),
        (2, (4, 3, 5)),
    ])
    assert coords.coordinates == (((1, 2, 3), -2),)
    assert coords.coefficient_of(1, 2, 3) == -2
    assert coords.coefficient_of(1, 3, 2) == -2
    assert coords.coefficient_of(4, 3, 5) == 0


def test_coordinate_equality_hash_and_group_identities_ignore_provenance(
    r30_knot_j,
):
    """Verify group identities, formal-vs-knot equality, and set/dict keys."""
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    a = algebraic_cabling_coordinates(trefoil)
    zero = algebraic_cabling_coordinates([])
    formal_a = algebraic_cabling_coordinates(a.terms)

    # Provenance is retained on knot-derived coordinates and empty on formal ones.
    assert len(a.expanded_terms) == 1
    assert len(formal_a.expanded_terms) == 0
    assert len((a + zero).expanded_terms) == 0

    # Group identities and formal-vs-knot equality hold in C.
    assert a + zero == a
    assert zero + a == a
    assert 1 * a == a
    assert a * 1 == a
    assert -(-a) == a
    assert a - a == zero
    assert a + (-a) == zero
    assert formal_a == a
    assert (trefoil + (-trefoil)).algebraic_cabling_coordinates() == zero
    assert len((trefoil + (-trefoil)).algebraic_cabling_coordinates().expanded_terms) == 2

    # Same checks on the six-summand knot J (7 expanded terms -> 5 collected coordinates).
    coords_j = r30_knot_j.algebraic_cabling_coordinates()
    formal_r30 = algebraic_cabling_coordinates(R30_TERMS)
    assert len(coords_j.expanded_terms) == 7
    assert len(formal_r30.expanded_terms) == 0
    assert coords_j == formal_r30
    assert coords_j + zero == coords_j
    assert 1 * coords_j == coords_j
    assert coords_j.cable(1) == coords_j

    # Hashing and set/dict behavior are independent of provenance.
    assert hash(a) == hash(formal_a) == hash(a + zero) == hash(1 * a)
    assert hash(coords_j) == hash(formal_r30) == hash(coords_j + zero)
    assert len({a, formal_a, a + zero, 1 * a}) == 1
    assert len({coords_j, formal_r30, coords_j + zero, 1 * coords_j}) == 1

    lookup = {a: "trefoil", coords_j: "r30"}
    assert lookup[formal_a] == "trefoil"
    assert lookup[a + zero] == "trefoil"
    assert lookup[formal_r30] == "r30"
    assert lookup[1 * coords_j] == "r30"


# ---------------------------------------------------------------------------
# Signature screening stage
# ---------------------------------------------------------------------------

def test_positive_trefoil_has_infinite_algebraic_order_and_jump_witness():
    """A positive trefoil fails the signature stage with an exact jump witness."""
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    res = trefoil.algebraic_concordance_invariants()

    assert res.is_algebraically_slice is False
    assert trefoil.is_algebraically_slice() is False
    assert res.algebraic_order == Infinity
    assert res.reason == "nonzero_signature"
    assert res.signature_is_zero is False
    assert res.parity_stage_completed is False
    assert res.signature_witness is not None
    assert res.signature_witness.argument == QQ(1) / 6
    assert res.signature_witness.half_jump == -1
    assert res.signature_witness.signature_jump == -2


def test_doubled_trefoil_is_not_reduced_modulo_two_before_signature_check():
    """2*T(2,3) has infinite algebraic order; coordinates must not be reduced mod 2."""
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    two_trefoil = trefoil + trefoil
    res = two_trefoil.algebraic_concordance_invariants()

    assert res.is_algebraically_slice is False
    assert res.algebraic_order == Infinity
    assert res.signature_witness.half_jump == -2


def test_signature_from_coordinates_matches_knot_signature(r30_knot_j):
    """Collected-coordinate signatures agree identically with knot.signature()."""
    sample_knots = [
        GeneralizedAlgebraicKnot.torus_knot(2, 3),
        GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (3, 29)]),
        r30_knot_j,
        r30_knot_j + GeneralizedAlgebraicKnot.torus_knot(3, 7),
    ]
    for knot in sample_knots:
        assert signature_from_cabling_coordinates(knot) == knot.signature()


# ---------------------------------------------------------------------------
# Required manuscript regression outcomes: R30, 2*R30, psi_k(R30), B-vectors
# ---------------------------------------------------------------------------

def test_r30_has_zero_signatures_order_two_and_four_obstruction_pairs():
    """Verify Proposition 6.1 for R30."""
    res = algebraic_concordance_invariants(
        R30_TERMS,
        include_discriminants=True,
    )

    assert res.signature_is_zero is True
    assert res.parity_stage_completed is True
    assert res.is_algebraically_slice is False
    assert res.algebraic_order == Integer(2)
    assert res.reason == "discriminant_norm_obstruction"
    assert res.tested_cyclotomic_indices == (6, 10, 15, 30)
    assert res.candidate_primes == (2, 3, 5)
    assert res.obstruction_pairs == ((6, 5), (10, 3), (30, 3), (30, 5))

    assert res.discriminant_at(6).representative == 720
    assert res.discriminant_at(10).representative == QQ(1) / 3
    assert res.discriminant_at(15).representative == QQ(1) / 2


def test_two_r30_is_algebraically_slice_with_nonzero_coordinates():
    """Doubling R30 kills all order-two discriminant obstructions."""
    r30 = algebraic_cabling_coordinates(R30_TERMS)
    two_r30 = 2 * r30

    assert not two_r30.is_empty
    assert not two_r30.is_primitive

    res = algebraic_concordance_invariants(
        two_r30,
        include_discriminants=True,
    )
    assert res.signature_is_zero is True
    assert res.parity_stage_completed is True
    assert res.obstruction_pairs == ()
    assert res.is_algebraically_slice is True
    assert res.algebraic_order == Integer(1)
    assert res.reason == "signature_and_discriminants_vanish"


def test_psi2_r30_retains_d60_component_and_is_algebraically_slice():
    """Verify Psi_2(R30), including its d=60 component and split primes 2, 3, 5."""
    psi2 = algebraic_cabling_coordinates(PSI2_R30_TERMS)
    assert psi2 == algebraic_cabling_coordinates(R30_TERMS).cable(2)
    assert psi2.is_primitive

    res = algebraic_concordance_invariants(psi2, include_discriminants=True)
    assert res.is_algebraically_slice is True
    assert res.algebraic_order == Integer(1)
    assert res.reason == "signature_and_discriminants_vanish"
    assert res.tested_cyclotomic_indices == (12, 15, 20, 30, 60)
    assert res.obstruction_pairs == ()

    comp_60 = [c for c in res.primary_components if c.d == 60][0]
    assert comp_60.valuations_by_prime == ((2, 2), (3, 1), (5, -1))
    assert comp_60.split_primes == (2, 3, 5)
    assert comp_60.inert_primes == ()


def test_cabling_dichotomy_psi_k_r30_for_1_to_30():
    """Theorem 6.2: psi_k(R30) has order 1 for even k and order 2 for odd k."""
    r30 = algebraic_cabling_coordinates(R30_TERMS)
    for k in range(1, 31):
        cabled = r30.cable(k)
        res = algebraic_concordance_invariants(cabled)
        assert res.signature_is_zero is True
        assert res.parity_stage_completed is True
        if k % 2 == 0:
            assert res.is_algebraically_slice is True, f"Failed at even k={k}"
            assert res.algebraic_order == Integer(1), f"Failed at even k={k}"
            assert res.obstruction_pairs == (), f"Failed at even k={k}"
        else:
            assert res.is_algebraically_slice is False, f"Failed at odd k={k}"
            assert res.algebraic_order == Integer(2), f"Failed at odd k={k}"
            assert len(res.obstruction_pairs) > 0, f"Failed at odd k={k}"


@pytest.mark.parametrize(
    "name, vector_terms, expected_level",
    [
        ("B180_1", B180_1_TERMS, 180),
        ("B180_2", B180_2_TERMS, 180),
        ("B210", B210_TERMS, 210),
        ("B240", B240_TERMS, 240),
        ("B420", B420_TERMS, 420),
    ],
)
def test_five_higher_level_manuscript_relations_have_order_one(
    name,
    vector_terms,
    expected_level,
):
    """Computation 7.1: all five B-vectors have zero jumps and zero obstructions."""
    coords = algebraic_cabling_coordinates(vector_terms)
    assert coords.level == expected_level
    assert coords.is_primitive

    res = algebraic_concordance_invariants(coords)
    assert res.signature_is_zero is True, name
    assert res.parity_stage_completed is True, name
    assert res.obstruction_pairs == (), name
    assert res.is_algebraically_slice is True, name
    assert res.algebraic_order == Integer(1), name
    assert res.reason == "signature_and_discriminants_vanish", name


def test_shifted_relations_r180_and_r210_match_order_two_classes():
    """Verify R_{180,1}=B_{180,1}-R, R_{180,2}=B_{180,2}-Psi_3 R, R_{210}=B_{210}-R."""
    r30 = algebraic_cabling_coordinates(R30_TERMS)
    b180_1 = algebraic_cabling_coordinates(B180_1_TERMS)
    b180_2 = algebraic_cabling_coordinates(B180_2_TERMS)
    b210 = algebraic_cabling_coordinates(B210_TERMS)

    r180_1 = b180_1 - r30
    r180_2 = b180_2 - r30.cable(3)
    r210 = b210 - r30

    res_180_1 = algebraic_concordance_invariants(r180_1)
    res_180_2 = algebraic_concordance_invariants(r180_2)
    res_210 = algebraic_concordance_invariants(r210)

    assert res_180_1.algebraic_order == Integer(2)
    assert res_180_1.obstruction_pairs == ((6, 5), (10, 3), (30, 3), (30, 5))
    assert res_180_2.algebraic_order == Integer(2)
    assert res_180_2.obstruction_pairs == (
        algebraic_concordance_invariants(r30.cable(3)).obstruction_pairs
    )
    assert res_210.algebraic_order == Integer(2)
    assert res_210.obstruction_pairs == ((6, 5), (10, 3), (30, 3), (30, 5))
    assert algebraic_concordance_invariants(r210.cable(2)).is_algebraically_slice


# ---------------------------------------------------------------------------
# Actual-knot integration tests for J and 2*J
# ---------------------------------------------------------------------------

def test_actual_knot_realization_j_and_two_j(r30_knot_j):
    """Test J, J+J, negation, permutation, and extra K+(-K) pairs via knot methods."""
    J = r30_knot_j
    r30 = algebraic_cabling_coordinates(R30_TERMS)
    assert J.algebraic_cabling_coordinates().coordinates == r30.coordinates

    res_j = J.algebraic_concordance_invariants(include_discriminants=True)
    assert J.is_algebraically_slice() is False
    assert res_j.algebraic_order == Integer(2)
    assert res_j.obstruction_pairs == ((6, 5), (10, 3), (30, 3), (30, 5))
    assert res_j.discriminant_at(6).representative == 720

    two_j = J + J
    res_two_j = two_j.algebraic_concordance_invariants()
    assert two_j.is_algebraically_slice() is True
    assert res_two_j.algebraic_order == Integer(1)
    assert res_two_j.reason == "signature_and_discriminants_vanish"
    assert not res_two_j.coordinates.is_empty

    # Negation and summand permutation preserve the concordance decision.
    neg_j = -J
    assert neg_j.is_algebraically_slice() is False
    assert neg_j.algebraic_concordance_invariants().algebraic_order == Integer(2)
    assert (-two_j).is_algebraically_slice() is True

    permuted_desc = list(reversed(J.description))
    permuted_j = GeneralizedAlgebraicKnot(permuted_desc)
    assert permuted_j.algebraic_concordance_invariants().obstruction_pairs == (
        res_j.obstruction_pairs
    )

    # Adding an extra K + (-K) pair leaves the collected coordinates and result unchanged.
    extra = GeneralizedAlgebraicKnot.iterated_torus_knot([(3, 4), (2, 25)])
    padded_two_j = two_j + extra - extra
    assert padded_two_j.is_algebraically_slice() is True
    assert (
        padded_two_j.algebraic_cabling_coordinates().coordinates
        == two_j.algebraic_cabling_coordinates().coordinates
    )


# ---------------------------------------------------------------------------
# Certificate contract validation
# ---------------------------------------------------------------------------

def test_certificate_rejects_incomplete_parity_stage_for_finite_order():
    """Never allow a skipped parity stage to certify order 1 or 2."""
    coords = algebraic_cabling_coordinates(R30_TERMS)
    sig = SignatureFunction()

    with pytest.raises(ValueError, match="parity_stage_completed=True"):
        AlgebraicConcordanceResult(
            is_algebraically_slice=True,
            algebraic_order=Integer(1),
            reason="signature_and_discriminants_vanish",
            coordinates=coords,
            signature_function=sig,
            signature_is_zero=True,
            signature_witness=None,
            parity_stage_completed=False,
        )


def test_certificate_rejects_missing_witness_when_signature_is_nonzero():
    """Require an explicit jump witness whenever signature_is_zero is False."""
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    with pytest.raises(ValueError, match="SignatureJumpWitness"):
        AlgebraicConcordanceResult(
            is_algebraically_slice=False,
            algebraic_order=Infinity,
            reason="nonzero_signature",
            coordinates=trefoil.algebraic_cabling_coordinates(),
            signature_function=trefoil.signature(),
            signature_is_zero=False,
            signature_witness=None,
            parity_stage_completed=False,
        )


# ---------------------------------------------------------------------------
# Divisibility-level lattice searches (Step 8)
# ---------------------------------------------------------------------------

def test_small_divisibility_levels_below_30_have_trivial_signature_kernel():
    """Computation 5.2: for every N < 30, L_N = 0."""
    for N in range(1, 30):
        gens = divisibility_level_generators(N)
        if not gens:
            continue
        lattice = algebraic_concordance_lattice(N)
        assert lattice.signature_kernel_rank == 0, f"Nonzero kernel at N={N}"
        assert lattice.slice_lattice_rank == 0


def test_level_30_lattice_is_spanned_by_r30_and_2r30():
    r"""Verify :math:`L_{30} = \mathbb Z R_{30}` and :math:`A_{30} = 2\mathbb Z R_{30}`."""
    lattice = algebraic_concordance_lattice(30)
    r30 = algebraic_cabling_coordinates(R30_TERMS)

    assert len(lattice.generators) == 9
    assert lattice.signature_kernel_rank == 1
    assert lattice.parity_rank == 1
    assert lattice.slice_lattice_rank == 1
    assert lattice.slice_lattice_index == 2
    assert lattice.mod_2_kernel_dimension == 0

    L_gen = lattice.signature_kernel_vectors[0]
    A_gen = lattice.slice_lattice_vectors[0]
    assert L_gen in (r30, -r30)
    assert A_gen in (2 * r30, -2 * r30)
    assert algebraic_concordance_invariants(A_gen).is_algebraically_slice


@pytest.mark.parametrize(
    "N, expected_gens, expected_r, expected_s, expected_index, expected_mod2_dim",
    [
        (30, 9, 1, 1, 2, 0),
        (60, 24, 2, 1, 2, 1),
        (180, 63, 6, 2, 4, 4),
        (210, 55, 3, 2, 4, 1),
        (240, 75, 5, 1, 2, 4),
        (420, 138, 10, 2, 4, 8),
    ],
)
def test_divisibility_level_table_matches_manuscript_computation_5_2(
    N,
    expected_gens,
    expected_r,
    expected_s,
    expected_index,
    expected_mod2_dim,
):
    """Reproduce every row of the table in Computation 5.2 and certify slice bases."""
    lattice = algebraic_concordance_lattice(N)

    assert len(lattice.generators) == expected_gens
    assert lattice.signature_kernel_rank == expected_r
    assert lattice.parity_rank == expected_s
    assert lattice.slice_lattice_rank == expected_r
    assert lattice.slice_lattice_index == expected_index
    assert lattice.mod_2_kernel_dimension == expected_mod2_dim
    assert len(lattice.slice_lattice_vectors) == expected_r

    # Every basis vector of A_N must pass the complete sliceness criterion.
    for vec in lattice.slice_lattice_vectors:
        assert not vec.is_empty
        res = algebraic_concordance_invariants(vec)
        assert res.is_algebraically_slice is True
        assert res.algebraic_order == Integer(1)


def test_algebraic_concordance_validation_and_edge_cases():
    """Cover negative validation, coordinate algebra, and explicit-list lattices."""
    r30 = algebraic_cabling_coordinates(R30_TERMS)

    # Coordinate arithmetic, sum(), and error guards:
    assert sum([r30, r30]) == 2 * r30
    assert r30 + 0 == r30
    assert (r30 * 0).is_empty
    with pytest.raises(TypeError):
        _ = 0.0 + r30
    with pytest.raises(TypeError, match="integer"):
        _ = r30 * True
    with pytest.raises(TypeError, match="integer"):
        algebraic_cabling_coordinates([(1.5, (1, 2, 3))])
    with pytest.raises(ValueError, match=">= 1"):
        r30.psi(0)

    # SignatureJumpWitness exactness and domain:
    for bad_arg in (RR(0.25), 0.25, False):
        with pytest.raises(TypeError, match="exact rational"):
            SignatureJumpWitness(bad_arg, 1, 2, 0)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        SignatureJumpWitness(0, 1, 2, 0)
    with pytest.raises(ValueError, match="nonzero half_jump"):
        SignatureJumpWitness(QQ(1) / 6, 0, 0, 0)

    # PrimaryConcordanceComponent & AlgebraicConcordanceResult validation:
    with pytest.raises(ValueError, match="prime"):
        PrimaryConcordanceComponent(
            d=Integer(6),
            contributing_coordinates=(),
            signed_rank_sum=Integer(0),
            reduced_rank=Integer(0),
            candidate_primes=(Integer(4),),
            inert_primes=(),
            split_primes=(),
            ramified_primes=(),
            valuations_by_prime=(),
            term_valuations=(),
        )
    trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
    trefoil_res = algebraic_concordance_invariants(trefoil)
    with pytest.raises(ValueError, match="parity or discriminant"):
        AlgebraicConcordanceResult(
            is_algebraically_slice=False,
            algebraic_order=Infinity,
            reason="nonzero_signature",
            coordinates=trefoil_res.coordinates,
            signature_function=trefoil_res.signature_function,
            signature_is_zero=False,
            signature_witness=trefoil_res.signature_witness,
            parity_stage_completed=False,
            tested_cyclotomic_indices=(Integer(6),),
        )
    with pytest.raises(ValueError, match="Infinity"):
        AlgebraicConcordanceResult(
            is_algebraically_slice=False,
            algebraic_order=float("inf"),
            reason="nonzero_signature",
            coordinates=trefoil_res.coordinates,
            signature_function=trefoil_res.signature_function,
            signature_is_zero=False,
            signature_witness=trefoil_res.signature_witness,
            parity_stage_completed=False,
        )

    # include_discriminants=False / empty coordinates:
    r30_no_disc = algebraic_concordance_invariants(r30, include_discriminants=False)
    assert r30_no_disc.discriminants is None
    with pytest.raises(ValueError, match="include_discriminants"):
        r30_no_disc.discriminant_at(6)
    empty_with_disc = algebraic_concordance_invariants([], include_discriminants=True)
    assert empty_with_disc.discriminants == ()

    # Explicit generator-list lattice, empty lattice, and validation:
    empty_lat = algebraic_concordance_lattice([])
    assert empty_lat.generators == ()
    assert empty_lat.slice_lattice_index == 1
    explicit_lat = algebraic_concordance_lattice([(1, 2, 3), (1, 3, 2), (1, 2, 5)])
    assert explicit_lat.generators == ((1, 2, 3), (1, 2, 5))
    assert explicit_lat.signature_kernel_rank == 0
    with pytest.raises(ValueError, match="triple"):
        algebraic_concordance_lattice([(1, 2)])
    with pytest.raises(ValueError, match="level must be >= 1"):
        AlgebraicConcordanceLatticeResult(
            level=Integer(0),
            generators=(),
            jump_arguments=(),
            jump_matrix=empty_lat.jump_matrix,
            signature_kernel_basis_matrix=empty_lat.signature_kernel_basis_matrix,
            signature_kernel_vectors=(),
            inert_pairs=(),
            parity_matrix=empty_lat.parity_matrix,
            restricted_parity_matrix=empty_lat.restricted_parity_matrix,
        )


def test_primary_evidence_cannot_be_dropped_to_certify_sliceness():
    """A slice verdict must account for every supported index and candidate prime.

    The R30 example has four obstructions. Erasing or reordering evidence
    must fail even when the replacement summary is internally consistent.
    """
    result = algebraic_concordance_invariants(R30_TERMS)
    assert len(result.obstruction_pairs) == 4
    forged = dict(
        tested_parities=(), obstruction_pairs=(), algebraic_order=1,
        is_algebraically_slice=True, reason="signature_and_discriminants_vanish",
    )
    with pytest.raises(ValueError, match="tested_parities"):
        replace(result, **forged)
    with pytest.raises(ValueError, match="supported index"):
        replace(result, primary_components=(), tested_cyclotomic_indices=(), **forged)
    with pytest.raises(ValueError, match="supported index"):
        replace(result, primary_components=result.primary_components[::-1])
    with pytest.raises(ValueError, match="candidate_primes"):
        replace(result, candidate_primes=())


def test_primary_parities_follow_the_weighted_valuations():
    """Recompute the signed totals before testing parity at inert primes.

    Adding two preserves parity but changes the recorded valuation. Check
    both levels of evidence and the requested discriminant list.
    """
    result = algebraic_concordance_invariants(R30_TERMS, include_discriminants=True)
    comp = result.primary_components[0]
    assert comp.obstruction_primes == (5,)
    with pytest.raises(ValueError, match="inert_parities"):
        replace(comp, inert_parities=tuple((p, 0) for p in comp.inert_primes),
                obstruction_primes=())
    with pytest.raises(ValueError, match="valuations_by_prime"):
        replace(comp, valuations_by_prime=tuple(
            (p, value + 2) for p, value in comp.valuations_by_prime
        ))
    with pytest.raises(ValueError, match="discriminants"):
        replace(result, discriminants=())


def test_signature_certificate_is_bound_to_the_coordinates_and_witness():
    """Changing the trefoil coordinates or one midpoint invalidates its witness."""
    result = algebraic_concordance_invariants(GeneralizedAlgebraicKnot.torus_knot(2, 3))
    with pytest.raises(ValueError, match="signature_function disagrees"):
        replace(result, coordinates=algebraic_cabling_coordinates([]))
    witness = result.signature_witness
    with pytest.raises(ValueError, match="witness disagrees"):
        replace(result, signature_witness=replace(witness, midpoint_value=witness.midpoint_value + 1))
