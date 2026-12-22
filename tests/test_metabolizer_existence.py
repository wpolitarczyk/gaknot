"""Existence of an invariant metabolizer from the block decomposition (plan Step 12).

If L is a deck-invariant metabolizer, then H/L is the contragredient dual of
L, so every self-dual block of H_q has even O_u-length. On regular blocks the
converse holds as well (Politarczyk, Rigidity of linking forms of higher
branched covers, arXiv:2612.12781, Cor. 1.1.2 and Prop. 5.4.13); the
singular block of an even degree also needs a metabolic double-cover form.
The driver obstructs a prime with an odd self-dual block before any twisted
computation.
"""

import dataclasses

import pytest

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SurgeryOrderCache,
    VerdictTable,
    deck_action,
    invariant_metabolizer_exists,
    odd_self_dual_blocks,
    primary_blocks,
    primary_character_spaces,
    search_passing_subgroup,
    search_passing_subspace,
    twisted_sliceness_obstruction,
)


T = Knot.torus_knot


def _blocks(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    deck = deck_action(homology)
    return space, deck, primary_blocks(space, deck)


def test_existence_on_known_block_structures():
    trefoil = T(2, 3)
    _, _, blocks = _blocks(trefoil + trefoil + trefoil, 3, 2)
    assert [(str(b.factor), b.length) for b in odd_self_dual_blocks(blocks)] == [("t^2 + t + 1", 3)]
    assert invariant_metabolizer_exists(blocks) is False
    # Dual pairs only: always hyperbolic.
    _, _, blocks = _blocks(T(2, 7) + T(2, 7), 7, 2)
    assert odd_self_dual_blocks(blocks) == () and invariant_metabolizer_exists(blocks) is True
    _, _, blocks = _blocks(T(2, 7), 7, 2)
    assert invariant_metabolizer_exists(blocks) is True
    # One self-dual block of even length.
    _, _, blocks = _blocks(T(3, 4), 3, 2)
    assert invariant_metabolizer_exists(blocks) is True


def test_singular_blocks_need_the_double_cover_form():
    _, _, blocks = _blocks(T(2, 5) + (-T(2, 5)), 2, 5)
    assert all(b.singular for b in blocks)
    assert invariant_metabolizer_exists(blocks) is None
    assert invariant_metabolizer_exists(blocks, singular_metabolic=True) is True
    assert invariant_metabolizer_exists(blocks, singular_metabolic=False) is False
    # An odd singular block decides the question on its own.
    _, _, blocks = _blocks(T(2, 3), 2, 3)
    assert invariant_metabolizer_exists(blocks, singular_metabolic=True) is False
    # T(4,5) in degree four: an even dual pair and a singular block of length one.
    _, _, blocks = _blocks(T(4, 5) + (-T(4, 5)), 4, 5)
    assert invariant_metabolizer_exists(blocks) is None


def test_existence_validation():
    _, _, blocks = _blocks(T(3, 4), 3, 2)
    with pytest.raises(TypeError):
        odd_self_dual_blocks([1, 2])
    with pytest.raises(TypeError):
        invariant_metabolizer_exists(blocks, singular_metabolic="yes")


SOUNDNESS = [
    (T(2, 3), (3, 4, 5, 7, 8, 9)),
    (T(2, 5), (3, 4, 7, 9)),
    (T(2, 7), (3, 4, 7)),
    (T(3, 4), (3, 5, 7)),
    (T(4, 5), (3, 4)),
    (T(2, 9), (2, 3, 9)),
    (Knot.iterated_torus_knot([(2, 3), (2, 5)]), (3, 5)),
]


@pytest.mark.parametrize("knot, degrees", SOUNDNESS, ids=[str(k) for k, _ in SOUNDNESS])
def test_k_sharp_minus_k_has_even_blocks(knot, degrees):
    for n in degrees:
        homology = BranchedCoverHomology(knot + (-knot), n)
        deck = deck_action(homology)
        for space in primary_character_spaces(homology):
            blocks = primary_blocks(space, deck)
            assert odd_self_dual_blocks(blocks) == (), (knot, n, space.prime)
            expected = None if any(b.singular for b in blocks) else True
            assert invariant_metabolizer_exists(blocks) is expected


GROUP_CASES = [
    (T(2, 3) + T(2, 3) + T(2, 3), 3, 2),
    (T(2, 3) + T(3, 4), 3, 2),
    (T(2, 3) + (-T(3, 4)), 3, 2),
    (T(2, 9) + T(3, 4), 3, 2),
    (T(2, 5) + T(4, 5), 5, 2),
    (T(2, 5) + T(2, 9), 9, 2),
    (T(3, 4), 3, 2),
    (T(2, 7) + T(2, 7), 7, 2),
    (T(4, 5) + (-T(4, 5)), 4, 5),
]


@pytest.mark.parametrize("knot, n, prime", GROUP_CASES, ids=[f"{k}-n{n}" for k, n, _ in GROUP_CASES])
def test_parity_is_at_least_as_strong_as_the_group_checks(knot, n, prime):
    space, deck, blocks = _blocks(knot, n, prime)
    table = VerdictTable(space, SurgeryOrderCache(n), deck)
    subspace = search_passing_subspace(table, limit=1)
    subgroup = search_passing_subgroup(table, limit=1)
    odd = odd_self_dual_blocks(blocks)
    if not subspace.candidates_exist or not subgroup.candidates_exist:
        assert odd
    if not odd:
        # Even blocks give an invariant subgroup of every half order.
        assert subspace.candidates_exist and subgroup.candidates_exist


def test_parity_obstructs_where_the_subspace_check_passes():
    """T(2,9) # T(3,4) in degree three: H_2 is one self-dual block over F_4 of
    length 3 and type (1, 1), so |H_2| = 2^6 and kappa = 3. Invariant
    subspaces of order-two characters of dimension 2 = ceil(3/2) exist, so
    Step 6 alone searches; the block's odd length rules out a metabolizer."""
    knot = T(2, 9) + T(3, 4)
    space, deck, blocks = _blocks(knot, 3, 2)
    assert [(str(b.factor), b.type) for b in blocks] == [("t^2 + t + 1", (1, 1))]
    table = VerdictTable(space, SurgeryOrderCache(3), deck)
    assert search_passing_subspace(table, limit=1).candidates_exist
    result = twisted_sliceness_obstruction(knot, 3)
    record = result.record(2)
    assert record.obstructed and record.metabolizer_exists is False
    assert record.odd_blocks == (("t^2 + t + 1", 3),)
    assert record.evaluations == 0 and record.certificates == () and record.total_lines == 0
    assert record.reason == (
        "the self-dual block of t^2 + t + 1 has odd length 3, so H_1 has no invariant metabolizer"
    )
    assert result.verify()


def test_inconclusive_records_report_existence():
    result = twisted_sliceness_obstruction(T(3, 4), 3)
    assert result.record(2).metabolizer_exists is True
    result = twisted_sliceness_obstruction(T(2, 5) + (-T(2, 5)), 2)
    assert result.record(5).metabolizer_exists is None and result.record(5).odd_blocks == ()


def test_without_invariance_the_blocks_are_not_used():
    knot = T(2, 9) + T(3, 4)
    result = twisted_sliceness_obstruction(knot, 3, require_invariance=False)
    record = result.record(2)
    assert record.odd_blocks == () and record.metabolizer_exists is None
    assert record.total_lines > 0
    assert result.verify()


def test_log_lists_the_blocks(tmp_path):
    path = tmp_path / "log.txt"
    twisted_sliceness_obstruction(T(4, 5) + (-T(4, 5)), 4, log_path=str(path))
    text = path.read_text()
    assert "block t + 2: dual to t + 3, residue degree 1, type (2,), length 2" in text
    assert "block t + 1: self-dual, singular, residue degree 1" in text


def test_verify_rejects_forged_odd_blocks():
    knot = T(2, 9) + T(3, 4)
    result = twisted_sliceness_obstruction(knot, 3)
    record = result.record(2)
    forged = dataclasses.replace(record, odd_blocks=(("t^2 + t + 1", 1),))
    with pytest.raises(ValueError, match="odd length are not"):
        dataclasses.replace(result, primes=(forged,)).verify()
    # A knot whose blocks are all even cannot carry an odd-block record.
    even = twisted_sliceness_obstruction(T(3, 4), 3)
    planted = dataclasses.replace(
        even.record(2), obstructed=True, odd_blocks=(("t^2 + t + 1", 2),)
    )
    with pytest.raises(ValueError, match="odd length are not"):
        dataclasses.replace(even, primes=(planted,), verdict="obstructed").verify()
