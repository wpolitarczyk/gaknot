"""Exact search over subgroups of the character group (plan Step 7).

Corollary 5 of notes/ga-twisted-sliceness.tex, first sentence: if the knot
is slice, the characters of H_q passing the square test, with zero,
contain a deck-invariant subgroup of order exactly q^kappa. For higher
exponents this is stronger than the subspace search of Step 6, because
characters of order above q count, while characters of too large an order
are never needed.
"""

import dataclasses
import itertools
import random

import pytest
from sage.all import Integer

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SubgroupSearchResult,
    SurgeryOrderCache,
    VerdictTable,
    deck_action,
    primary_character_spaces,
    search_passing_subgroup,
    search_passing_subspace,
    twisted_sliceness_obstruction,
)
from gaknot.invariants.twisted_sliceness import (
    _SearchLimitReached,
    _add,
    _apply_rows,
    _canonical_numerators,
    _cyclic_subgroup_numerators,
    _search_subgroup,
)


def _space(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    return space


def _table(knot, n, prime):
    space = _space(knot, n, prime)
    return VerdictTable(space, SurgeryOrderCache(n), deck_action(space.homology))


# ----------------------------------------------------------------------
# The search core against brute force
# ----------------------------------------------------------------------

def _all_subgroups(moduli):
    zero = tuple(0 for _ in moduli)
    elements = list(itertools.product(*[range(m) for m in moduli]))
    found, frontier = set(), [frozenset([zero])]
    while frontier:
        group = frontier.pop()
        if group in found:
            continue
        found.add(group)
        for x in elements:
            if x in group:
                continue
            larger = set(group)
            while True:
                new = {_add(a, b, moduli) for a in larger for b in larger} | larger
                if new == larger:
                    break
                larger = new
            larger = frozenset(larger | {_add(g, x, moduli) for g in group})
            closed = set(larger)
            while True:
                new = {_add(a, b, moduli) for a in closed for b in closed} | closed
                if new == closed:
                    break
                closed = new
            frontier.append(frozenset(closed))
    return found


_GROUPS = [
    ((4, 2), [None, ((1, 0), (2, 1)), ((3, 0), (0, 1))]),
    ((4, 4), [None, ((0, 1), (1, 0)), ((3, 0), (0, 3)), ((1, 1), (3, 0))]),
    ((9, 3), [None, ((2, 0), (0, 2)), ((1, 0), (3, 1))]),
    ((2, 2, 4), [None, ((0, 1, 0), (1, 1, 0), (0, 0, 1))]),
    ((8, 2), [None, ((5, 0), (4, 1))]),
]


@pytest.mark.parametrize("moduli, decks", _GROUPS)
def test_subgroup_search_agrees_with_brute_force(moduli, decks):
    rng = random.Random(sum(moduli))
    subgroups = _all_subgroups(moduli)
    candidates = _cyclic_subgroup_numerators(moduli)
    zero = tuple(0 for _ in moduli)
    for rows in decks:
        if rows is not None:
            # The rows define an automorphism of the group.
            images = {_apply_rows(x, rows, moduli) for g in subgroups for x in g}
            assert len(images) == len({x for g in subgroups for x in g})
        for _ in range(15):
            good = {c for c in candidates if rng.random() < 0.7}
            passes = lambda x: _canonical_numerators(x, moduli) in good
            order = len(set(itertools.product(*[range(m) for m in moduli])))
            for target in sorted({len(g) for g in subgroups if 1 < len(g) < order}):
                accept_element = rng.choice(candidates)
                for accept in (None, lambda g: accept_element not in g):
                    expected = any(
                        len(g) == target
                        and all(passes(x) for x in g if x != zero)
                        and (rows is None or all(_apply_rows(x, rows, moduli) in g for x in g))
                        and (accept is None or accept(g))
                        for g in subgroups
                    )
                    group, generators, nodes = _search_subgroup(
                        moduli, target, passes, candidates, rows, accept
                    )
                    assert (group is not None) == expected
                    assert nodes >= 1
                    if group is not None:
                        assert group in subgroups and len(group) == target
                        assert all(passes(x) for x in group if x != zero)
                        assert set(generators) <= group
                        if rows is not None:
                            assert all(_apply_rows(x, rows, moduli) in group for x in group)


def test_canonical_numerators_pick_the_least_unit_multiple():
    assert _canonical_numerators((3, 1), (4, 2)) == (1, 1)
    assert _canonical_numerators((6,), (9,)) == (3,)
    assert _canonical_numerators((0, 2), (4, 4)) == (0, 2)
    with pytest.raises(ValueError, match="trivial"):
        _canonical_numerators((0, 0), (4, 2))
    # Z/4 x Z/2 has three subgroups of order two and two cyclic ones of order four.
    assert _cyclic_subgroup_numerators((4, 2)) == [(0, 1), (2, 0), (2, 1), (1, 0), (1, 1)]


def test_too_large_characters_are_never_tested():
    """Z/9: the only subgroup of order three is <3>; <1> is pruned unevaluated."""
    asked = []

    def passes(x):
        asked.append(_canonical_numerators(x, (9,)))
        return True

    group, generators, _ = _search_subgroup(
        (9,), 3, passes, _cyclic_subgroup_numerators((9,))
    )
    assert group == frozenset({(0,), (3,), (6,)}) and generators == ((3,),)
    assert set(asked) == {(3,)}


def test_subgroup_search_honours_the_node_limit():
    moduli = (4, 4)
    with pytest.raises(_SearchLimitReached):
        _search_subgroup(moduli, 16, lambda x: True, _cyclic_subgroup_numerators(moduli), limit=1)


# ----------------------------------------------------------------------
# The deck action on numerators
# ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "knot, n, prime",
    [
        (Knot.torus_knot(3, 4), 3, 2),
        (Knot.torus_knot(2, 9) + Knot.torus_knot(2, 3), 4, 3),
        (Knot.iterated_torus_knot([(2, 3), (2, 9)]), 4, 3),
    ],
)
def test_numerator_matrix_matches_character_translation(knot, n, prime):
    space = _space(knot, n, prime)
    deck = deck_action(space.homology)
    rows = deck.numerator_matrix(space)
    moduli = tuple(int(prime ** e) for e in space.exponents)
    level = space.exponent
    for x in itertools.islice(itertools.product(*[range(m) for m in moduli]), 200):
        character = space.character([Integer(k) for k in x], level=level)
        translate = deck.translate_character(character)
        assert space.numerators(translate, level=level) == _apply_rows(x, rows, moduli)
    with pytest.raises(TypeError):
        deck.numerator_matrix("space")


# ----------------------------------------------------------------------
# The note's examples
# ----------------------------------------------------------------------

def test_t29_needs_only_the_order_three_character():
    """Section 6, "Higher exponents": the faithful character is never tested."""
    table = _table(Knot.torus_knot(2, 9), 2, 3)
    result = search_passing_subgroup(table)
    assert isinstance(result, SubgroupSearchResult)
    assert result.obstructed and result.failing_subgroups == ((3,),)
    assert result.passing_subgroups == () and table.evaluations == 1
    assert result.total_subgroups == 2
    assert result.reason == "no invariant subgroup of order 3^1 has every character passing"


def test_t34_survives_on_the_two_torsion():
    """Degree three: A[2] is invariant and passes; no order-four character is needed."""
    table = _table(Knot.torus_knot(3, 4), 3, 2)
    result = search_passing_subgroup(table)
    assert not result.obstructed and result.witness == ((0, 2),)
    assert result.passing_subgroups == ((0, 2), (2, 0), (2, 2))
    assert result.failing_subgroups == () and result.total_subgroups == 9
    plain = search_passing_subgroup(table, invariant=False)
    assert plain.witness == ((0, 2), (2, 0))


def test_order_four_characters_count_in_the_exact_search():
    """Section 7: the character (1, 1) of order four fails although its double passes."""
    table = _table(Knot.torus_knot(3, 4), 3, 2)
    space = table.space
    assert not table.passes(space.character([1, 1], level=2))
    assert table.passes(space.character([2, 2], level=2))


# ----------------------------------------------------------------------
# A new obstruction and soundness
# ----------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1], ids=["T(2,3)#T(3,4)", "T(2,3)#-T(3,4)"])
def test_exact_search_obstructs_where_subspaces_pass(sign):
    """H_2 = (Z/2)^2 + (Z/4)^2 in degree three, kappa = 3. A passing invariant
    plane of order-two characters exists, but the deck action makes H_2 a
    Z[omega]-module, so invariant subgroups have order 4^k and none has
    order 2^3: there is no invariant metabolizer."""
    T34 = Knot.torus_knot(3, 4)
    knot = Knot.torus_knot(2, 3) + (T34 if sign == 1 else -T34)
    table = _table(knot, 3, 2)
    assert not search_passing_subspace(table).obstructed
    search = search_passing_subgroup(table)
    assert search.obstructed and not search.candidates_exist
    assert search.passing_subgroups == search.failing_subgroups == ()
    assert search.reason == (
        "no invariant subgroup of order 2^3 exists, so H_1 has no invariant metabolizer"
    )
    # The driver now sees this before any search: H_2 is one self-dual block
    # over F_4 of odd length 3 (plan Step 12).
    result = twisted_sliceness_obstruction(knot, 3, exact_subgroups=True)
    record = result.record(2)
    assert record.obstructed and record.subgroup_search is None
    assert record.odd_blocks == (("t^2 + t + 1", 3),) and record.evaluations == 0
    assert result.verify()


@pytest.mark.parametrize("sign", [1, -1], ids=["C(2,9)#T(4,9)", "C(2,9)#-T(4,9)"])
def test_order_nine_characters_obstruct_where_subspaces_pass(sign):
    """Degree two, C = the (2,9)-cable of the trefoil: H_3 = (Z/9)^2, kappa = 2.
    The order-three characters (3,3) and (3,6) pass, so the subspace search
    finds a passing invariant line. But every subgroup of order 9 contains a
    failing character: either one of order nine, or the order-three character
    (3,0). Unlike the T(2,3) # T(3,4) case, invariant subgroups of the right
    order exist; the obstruction comes from the twisted orders."""
    T49 = Knot.torus_knot(4, 9)
    knot = Knot.iterated_torus_knot([(2, 3), (2, 9)]) + (T49 if sign == 1 else -T49)
    homology = BranchedCoverHomology(knot, 2)
    assert list(homology.all_invariant_factors) == [9, 9]
    table = _table(knot, 2, 3)
    subspace = search_passing_subspace(table)
    assert not subspace.obstructed and subspace.witness == ((1, 1),)
    search = search_passing_subgroup(table)
    assert search.obstructed and search.candidates_exist
    assert search.passing_subgroups == ((3, 3), (3, 6))
    assert search.failing_subgroups == (
        (0, 1), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
        (1, 7), (1, 8), (3, 0),
    )
    assert search.total_subgroups == 16
    assert search.reason == "no invariant subgroup of order 3^2 has every character passing"
    assert twisted_sliceness_obstruction(knot, 2, rigid=False).verdict == "inconclusive"
    result = twisted_sliceness_obstruction(knot, 2, exact_subgroups=True, rigid=False)
    record = result.record(3)
    assert result.is_obstructed and result.obstructing_primes == (3,)
    assert record.subgroup_search.candidates_exist
    assert len(record.subgroup_certificates) == 12
    assert result.verify()
    # By default the block search of Step 13 decides it, with the same verdicts.
    result = twisted_sliceness_obstruction(knot, 2)
    record = result.record(3)
    assert result.is_obstructed and record.subgroup_search is None
    assert record.block_search.obstructed and record.block_search.uses_rigidity
    assert record.block_search.failing_subgroups == search.failing_subgroups
    assert len(record.block_certificates) == 12
    assert result.verify()


def test_verify_rejects_a_forged_subgroup_obstruction():
    knot = Knot.torus_knot(2, 9)
    result = twisted_sliceness_obstruction(knot + (-knot), 2, exact_subgroups=True, rigid=False)
    record = result.record(3)
    assert record.subgroup_search.witness is not None
    forged_search = dataclasses.replace(record.subgroup_search, witness=None)
    forged = dataclasses.replace(record, subgroup_search=forged_search, obstructed=True)
    forged_result = dataclasses.replace(result, primes=(forged,), verdict="obstructed")
    with pytest.raises(ValueError, match="passing subgroup exists"):
        forged_result.verify()


@pytest.mark.parametrize(
    "knot, degrees",
    [
        (Knot.torus_knot(2, 9), (2, 4)),
        (Knot.torus_knot(2, 25), (2,)),
        (Knot.torus_knot(2, 27), (2,)),
        (Knot.torus_knot(3, 4), (3,)),
        (Knot.iterated_torus_knot([(2, 3), (2, 9)]), (2, 4)),
    ],
    ids=["T(2,9)", "T(2,25)", "T(2,27)", "T(3,4)", "T(2,3;2,9)"],
)
def test_k_sharp_minus_k_survives_the_exact_search(knot, degrees):
    for n in degrees:
        result = twisted_sliceness_obstruction(
            knot + (-knot), n, exact_subgroups=True, rigid=False
        )
        assert result.verdict == "inconclusive"
        searched = [r for r in result.primes if r.subgroup_search is not None]
        assert searched
        for record in searched:
            assert record.subgroup_search.complete and record.subgroup_search.witness
        # The block search of Step 13 subsumes Step 7 and survives as well.
        result = twisted_sliceness_obstruction(knot + (-knot), n, exact_subgroups=True)
        assert result.verdict == "inconclusive"
        assert all(r.subgroup_search is None for r in result.primes)
        for record in result.primes:
            if record.block_search is not None:
                assert record.block_search.complete and record.block_search.witness


def test_exact_search_runs_only_for_higher_exponents():
    knot = Knot.torus_knot(2, 5)
    result = twisted_sliceness_obstruction(knot + (-knot), 2, exact_subgroups=True)
    assert result.record(5).subgroup_search is None
    off = twisted_sliceness_obstruction(Knot.torus_knot(3, 4), 3)
    assert off.record(2).subgroup_search is None


def test_exact_search_validation():
    with pytest.raises(TypeError, match="exact_subgroups"):
        twisted_sliceness_obstruction(Knot.torus_knot(3, 4), 3, exact_subgroups=1)
    table = _table(Knot.torus_knot(3, 4), 3, 2)
    with pytest.raises(TypeError, match="VerdictTable"):
        search_passing_subgroup(table.space)
    with pytest.raises(ValueError, match="limit"):
        search_passing_subgroup(table, limit=0)
    bare = VerdictTable(table.space, SurgeryOrderCache(3))
    with pytest.raises(ValueError, match="deck action"):
        search_passing_subgroup(bare)
    incomplete = search_passing_subgroup(table, limit=1)
    assert not incomplete.complete and not incomplete.obstructed
    assert incomplete.reason == "subgroup search limit reached"
