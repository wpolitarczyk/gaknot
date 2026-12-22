"""Search for a passing subspace without a linking matrix (plan Step 6).

Corollary 5 of notes/ga-twisted-sliceness.tex: if the knot is slice, the
order-q characters vanishing on an invariant metabolizer form a deck
invariant subspace of dimension at least ceil(kappa/e) all of whose lines
pass the square test. The prime is obstructed when no such subspace exists.
"""

import itertools
import random

import pytest
from sage.all import GF, VectorSpace, random_matrix

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SubspaceSearchResult,
    SurgeryOrderCache,
    VerdictTable,
    deck_action,
    primary_character_spaces,
    projective_points,
    search_passing_subspace,
)
from gaknot.invariants.twisted_sliceness import (
    _SearchLimitReached,
    _line_tuples,
    _normalized_line,
    _search_subspace,
)


def _cable(l):
    return Knot.iterated_torus_knot([(2, 3), (2, l)])


def _hkl():
    """J = C_13 # T(2,15) # -C_15 # -T(2,13)."""
    return _cable(13) + Knot.torus_knot(2, 15) + (-_cable(15)) + (-Knot.torus_knot(2, 13))


def _results(knot, n, *, invariant=True, limit=10**5):
    """Return the search result of every primary part, keyed by prime."""
    homology = BranchedCoverHomology(knot, n)
    cache, deck = SurgeryOrderCache(n), deck_action(homology)
    results = {}
    for space in primary_character_spaces(homology):
        table = VerdictTable(space, cache, deck)
        results[space.prime] = search_passing_subspace(
            table, invariant=invariant, limit=limit
        )
    return results


def _single(knot, n, prime, **kwargs):
    return _results(knot, n, **kwargs)[prime]


# ----------------------------------------------------------------------
# The search core against brute force
# ----------------------------------------------------------------------

def _lines(q, r):
    return [
        v for v in itertools.product(range(q), repeat=r)
        if any(v) and next(x for x in v if x) == 1
    ]


def _all_lines_pass(subspace, passing, q):
    return all(
        _normalized_line([int(x) for x in w], q) in passing
        for w in subspace if not w.is_zero()
    )


def _brute_force(q, r, passing, target, dual, maximum=None):
    V = VectorSpace(GF(q), r)
    for k in range(target, (r if maximum is None else maximum) + 1):
        for W in V.subspaces(k):
            if dual is not None and any(b * dual not in W for b in W.basis()):
                continue
            if _all_lines_pass(W, passing, q):
                return True
    return False


@pytest.mark.parametrize("q, r", [(2, 3), (2, 4), (3, 2), (3, 3), (5, 2)])
def test_search_agrees_with_brute_force(q, r):
    """Completeness: a witness exists exactly when some subspace qualifies."""
    rng = random.Random(1000 * q + r)
    lines = _lines(q, r)
    for _ in range(12):
        density = rng.choice([0.3, 0.6, 0.85, 1.0])
        passing = {line for line in lines if rng.random() < density}
        for target in range(1, r + 1):
            for invariant in (False, True):
                dual = None
                if invariant:
                    dual = random_matrix(GF(q), r, r)
                    while not dual.is_invertible():
                        dual = random_matrix(GF(q), r, r)
                witness, nodes = _search_subspace(q, r, passing, target, dual)
                assert (witness is not None) == _brute_force(q, r, passing, target, dual)
                assert nodes >= 1
                if witness is not None:
                    assert witness.dimension() >= target
                    assert _all_lines_pass(witness, passing, q)
                    if dual is not None:
                        assert all(b * dual in witness for b in witness.basis())


def _random_dual(q, r):
    dual = random_matrix(GF(q), r, r)
    while not dual.is_invertible():
        dual = random_matrix(GF(q), r, r)
    return dual


@pytest.mark.parametrize("q, r", [(2, 3), (2, 4), (3, 2), (3, 3), (5, 2), (2, 1)])
def test_line_tuples_are_the_sorted_normalized_lines(q, r):
    assert _line_tuples(q, r) == sorted(_lines(q, r))


def test_line_tuples_follow_projective_points():
    for knot, n, prime in [(_hkl(), 2, 13), (Knot.torus_knot(2, 5) + (-Knot.torus_knot(2, 5)), 5, 2)]:
        (space,) = [
            s for s in primary_character_spaces(BranchedCoverHomology(knot, n)) if s.prime == prime
        ]
        points = [tuple(int(x) for x in v) for v in projective_points(space)]
        assert _line_tuples(space.prime, space.rank) == points


@pytest.mark.parametrize("q, r", [(2, 4), (3, 3), (5, 2)])
def test_lazy_search_matches_the_eager_search(q, r):
    """Same witness and node count; verdicts are asked only for reached lines."""
    rng = random.Random(7 * q + r)
    lines = _lines(q, r)
    for _ in range(12):
        density = rng.choice([0.3, 0.6, 0.85, 1.0])
        passing = {line for line in lines if rng.random() < density}
        for target in range(1, r + 1):
            for invariant in (False, True):
                dual = _random_dual(q, r) if invariant else None
                asked = []

                def verdict(line):
                    asked.append(line)
                    return line in passing

                eager = _search_subspace(q, r, passing, target, dual)
                lazy = _search_subspace(
                    q, r, verdict, target, dual, candidates=_line_tuples(q, r)
                )
                assert lazy == eager
                if lazy[0] is None:
                    # From the empty subspace every line is tried.
                    assert set(asked) == set(lines)
                else:
                    assert set(asked) <= set(lines)


@pytest.mark.parametrize("q, r", [(2, 4), (3, 3)])
def test_failures_met_by_a_lazy_search_certify_its_answer(q, r):
    """Counting every unasked line as passing gives the same negative answer."""
    rng = random.Random(11 * q + r)
    lines = _lines(q, r)
    for _ in range(20):
        passing = {line for line in lines if rng.random() < 0.7}
        for target in range(1, r + 1):
            dual = _random_dual(q, r)
            asked = {}

            def verdict(line):
                asked[line] = line in passing
                return asked[line]

            witness, _ = _search_subspace(
                q, r, verdict, target, dual, candidates=_line_tuples(q, r)
            )
            if witness is not None:
                continue
            failing = {line for line, ok in asked.items() if not ok}
            rerun, _ = _search_subspace(q, r, set(lines) - failing, target, dual)
            assert rerun is None


def test_lazy_search_needs_candidates():
    with pytest.raises(ValueError, match="candidate"):
        _search_subspace(2, 2, lambda line: True, 1)


@pytest.mark.parametrize("q, r", [(2, 4), (3, 3), (2, 5)])
def test_dimension_cap_agrees_with_brute_force(q, r):
    """Subspaces above ``maximum`` are not witnesses, even if invariant and passing."""
    rng = random.Random(31 * q + r)
    lines = _lines(q, r)
    for _ in range(10):
        passing = {line for line in lines if rng.random() < 0.8}
        dual = _random_dual(q, r)
        for target in range(1, r + 1):
            for maximum in range(target, r + 1):
                witness, _ = _search_subspace(q, r, passing, target, dual, maximum=maximum)
                expected = _brute_force(q, r, passing, target, dual, maximum)
                assert (witness is not None) == expected
                if witness is not None:
                    assert target <= witness.dimension() <= maximum


def test_no_passing_lines_needs_one_node():
    witness, nodes = _search_subspace(3, 2, set(), 1)
    assert witness is None and nodes == 1


def test_search_core_honours_the_node_limit():
    passing = set(_lines(2, 4))
    with pytest.raises(_SearchLimitReached):
        _search_subspace(2, 4, passing, 4, limit=2)
    witness, _ = _search_subspace(2, 4, passing, 4, limit=10)
    assert witness.dimension() == 4


def test_normalized_line_rejects_zero():
    assert _normalized_line([0, 2, 4], 5) == (0, 1, 2)
    with pytest.raises(ValueError, match="zero vector"):
        _normalized_line([0, 0], 3)


# ----------------------------------------------------------------------
# The note's examples
# ----------------------------------------------------------------------

def test_hkl_is_obstructed_at_three():
    """Section 8: all four order-three lines fail, so J is not slice."""
    homology = BranchedCoverHomology(_hkl(), 2)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == 3]
    table = VerdictTable(space, SurgeryOrderCache(2), deck_action(homology))
    result = search_passing_subspace(table)
    assert isinstance(result, SubspaceSearchResult)
    assert (result.rank, result.half_rank, result.exponent) == (2, 1, 1)
    assert result.target_dimension == 1 and result.invariant
    assert result.complete and result.witness is None and result.obstructed
    assert result.passing_lines == ()
    assert result.failing_lines == ((0, 1), (1, 0), (1, 1), (1, 2))
    assert result.reason == "every order-3 character fails the square test"
    # The deck action is -1, so every line is its own orbit.
    assert table.evaluations == 4


def test_hkl_is_also_obstructed_at_five_and_thirteen():
    """Computed regression: the primes 5 and 13 of J obstruct as well."""
    results = _results(_hkl(), 2)
    assert sorted(results) == [3, 5, 13]
    assert all(r.obstructed for r in results.values())
    assert len(results[5].failing_lines) == 6 and len(results[13].failing_lines) == 14


def test_t29_is_obstructed():
    """Section 7: the order-three character of T(2,9) has order Phi_9."""
    result = _single(Knot.torus_knot(2, 9), 2, 3)
    assert (result.rank, result.half_rank, result.exponent) == (1, 1, 2)
    assert result.target_dimension == 1
    assert result.obstructed and result.failing_lines == ((1,),)


def test_no_invariant_subspace_of_dimension_kappa_obstructs():
    """Degree three makes H_2 an F_4-module: invariant subspaces have even
    dimension. For T(2,3) # T(2,3) # T(2,3), kappa = 3, so no invariant
    metabolizer exists, and no square verdict is needed."""
    trefoil = Knot.torus_knot(2, 3)
    homology = BranchedCoverHomology(trefoil + trefoil + trefoil, 3)
    (space,) = primary_character_spaces(homology)
    table = VerdictTable(space, SurgeryOrderCache(3), deck_action(homology))
    result = search_passing_subspace(table)
    assert (result.rank, result.half_rank, result.target_dimension) == (6, 3, 3)
    assert result.obstructed and not result.candidates_exist
    assert table.evaluations == 0 and result.failing_lines == ()
    assert result.reason == (
        "no invariant subspace of dimension between 3 and 3 exists, "
        "so H_1 has no invariant metabolizer"
    )
    # Without invariance a passing three-dimensional subspace exists.
    assert not search_passing_subspace(table, invariant=False).obstructed


def test_t34_needs_the_whole_space_when_invariant():
    """Degree three: the three order-two lines are one deck orbit and pass.

    kappa = e = 2, so a single passing line suffices without invariance,
    but no line is deck invariant and the witness is the whole F_2^2.
    """
    knot = Knot.torus_knot(3, 4)
    invariant = _single(knot, 3, 2)
    assert (invariant.half_rank, invariant.exponent, invariant.target_dimension) == (2, 2, 1)
    assert len(invariant.passing_lines) == 3 and not invariant.obstructed
    assert invariant.witness == ((1, 0), (0, 1))
    assert invariant.reason == "an invariant subspace of dimension 2 passes"
    plain = _single(knot, 3, 2, invariant=False)
    assert len(plain.witness) == 1 and not plain.obstructed
    assert plain.reason == "a subspace of dimension 1 passes"


def test_search_evaluates_lines_lazily():
    """T(3,5) # -T(3,5) in degree five: a witness among 3280 lines needs few verdicts."""
    knot = Knot.torus_knot(3, 5)
    result = _single(knot + (-knot), 5, 3)
    assert result.total_lines == 3280 and not result.obstructed
    assert len(result.passing_lines) + len(result.failing_lines) < 200


def test_obstructed_search_evaluates_every_line():
    result = _single(_hkl(), 2, 13)
    assert result.obstructed and result.total_lines == 14
    assert len(result.failing_lines) == 14


@pytest.mark.parametrize(
    "knot",
    [Knot.torus_knot(2, 5), Knot.torus_knot(2, 7), _cable(13)],
    ids=["T(2,5)", "T(2,7)", "C_13"],
)
def test_ribbon_controls_pass_on_the_diagonal(knot):
    """C # -C is ribbon; the diagonal line spans a passing metabolizer."""
    (prime,) = [p for p in _results(knot + (-knot), 2)]
    result = _single(knot + (-knot), 2, prime)
    assert not result.obstructed and result.witness == ((1, 1),)
    assert (1, 1) in result.passing_lines


# ----------------------------------------------------------------------
# Soundness: K # -K is ribbon, so it is never obstructed
# ----------------------------------------------------------------------

_SOUNDNESS = [
    (Knot.torus_knot(2, 3), (2, 3, 4)),
    (Knot.torus_knot(2, 5), (2, 4, 5)),
    (Knot.torus_knot(3, 4), (2, 3, 4)),
    (Knot.torus_knot(3, 5), (3, 5)),
    (_cable(5), (2, 3, 4, 5)),
]


@pytest.mark.parametrize(
    "knot, n",
    [(knot, n) for knot, degrees in _SOUNDNESS for n in degrees],
    ids=lambda value: str(value) if isinstance(value, int) else None,
)
def test_k_sharp_minus_k_is_never_obstructed(knot, n):
    """A wrong deck matrix, field embedding or cache would show up here."""
    results = _results(knot + (-knot), n)
    assert results
    for result in results.values():
        assert result.complete and not result.obstructed
        assert len(result.witness) >= result.target_dimension


# ----------------------------------------------------------------------
# Limits and validation
# ----------------------------------------------------------------------

def test_search_limit_gives_an_incomplete_result():
    knot = Knot.torus_knot(3, 4)
    result = _single(knot + (-knot), 4, 3, limit=2)
    assert not result.complete and not result.obstructed
    assert result.witness is None and result.nodes == 2
    assert result.reason == "search limit reached"
    assert _single(knot + (-knot), 4, 3).complete


def test_search_validates_its_arguments():
    homology = BranchedCoverHomology(_hkl(), 2)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == 3]
    bare = VerdictTable(space, SurgeryOrderCache(2))
    with pytest.raises(TypeError, match="VerdictTable"):
        search_passing_subspace(space)
    with pytest.raises(ValueError, match="deck action"):
        search_passing_subspace(bare)
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="limit"):
            search_passing_subspace(bare, invariant=False, limit=limit)
    assert search_passing_subspace(bare, invariant=False).obstructed


def test_nonsquare_order_is_refused():
    """|H_q| not a square already rules out a metabolizer; callers report it."""
    homology = BranchedCoverHomology(Knot.torus_knot(2, 3), 2)
    (space,) = primary_character_spaces(homology)
    table = VerdictTable(space, SurgeryOrderCache(2), deck_action(homology))
    with pytest.raises(ValueError):
        search_passing_subspace(table)
