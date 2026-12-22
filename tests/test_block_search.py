"""The block search with the rigidity filter (plan Step 13).

A candidate Xi of order q^kappa is kept only if type(Xi_u) equals
type(C_(-u)/Xi_(-u)) for every block u of the deck action: the condition
for Ann(Xi) to be a metabolizer of some invariant linking form. The filter
is sound for every form. On elementary blocks it is exact: it accepts Xi
exactly when Ann(Xi) is a Lagrangian of some invariant nonsingular form,
which these tests check by enumerating all such forms over GF(q).
"""

import dataclasses
import itertools
import random

import pytest
from sage.all import GF, Integer, MatrixSpace, matrix

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SubgroupSearchResult,
    SurgeryOrderCache,
    VerdictTable,
    deck_action,
    primary_blocks,
    primary_character_spaces,
    search_passing_block_subgroup,
    search_passing_subgroup,
    search_passing_subspace,
    twisted_sliceness_obstruction,
)
from gaknot.invariants.finite_characters import _element_numerator_matrix
from gaknot.invariants.twisted_sliceness import (
    _RigidityFilter,
    _block_candidates,
    _block_search,
    _canonical_numerators,
    _cyclic_subgroup_numerators,
    _search_subgroup,
)


T = Knot.torus_knot


def _setup(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    deck = deck_action(homology)
    return space, deck, primary_blocks(space, deck)


def _invariant_character_groups(space, deck, blocks=None):
    """Every deck-invariant subgroup of characters of order q^kappa.

    With ``blocks``, the subgroups are built from cyclic subgroups inside
    single blocks, which is faster and finds the same subgroups (see
    test_block_candidates_generate_every_invariant_subgroup).
    """
    moduli = tuple(int(space.prime ** e) for e in space.exponents)
    found = []

    def collect(group):
        found.append(group)
        return False

    candidates = (
        _cyclic_subgroup_numerators(moduli) if blocks is None
        else _block_candidates(blocks, moduli)
    )
    _search_subgroup(
        moduli, int(space.prime ** space.half_rank), lambda x: True,
        candidates, deck.numerator_matrix(space), collect, 10**7,
    )
    return found


def _invariant_forms(space, deck):
    """Every invariant nonsingular symmetric form on an elementary H_q, in numerator coordinates."""
    q = int(space.prime)
    field = GF(q)
    r = space.rank
    A = matrix(field, _element_numerator_matrix(space, deck))
    slots = [(i, j) for i in range(r) for j in range(i, r)]
    basis = []
    for i, j in slots:
        E = matrix(field, r, r)
        E[i, j] = E[j, i] = 1
        basis.append(E)
    # Solve A^T B A = B on symmetric matrices.
    rows = []
    for a, b in slots:
        rows.append([(A.transpose() * E * A - E)[a, b] for E in basis])
    kernel = matrix(field, rows).right_kernel()
    forms = []
    for coefficients in kernel:
        B = sum((c * E for c, E in zip(coefficients, basis)), matrix(field, r, r))
        if B.det() != 0:
            forms.append(B)
    return forms


def _annihilator_basis(space, group):
    """A basis of Ann(Xi) in F_q-numerator coordinates of elements."""
    q = int(space.prime)
    field = GF(q)
    factors = [Integer(d) for d in space.homology.all_invariant_factors]
    weights = [factors[i] // q for i in space.indices]
    rows = [[field(k * w) for k, w in zip(x, weights)] for x in group if any(x)]
    if not rows:
        return matrix(field, space.rank, space.rank, 1)
    return matrix(field, rows).right_kernel_matrix().transpose()


ELEMENTARY = [
    (T(2, 7) + T(2, 7), 7, 2),
    (T(2, 7), 7, 2),
    (T(2, 3) + T(2, 3), 3, 2),
    (T(4, 5) + T(2, 5), 4, 5),
    (T(2, 5) + (-T(2, 5)), 2, 5),
]
SMALL = [
    (T(2, 3) + T(2, 3), 3, 2),
    (T(2, 7), 7, 2),
    (T(4, 5) + T(2, 5), 4, 5),
    (T(2, 5) + (-T(2, 5)), 2, 5),
    (T(3, 4) + (-T(3, 4)), 3, 2),
    (Knot.iterated_torus_knot([(2, 3), (2, 9)]) + T(4, 9), 2, 3),
]


@pytest.mark.parametrize("knot, n, prime", SMALL, ids=[f"{k}-n{n}" for k, n, _ in SMALL])
def test_block_candidates_generate_every_invariant_subgroup(knot, n, prime):
    """An invariant Xi is the sum of its block parts Xi ∩ C_u, so cyclic
    subgroups inside single blocks generate it."""
    space, deck, blocks = _setup(knot, n, prime)
    full = _invariant_character_groups(space, deck)
    restricted = _invariant_character_groups(space, deck, blocks)
    assert set(full) == set(restricted) and len(full) == len(set(full))


@pytest.mark.parametrize("knot, n, prime", ELEMENTARY, ids=[f"{k}-n{n}" for k, n, _ in ELEMENTARY])
def test_rigidity_filter_is_exact_on_elementary_blocks(knot, n, prime):
    space, deck, blocks = _setup(knot, n, prime)
    assert space.exponent == 1
    rigidity = _RigidityFilter(space, blocks)
    forms = _invariant_forms(space, deck)
    assert forms
    groups = _invariant_character_groups(space, deck, blocks)
    accepted = 0
    for group in groups:
        L = _annihilator_basis(space, group)
        lagrangian = any((L.transpose() * B * L).is_zero() for B in forms)
        assert rigidity.accept(group) == lagrangian, sorted(group)
        accepted += lagrangian
    assert accepted > 0


def test_filter_rejects_unbalanced_dual_pairs():
    """T(4,5) # T(2,5), degree 4, q = 5: a singular block of length 2 and the
    dual pair t + 2, t + 3 of length 1 each. Of the invariant subgroups of
    order 25, those using the whole singular block, or one line in each block
    of the pair, cannot annihilate a metabolizer."""
    space, deck, blocks = _setup(T(4, 5) + T(2, 5), 4, 5)
    rigidity = _RigidityFilter(space, blocks)
    groups = _invariant_character_groups(space, deck)
    lengths = []
    for group in groups:
        parts = tuple(len({b.project_character(x) for x in group}) for b in blocks)
        lengths.append((parts, rigidity.accept(group)))
    assert {p for p, ok in lengths if ok} == {(5, 5, 1), (5, 1, 5)}
    assert {p for p, ok in lengths if not ok} == {(25, 1, 1), (1, 5, 5)}


GROUPS = SMALL


@pytest.mark.parametrize("knot, n, prime", GROUPS, ids=[f"{k}-n{n}" for k, n, _ in GROUPS])
def test_block_search_agrees_with_brute_force(knot, n, prime):
    space, deck, blocks = _setup(knot, n, prime)
    moduli = tuple(int(space.prime ** e) for e in space.exponents)
    rigidity = _RigidityFilter(space, blocks)
    groups = [g for g in _invariant_character_groups(space, deck) if rigidity.accept(g)]
    candidates = _block_candidates(blocks, moduli)
    rng = random.Random(sum(moduli) + n)
    keys = sorted({_canonical_numerators(x, moduli) for g in groups for x in g if any(x)})
    zero = tuple(0 for _ in moduli)
    for trial in range(12):
        good = {k for k in keys if rng.random() < (0.5 if trial % 2 else 0.85)}
        passes = lambda x: _canonical_numerators(x, moduli) in good
        expected = any(all(passes(x) for x in g if x != zero) for g in groups)
        group, generators, nodes, found_candidates = _block_search(
            space, blocks, deck.numerator_matrix(space), passes, 10**6
        )
        assert found_candidates == candidates
        assert (group is not None) == expected
        if group is not None:
            assert group in groups


@pytest.mark.parametrize("knot, n, prime", GROUPS, ids=[f"{k}-n{n}" for k, n, _ in GROUPS])
def test_block_search_is_at_least_as_strong_as_the_other_searches(knot, n, prime):
    space, deck, blocks = _setup(knot, n, prime)
    table = VerdictTable(space, SurgeryOrderCache(n), deck)
    rigid = search_passing_block_subgroup(table, blocks)
    plain = search_passing_subgroup(table)
    subspace = search_passing_subspace(table)
    assert isinstance(rigid, SubgroupSearchResult) and rigid.uses_rigidity
    assert rigid.complete and plain.complete and subspace.complete
    if subspace.obstructed or plain.obstructed:
        assert rigid.obstructed
    if rigid.witness is not None:
        assert plain.witness is not None and subspace.witness is not None


def test_cable_sum_is_decided_by_the_block_search():
    """Degree two: the exact search's obstruction of C(2,9) # T(4,9) at q = 3
    (order-nine characters) is reached by default, and verify() reruns the
    block search."""
    knot = Knot.iterated_torus_knot([(2, 3), (2, 9)]) + T(4, 9)
    result = twisted_sliceness_obstruction(knot, 2)
    record = result.record(3)
    assert result.is_obstructed and record.block_search.obstructed
    assert record.reason == (
        "no invariant subgroup of order 3^2 that can annihilate a metabolizer "
        "has every character passing"
    )
    assert [key for key, _ in record.block_certificates] == list(record.block_search.failing_subgroups)
    assert result.verify()


def test_rigid_records_and_options():
    result = twisted_sliceness_obstruction(T(3, 4), 3)
    record = result.record(2)
    assert record.block_search.witness == ((0, 2),)
    assert record.reason == (
        "an invariant subgroup of order 2^2 that can annihilate a metabolizer "
        "has every character passing"
    )
    assert twisted_sliceness_obstruction(T(3, 4), 3, rigid=False).record(2).block_search is None
    # Without invariance there are no blocks to use.
    assert twisted_sliceness_obstruction(
        T(3, 4), 3, require_invariance=False
    ).record(2).block_search is None
    with pytest.raises(TypeError, match="rigid"):
        twisted_sliceness_obstruction(T(3, 4), 3, rigid=1)


def test_elementary_single_block_witness_skips_the_block_search(tmp_path):
    path = tmp_path / "log.txt"
    result = twisted_sliceness_obstruction(T(2, 5) + (-T(2, 5)), 2, log_path=str(path))
    assert result.record(5).block_search is None and not result.is_obstructed
    assert "block search skipped: the subspace witness already satisfies" in path.read_text()


def test_block_search_validation():
    space, deck, blocks = _setup(T(3, 4), 3, 2)
    table = VerdictTable(space, SurgeryOrderCache(3), deck)
    with pytest.raises(TypeError):
        search_passing_block_subgroup(space, blocks)
    with pytest.raises(TypeError):
        search_passing_block_subgroup(table, [1])
    with pytest.raises(ValueError, match="deck action"):
        search_passing_block_subgroup(VerdictTable(space, SurgeryOrderCache(3)), blocks)
    with pytest.raises(ValueError, match="limit"):
        search_passing_block_subgroup(table, blocks, limit=0)
    other_space, _, other_blocks = _setup(T(2, 5) + (-T(2, 5)), 2, 5)
    with pytest.raises(ValueError, match="do not belong"):
        search_passing_block_subgroup(table, other_blocks)


def test_verify_rejects_a_forged_block_obstruction():
    result = twisted_sliceness_obstruction(T(3, 4) + (-T(3, 4)), 3)
    record = result.record(2)
    assert record.block_search.witness is not None
    forged_search = dataclasses.replace(record.block_search, witness=None)
    forged = dataclasses.replace(record, block_search=forged_search, obstructed=True)
    forged_result = dataclasses.replace(result, primes=(forged,), verdict="obstructed")
    with pytest.raises(ValueError, match="passing block subgroup exists"):
        forged_result.verify()
