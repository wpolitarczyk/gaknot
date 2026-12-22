"""The linking-form filter of the twisted sliceness search (plan Step 8).

Theorem 1 of notes/ga-twisted-sliceness.tex asks for a deck-invariant
metabolizer L of the linking form. Without the form, the search only
knows |L| (Corollary 5). With a supplied form, a candidate character group
Xi must also have an isotropic annihilator of order q^kappa, which recovers
L by finite duality (Section 6). gaknot does not compute linking forms of
GA-knots, so every obstruction that uses one is conditional on the form.
"""

import dataclasses
import itertools

import pytest
from sage.all import QQ, Integer

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    StructuralLinkingForm,
    SurgeryOrderCache,
    VerdictTable,
    deck_action,
    primary_character_spaces,
    search_passing_subgroup,
    twisted_sliceness_obstruction,
)
from gaknot.invariants.twisted_sliceness import _add, _cyclic_subgroup_numerators


T23 = Knot.torus_knot(2, 3)
T25 = Knot.torus_knot(2, 5)
T34 = Knot.torus_knot(3, 4)
RIBBON = T25 + (-T25)


def _space(homology, prime):
    (space,) = [s for s in primary_character_spaces(homology) if s.prime == prime]
    return space


def _numerator_elements(space):
    moduli = [space.prime ** e for e in space.exponents]
    return moduli, list(itertools.product(*[range(m) for m in moduli]))


def _closure(generators, factors):
    zero = tuple(0 for _ in factors)
    group = {zero}
    frontier = [zero]
    while frontier:
        x = frontier.pop()
        for g in generators:
            y = tuple((a + b) % d for a, b, d in zip(x, g, factors))
            if y not in group:
                group.add(y)
                frontier.append(y)
    return group


def _invariant_forms(homology):
    """Every valid deck-invariant form with entries in (1/d_i d_j) Z, by brute force."""
    factors = [Integer(d) for d in homology.all_invariant_factors]
    size = len(factors)
    deck = deck_action(homology)
    slots = [(i, j) for i in range(size) for j in range(i, size)]
    ranges = [range(factors[i].gcd(factors[j])) for i, j in slots]
    forms = []
    for values in itertools.product(*ranges):
        pairing = [[QQ(0)] * size for _ in range(size)]
        for (i, j), v in zip(slots, values):
            entry = QQ(v) / factors[i].gcd(factors[j])
            pairing[i][j] = pairing[j][i] = entry
        try:
            form = StructuralLinkingForm(homology, pairing)
        except ValueError:
            continue
        if form.is_deck_invariant(deck):
            forms.append(form)
    return forms


# ----------------------------------------------------------------------
# The form itself
# ----------------------------------------------------------------------

def test_entries_are_reduced_modulo_one():
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm(homology, [[QQ(6) / 5, 0], [0, QQ(-1) / 5]])
    assert form.pairing == StructuralLinkingForm.diagonal(homology, [1, 4]).pairing
    assert form.pairing.is_immutable()
    assert "T(2,5)" in repr(form) and "n=2" in repr(form)


def test_pairing_is_bilinear_and_accepts_elements():
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm.diagonal(homology, [2, 3])
    assert form.pair((1, 0), (1, 0)) == QQ(2) / 5
    assert form.pair((1, 2), (3, 1)) == QQ(2 * 3 + 3 * 2) / 5 - 2
    x, y = homology.element([1, 2]), homology.element([3, 1])
    assert form.pair(x, y) == form.pair((1, 2), (3, 1))
    with pytest.raises(ValueError, match="length 2"):
        form.pair((1,), (1, 0))


@pytest.mark.parametrize(
    "pairing, message",
    [
        ([[QQ(1) / 5, QQ(1) / 5], [0, QQ(1) / 5]], "not symmetric"),
        ([[0, 0], [0, QQ(1) / 5]], "singular"),
        ([[QQ(1) / 5, QQ(2) / 5], [QQ(2) / 5, QQ(4) / 5]], "singular"),
        ([[QQ(1) / 7, 0], [0, QQ(1) / 5]], "not well defined"),
        ([[QQ(1) / 5]], "Expected a 2 x 2"),
    ],
)
def test_invalid_pairings_are_rejected(pairing, message):
    homology = BranchedCoverHomology(RIBBON, 2)
    with pytest.raises(ValueError, match=message):
        StructuralLinkingForm(homology, pairing)


def test_constructor_validation():
    homology = BranchedCoverHomology(RIBBON, 2)
    with pytest.raises(TypeError):
        StructuralLinkingForm(homology, "not a matrix")
    with pytest.raises(ValueError, match="Expected 2 numerators"):
        StructuralLinkingForm.diagonal(homology, [1])
    with pytest.raises((TypeError, ValueError)):
        StructuralLinkingForm(BranchedCoverHomology(T23, 6), [[0]])


def test_nonsingularity_on_non_cyclic_primary_parts():
    # On (Z/4)^2 the pairing [[0, 1/4], [1/4, 0]] is hyperbolic, hence nonsingular,
    # while [[1/2, 0], [0, 1/4]] is singular: 2 e_1 pairs trivially with everything.
    homology = BranchedCoverHomology(T34, 3)
    assert list(homology.all_invariant_factors) == [4, 4]
    StructuralLinkingForm(homology, [[0, QQ(1) / 4], [QQ(1) / 4, 0]])
    with pytest.raises(ValueError, match="singular"):
        StructuralLinkingForm(homology, [[QQ(1) / 2, 0], [0, QQ(1) / 4]])


def test_deck_invariance_on_t34():
    homology = BranchedCoverHomology(T34, 3)
    deck = deck_action(homology)
    invariant = StructuralLinkingForm(homology, [[QQ(1) / 2, QQ(1) / 4], [QQ(1) / 4, QQ(1) / 2]])
    diagonal = StructuralLinkingForm.diagonal(homology, [1, 1])
    hyperbolic = StructuralLinkingForm(homology, [[0, QQ(1) / 4], [QQ(1) / 4, 0]])
    assert invariant.is_deck_invariant(deck)
    assert not diagonal.is_deck_invariant(deck)
    assert not hyperbolic.is_deck_invariant(deck)
    # By brute force, the invariant forms are exactly the units times one form.
    forms = _invariant_forms(homology)
    assert {f.pairing for f in forms} == {
        StructuralLinkingForm(homology, [[QQ(u) / 2, QQ(u) / 4], [QQ(u) / 4, QQ(u) / 2]]).pairing
        for u in (1, 3)
    }
    with pytest.raises(ValueError, match="different homology"):
        invariant.is_deck_invariant(deck_action(BranchedCoverHomology(T34, 3)))
    with pytest.raises(TypeError):
        invariant.is_deck_invariant(homology)


def test_every_form_is_invariant_in_degree_two():
    # s = -1 in degree two, and lambda(-x, -y) = lambda(x, y).
    homology = BranchedCoverHomology(RIBBON, 2)
    forms = _invariant_forms(homology)
    total = sum(
        1 for a, b, c in itertools.product(range(5), repeat=3) if (a * c - b * b) % 5
    )
    assert len(forms) == total


def test_transport_to_a_separately_computed_group():
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm.diagonal(homology, [1, 4])
    assert form.transported_to(homology) is form
    other = BranchedCoverHomology(RIBBON, 2)
    moved = form.transported_to(other)
    assert moved.homology is other and moved.pairing == form.pairing
    with pytest.raises(ValueError, match="another knot"):
        form.transported_to(BranchedCoverHomology(T25 + T25, 2))
    with pytest.raises(ValueError, match="another knot"):
        form.transported_to(BranchedCoverHomology(RIBBON, 4))
    with pytest.raises(TypeError):
        form.transported_to(RIBBON)


# ----------------------------------------------------------------------
# Finite duality
# ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "knot, n, prime",
    [(RIBBON, 2, 5), (T34, 3, 2), (T23 + T23, 2, 3), (Knot.torus_knot(2, 9), 2, 3)],
    ids=["T25#-T25", "T(3,4)", "T23#T23", "T(2,9)"],
)
def test_annihilator_agrees_with_brute_force(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    space = _space(homology, prime)
    form = _invariant_forms(homology)[0]
    factors = [Integer(d) for d in homology.all_invariant_factors]
    moduli, characters = _numerator_elements(space)
    level = space.exponent
    numerators = list(characters)
    elements = [form._structural(space, c) for c in characters]
    subsets = [[k] for k in numerators] + [list(p) for p in itertools.combinations(numerators[:6], 2)]
    for chosen in subsets:
        killed = {
            v for v in elements
            if all(space.character(list(k), level=level)(homology.element(list(v))) == 0
                   for k in chosen)
        }
        generators, order = form.annihilator(space, chosen)
        assert order == len(killed)
        assert _closure(generators, factors) == killed


@pytest.mark.parametrize(
    "knot, n, prime",
    [(RIBBON, 2, 5), (T34, 3, 2), (T23 + T23, 2, 3), (T23 + (-T23), 2, 3)],
    ids=["T25#-T25", "T(3,4)", "T23#T23", "T23#-T23"],
)
def test_metabolizer_test_agrees_with_brute_force(knot, n, prime):
    homology = BranchedCoverHomology(knot, n)
    space = _space(homology, prime)
    factors = [Integer(d) for d in homology.all_invariant_factors]
    moduli = tuple(prime ** e for e in space.exponents)
    half = prime ** space.half_rank
    subgroups = set()
    for x, y in itertools.combinations_with_replacement(_cyclic_subgroup_numerators(moduli), 2):
        group = {tuple(0 for _ in moduli)}
        frontier = list(group)
        while frontier:
            a = frontier.pop()
            for g in (x, y):
                b = _add(a, g, moduli)
                if b not in group:
                    group.add(b)
                    frontier.append(b)
        subgroups.add(frozenset(group))
    for form in _invariant_forms(homology)[:4]:
        test = form.metabolizer_test(space)
        for group in subgroups:
            chosen = sorted(group)
            generators, order = form.annihilator(space, chosen)
            killed = _closure(generators, factors)
            expected = order == half and all(form.pair(a, b) == 0 for a in killed for b in killed)
            assert test(chosen) == expected


def test_metabolizer_test_validation():
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm.diagonal(homology, [1, 4])
    with pytest.raises(TypeError):
        form.metabolizer_test(homology)
    with pytest.raises(ValueError, match="different homology"):
        form.metabolizer_test(_space(BranchedCoverHomology(RIBBON, 2), 5))


# ----------------------------------------------------------------------
# The filtered search and the driver
# ----------------------------------------------------------------------

@pytest.mark.parametrize("b", [1, 2])
def test_ribbon_control_passes_with_its_form(b):
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm.diagonal(homology, [b, -b])
    result = twisted_sliceness_obstruction(RIBBON, 2, linking_form=form)
    assert not result.is_obstructed
    assert result.linking_form is not None
    search = result.record(5).subgroup_search
    assert search.uses_linking_form
    assert search.witness == ((1, 1),)
    # Xi = {(chi, chi)} vanishes on the anti-diagonal, which is isotropic for b - b.
    assert search.metabolizer == ((1, 4),)
    assert result.verify()


def test_wrong_form_obstructs_only_conditionally():
    homology = BranchedCoverHomology(RIBBON, 2)
    form = StructuralLinkingForm.diagonal(homology, [1, 1])
    result = twisted_sliceness_obstruction(RIBBON, 2, linking_form=form)
    assert result.is_obstructed
    assert "if the supplied linking form is correct" in repr(result)
    record = result.record(5)
    assert record.subgroup_search.uses_linking_form
    assert "linking form" in record.reason
    assert result.verify()
    # Without the form, the same knot is not obstructed.
    assert not twisted_sliceness_obstruction(RIBBON, 2).is_obstructed


def test_form_alone_can_leave_no_metabolizer():
    # On (Z/3)^2 the form diag(1, 1)/3 has no isotropic vector, as -1 is not a
    # square modulo 3, so no character needs to be evaluated.
    knot = T23 + T23
    homology = BranchedCoverHomology(knot, 2)
    form = StructuralLinkingForm.diagonal(homology, [1, 1])
    result = twisted_sliceness_obstruction(knot, 2, linking_form=form)
    assert result.is_obstructed
    search = result.record(3).subgroup_search
    assert not search.candidates_exist
    assert search.witness is None
    assert result.verify()


def test_unconditional_obstructions_keep_their_wording():
    knot = Knot.torus_knot(2, 9)
    homology = BranchedCoverHomology(knot, 2)
    form = _invariant_forms(homology)[0]
    result = twisted_sliceness_obstruction(knot, 2, linking_form=form)
    assert result.is_obstructed
    assert "if the supplied linking form is correct" not in repr(result)
    assert result.verify()


@pytest.mark.parametrize(
    "knot, n",
    [(T25, 2), (T23, 2), (T34, 3), (Knot.torus_knot(2, 7), 2)],
    ids=["T(2,5)", "T(2,3)", "T(3,4)", "T(2,7)"],
)
def test_k_sharp_minus_k_survives_with_lambda_minus_lambda(knot, n):
    # For any invariant form lambda on H(K), the diagonal of H(K) + H(-K) is an
    # invariant metabolizer of lambda + (-lambda), and its annihilator, the
    # characters (chi, -chi), all pass.
    single = BranchedCoverHomology(knot, n)
    doubled = knot + (-knot)
    homology = BranchedCoverHomology(doubled, n)
    size = len(single.all_invariant_factors)
    assert list(homology.all_invariant_factors) == 2 * list(single.all_invariant_factors)
    for form in _invariant_forms(single)[:3]:
        B = form.pairing
        pairing = [[QQ(0)] * (2 * size) for _ in range(2 * size)]
        for i in range(size):
            for j in range(size):
                pairing[i][j] = B[i, j]
                pairing[size + i][size + j] = -B[i, j]
        result = twisted_sliceness_obstruction(
            doubled, n, linking_form=StructuralLinkingForm(homology, pairing)
        )
        assert not result.is_obstructed, (knot, n, B)
        assert result.verify()


def test_driver_accepts_a_form_on_a_separate_group():
    form = StructuralLinkingForm.diagonal(BranchedCoverHomology(RIBBON, 2), [1, 4])
    result = twisted_sliceness_obstruction(RIBBON, 2, linking_form=form)
    assert not result.is_obstructed and result.verify()


def test_driver_rejects_bad_forms():
    homology = BranchedCoverHomology(T34, 3)
    form = StructuralLinkingForm.diagonal(homology, [1, 1])
    with pytest.raises(ValueError, match="not invariant under the deck"):
        twisted_sliceness_obstruction(T34, 3, linking_form=form)
    with pytest.raises(ValueError, match="another knot"):
        twisted_sliceness_obstruction(T34 + T34, 3, linking_form=form)
    with pytest.raises(TypeError):
        twisted_sliceness_obstruction(T34, 3, linking_form=[[1, 0], [0, 1]])


def test_search_passing_subgroup_with_a_form():
    homology = BranchedCoverHomology(RIBBON, 2)
    space = _space(homology, 5)
    table = VerdictTable(space, SurgeryOrderCache(2), deck_action(homology))
    good = search_passing_subgroup(table, linking_form=StructuralLinkingForm.diagonal(homology, [1, 4]))
    bad = search_passing_subgroup(table, linking_form=StructuralLinkingForm.diagonal(homology, [1, 1]))
    plain = search_passing_subgroup(table)
    assert not good.obstructed and good.metabolizer is not None
    assert bad.obstructed and bad.uses_linking_form and bad.metabolizer is None
    assert not plain.obstructed and not plain.uses_linking_form and plain.metabolizer is None
    with pytest.raises(ValueError, match="homology"):
        search_passing_subgroup(
            table, linking_form=StructuralLinkingForm.diagonal(BranchedCoverHomology(RIBBON, 2), [1, 4])
        )
    with pytest.raises(TypeError):
        search_passing_subgroup(table, linking_form="form")


def test_verify_rejects_a_swapped_form():
    homology = BranchedCoverHomology(RIBBON, 2)
    result = twisted_sliceness_obstruction(
        RIBBON, 2, linking_form=StructuralLinkingForm.diagonal(homology, [1, 1])
    )
    assert result.verify()
    swapped = dataclasses.replace(
        result, linking_form=StructuralLinkingForm.diagonal(homology, [1, 4])
    )
    with pytest.raises(ValueError, match="passing subgroup exists"):
        swapped.verify()
    dropped = dataclasses.replace(result, linking_form=None)
    with pytest.raises(ValueError, match="needs the supplied linking form"):
        dropped.verify()
