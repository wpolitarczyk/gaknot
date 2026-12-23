"""Soundness and consistency sweeps for the twisted sliceness test (plan Step 10).

K # -K is ribbon, so Theorem 1 of notes/ga-twisted-sliceness.tex can never
obstruct it. A wrong deck matrix, field embedding, cache key or search
would show up here as a false obstruction. The consistency sweeps compare
the component shortcut with the full order and check the Galois and deck
symmetries that the orbit reduction of Section 7 relies on.
"""

import pytest
from sage.all import GF, gcd, vector

from gaknot import (
    BranchedCoverHomology,
    GeneralizedAlgebraicKnot as Knot,
    SurgeryOrderCache,
    deck_action,
    primary_character_spaces,
    projective_points,
    square_certificate,
    twisted_alexander_h1_order,
    twisted_sliceness_obstruction,
)


def _cable(*pairs):
    return Knot.iterated_torus_knot([(2, 3)] + list(pairs))


_FAMILY = {
    "T(2,3)": Knot.torus_knot(2, 3),
    "T(2,5)": Knot.torus_knot(2, 5),
    "T(3,4)": Knot.torus_knot(3, 4),
    "T(3,5)": Knot.torus_knot(3, 5),
    "T(2,3;2,5)": _cable((2, 5)),
    "T(2,3;3,7)": _cable((3, 7)),
}

_DEGREES = (2, 3, 4, 5, 7, 8, 9)


@pytest.mark.parametrize(
    "name, n",
    [(name, n) for name in _FAMILY for n in _DEGREES],
)
def test_k_sharp_minus_k_is_never_obstructed(name, n):
    knot = _FAMILY[name]
    result = twisted_sliceness_obstruction(knot + (-knot), n)
    assert result.verdict == "inconclusive"
    for record in result.primes:
        assert record.search_complete and not record.nonsquare_order
        assert len(record.witness) >= record.target_dimension
    assert result.verify()


def test_large_primary_part_is_decided_from_few_lines():
    """|H_1| = 3^12 in degree seven: lazy evaluation finds the diagonal
    witness without visiting the 265720 lines."""
    knot = _FAMILY["T(2,3;3,7)"]
    record = twisted_sliceness_obstruction(knot + (-knot), 7).record(3)
    assert record.total_lines == 265720 and len(record.witness) == 6
    assert record.tested_lines < 1000 and record.evaluations < 200


def test_one_sided_ribbon_characters_fail_without_obstructing():
    """Section 7 ribbon control: on T(2,5) # -T(2,5), characters supported on one
    summand fail the square test, but the diagonal metabolizer passes."""
    knot = Knot.torus_knot(2, 5)
    record = twisted_sliceness_obstruction(knot + (-knot), 2).record(5)
    assert {(1, 0), (0, 1)} <= set(record.failing_lines)
    assert record.witness == ((1, 1),) and not record.obstructed


# ----------------------------------------------------------------------
# Consistency of the orders behind the verdicts
# ----------------------------------------------------------------------

_CONSISTENCY = [
    (Knot.torus_knot(2, 5) + (-Knot.torus_knot(2, 5)), 2),
    (_cable((2, 5)) + Knot.torus_knot(2, 5), 4),
    (Knot.torus_knot(3, 4) + (-_cable((2, 5))), 3),
    (Knot.torus_knot(2, 9) + Knot.torus_knot(2, 3), 2),
]


def _galois(polynomial, unit):
    """Apply zeta_m -> zeta_m^unit to the coefficients of a polynomial."""
    field = polynomial.base_ring()
    if field.degree() == 1:
        return polynomial
    sigma = field.hom([field.gen() ** unit])
    return polynomial.map_coefficients(sigma)


def _same(first, second):
    big = max(first.base_ring(), second.base_ring(), key=lambda f: f.degree())
    return first.change_ring(big) == second.change_ring(big)


@pytest.mark.parametrize("knot, n", _CONSISTENCY, ids=lambda v: str(v))
def test_orders_are_consistent_on_every_line(knot, n):
    """For every order-q line chi:

    * the combined odd part equals the odd part of the full order;
    * the full order of u * chi is the Galois conjugate of that of chi;
    * a deck translate of chi has the same full order;
    * the certificate of the full order verifies.
    """
    homology = BranchedCoverHomology(knot, n)
    cache, deck = SurgeryOrderCache(n), deck_action(homology)
    for space in primary_character_spaces(homology):
        q = space.prime
        for point in projective_points(space):
            chi = space.character_from_vector(point)
            order = twisted_alexander_h1_order(knot, chi, zero_surgery=True)
            certificate = square_certificate(order)
            assert certificate.verify()
            assert _same(cache.odd_part(chi), certificate.odd_part)

            translate = deck.translate_character(chi)
            assert twisted_alexander_h1_order(knot, translate, zero_surgery=True) == order

            unit = next(u for u in range(2, q + 1) if gcd(u, q) == 1) if q > 2 else 1
            if unit == 1:
                continue
            scaled = space.character_from_vector(vector(GF(q), [unit * x for x in point]))
            scaled_order = twisted_alexander_h1_order(knot, scaled, zero_surgery=True)
            assert scaled_order.base_ring() is order.base_ring()
            assert scaled_order == _galois(order, unit)
