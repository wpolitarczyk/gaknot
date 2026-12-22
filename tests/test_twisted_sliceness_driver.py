"""Driver, result records and verification (plan Step 9).

Theorem 1 of notes/ga-twisted-sliceness.tex in one prime-power degree:
each prime of |H_1(Sigma_n K)| is decided separately, and one obstructed
prime shows that the knot is not 2-solvable, hence not slice.
"""

import dataclasses

import pytest

from gaknot import (
    GeneralizedAlgebraicKnot as Knot,
    PrimeObstructionRecord,
    TwistedSlicenessResult,
    twisted_sliceness_obstruction,
    twisted_sliceness_obstructions,
)
from gaknot.invariants.twisted_sliceness import CRITERION_VERSION


def _cable(l):
    return Knot.iterated_torus_knot([(2, 3), (2, l)])


def _hkl():
    """J = C_13 # T(2,15) # -C_15 # -T(2,13)."""
    return _cable(13) + Knot.torus_knot(2, 15) + (-_cable(15)) + (-Knot.torus_knot(2, 13))


@pytest.fixture(scope="module")
def hkl_result():
    return twisted_sliceness_obstruction(_hkl(), 2)


# ----------------------------------------------------------------------
# The note's examples
# ----------------------------------------------------------------------

def test_hkl_is_obstructed_and_verifies(hkl_result):
    """Section 8: J is not slice; the obstruction is certified at 3, 5 and 13."""
    result = hkl_result
    assert isinstance(result, TwistedSlicenessResult)
    assert result.verdict == "obstructed" and result.is_obstructed
    assert result.cover_degree == 2 and result.homology_order == 3**2 * 5**2 * 13**2
    assert result.criterion_version == CRITERION_VERSION
    assert result.obstructing_primes == (3, 5, 13)
    three = result.record(3)
    assert isinstance(three, PrimeObstructionRecord)
    assert not three.nonsquare_order and three.search_complete
    assert (three.half_rank, three.exponent, three.target_dimension) == (1, 1, 1)
    assert three.tested_lines == three.total_lines == 4 and three.evaluations == 4
    assert [line for line, _ in three.certificates] == list(three.failing_lines)
    assert all(not cert.is_square for _, cert in three.certificates)
    assert result.verify() is True


def test_hkl_certificates_match_the_note_table(hkl_result):
    """The full orders of the four lines have odd parts Phi_3 Phi_6, Phi_3, Phi_6, Phi_6."""
    certificates = dict(hkl_result.record(3).certificates)
    t = certificates[(1, 0)].odd_part.parent().gen()
    assert certificates[(1, 0)].odd_part == t**2 + t + 1
    assert certificates[(0, 1)].odd_part == t**4 + t**2 + 1
    assert certificates[(1, 1)].odd_part == t**2 - t + 1
    assert certificates[(1, 2)].odd_part == t**2 - t + 1


def test_repr_states_the_strength(hkl_result):
    text = repr(hkl_result)
    assert "obstructed at q = 3, 5, 13" in text
    assert "not 2-solvable, hence not slice" in text
    inconclusive = twisted_sliceness_obstruction(Knot.torus_knot(3, 4), 3)
    assert "not evidence of sliceness" in repr(inconclusive)
    assert "slice" not in inconclusive.verdict


def test_t29_is_obstructed_by_phi9():
    result = twisted_sliceness_obstruction(Knot.torus_knot(2, 9), 2)
    assert result.obstructing_primes == (3,)
    ((line, certificate),) = result.record(3).certificates
    assert line == (1,)
    assert certificate.odd_part.degree() == 6     # Phi_9
    assert result.verify()


def test_nonsquare_order_obstructs_without_twisted_computations():
    """|H_1(Sigma_2 T(2,3))| = 3 is not a square."""
    result = twisted_sliceness_obstruction(Knot.torus_knot(2, 3), 2)
    record = result.record(3)
    assert record.nonsquare_order and record.obstructed
    assert record.evaluations == 0 and record.certificates == ()
    assert record.half_rank is None and record.target_dimension is None
    assert "not a square" in record.reason
    assert result.verify()


def test_missing_invariant_metabolizer_obstructs_without_certificates():
    """T(2,3)^{#3} in degree three: H_2 = (Z/2)^6 is one self-dual block over
    F_4 of odd length 3, so it has no invariant metabolizer (kappa = 3, but
    invariant subspaces have even dimension)."""
    trefoil = Knot.torus_knot(2, 3)
    result = twisted_sliceness_obstruction(trefoil + trefoil + trefoil, 3)
    record = result.record(2)
    assert record.obstructed and record.certificates == () and record.evaluations == 0
    assert "no invariant metabolizer" in record.reason
    assert record.odd_blocks == (("t^2 + t + 1", 3),)
    assert result.verify()


def test_t34_is_inconclusive():
    result = twisted_sliceness_obstruction(Knot.torus_knot(3, 4), 3)
    assert result.verdict == "inconclusive" and result.obstructing_primes == ()
    record = result.record(2)
    assert record.witness == ((1, 0), (0, 1)) and record.certificates == ()
    assert result.verify()


def test_trivial_homology_is_inconclusive():
    """Sigma_5(T(2,3)) is the Poincare sphere: there is nothing to test."""
    result = twisted_sliceness_obstruction(Knot.torus_knot(2, 3), 5)
    assert result.homology_order == 1 and result.primes == ()
    assert result.verdict == "inconclusive" and result.verify()


@pytest.mark.parametrize(
    "knot, n",
    [(_cable(5), 4), (Knot.torus_knot(3, 5), 3), (Knot.torus_knot(2, 7), 2)],
    ids=["C_5,n=4", "T(3,5),n=3", "T(2,7),n=2"],
)
def test_k_sharp_minus_k_is_inconclusive(knot, n):
    result = twisted_sliceness_obstruction(knot + (-knot), n)
    assert result.verdict == "inconclusive"
    assert all(record.search_complete for record in result.primes)


# ----------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------

def test_primes_option_selects_records():
    result = twisted_sliceness_obstruction(_hkl(), 2, primes=3)
    assert [record.prime for record in result.primes] == [3]
    result = twisted_sliceness_obstruction(_hkl(), 2, primes=[13, 3])
    assert [record.prime for record in result.primes] == [3, 13]
    with pytest.raises(ValueError, match="does not divide"):
        twisted_sliceness_obstruction(_hkl(), 2, primes=[7])
    with pytest.raises(ValueError, match="not prime"):
        twisted_sliceness_obstruction(_hkl(), 2, primes=[9])


def test_invariance_can_be_turned_off():
    result = twisted_sliceness_obstruction(
        Knot.torus_knot(3, 4), 3, require_invariance=False
    )
    record = result.record(2)
    assert not record.invariant and len(record.witness) == 1


def test_search_limit_is_recorded_as_incomplete():
    knot = Knot.torus_knot(3, 4)
    result = twisted_sliceness_obstruction(knot + (-knot), 4, search_limit=2, rigid=False)
    record = result.record(3)
    assert not record.search_complete and not record.obstructed
    assert record.reason == "search limit reached"
    assert result.verdict == "inconclusive"
    result = twisted_sliceness_obstruction(knot + (-knot), 4, search_limit=2)
    record = result.record(3)
    assert not record.block_search.complete and not record.obstructed
    assert record.reason == "block search limit reached"
    assert result.verdict == "inconclusive"


def test_several_degrees_stop_at_the_first_obstruction():
    trefoil = Knot.torus_knot(2, 3)
    results = twisted_sliceness_obstructions(trefoil, [5, 2, 3])
    assert [r.cover_degree for r in results] == [5, 2]
    assert results[-1].is_obstructed
    results = twisted_sliceness_obstructions(trefoil, [5, 2, 3], exhaustive=True)
    assert [r.cover_degree for r in results] == [5, 2, 3]
    with pytest.raises(ValueError, match="Logs"):
        twisted_sliceness_obstructions(trefoil, [2], log_path="x.log")
    with pytest.raises(TypeError, match="iterable"):
        twisted_sliceness_obstructions(trefoil, 2)


def test_knot_method_agrees_with_the_module_function():
    knot = Knot.torus_knot(2, 9)
    assert knot.twisted_sliceness_obstruction(2) == twisted_sliceness_obstruction(knot, 2)


def test_results_are_deterministic(hkl_result):
    assert twisted_sliceness_obstruction(_hkl(), 2) == hkl_result


def test_log_is_deterministic(tmp_path):
    first, second = tmp_path / "first.log", tmp_path / "second.log"
    twisted_sliceness_obstruction(Knot.torus_knot(2, 9), 2, log_path=first)
    twisted_sliceness_obstruction(Knot.torus_knot(2, 9), 2, log_path=str(second))
    text = first.read_text(encoding="utf-8")
    assert text == second.read_text(encoding="utf-8")
    assert text.startswith(f"twisted sliceness test {CRITERION_VERSION}\n")
    assert "line (1): fails; orbit representative (1), odd part" in text
    assert text.endswith("not evidence of sliceness.\n")
    twisted_sliceness_obstruction(Knot.torus_knot(2, 9), 2, log_path=first, log_mode="a")
    assert first.read_text(encoding="utf-8") == text * 2


# ----------------------------------------------------------------------
# Validation and tampering
# ----------------------------------------------------------------------

@pytest.mark.parametrize("degree", [1, 6, 12, 0, -4])
def test_degree_must_be_a_prime_power(degree):
    with pytest.raises(ValueError, match="prime power"):
        twisted_sliceness_obstruction(Knot.torus_knot(2, 3), degree)


def test_arguments_are_validated():
    trefoil = Knot.torus_knot(2, 3)
    with pytest.raises(TypeError):
        twisted_sliceness_obstruction("T(2,3)", 2)
    for degree in (True, 2.0):
        with pytest.raises(TypeError, match="cover_degree"):
            twisted_sliceness_obstruction(trefoil, degree)
    with pytest.raises(TypeError, match="require_invariance"):
        twisted_sliceness_obstruction(trefoil, 2, require_invariance=1)
    for limit in (0, True, 1.5):
        with pytest.raises(ValueError, match="search_limit"):
            twisted_sliceness_obstruction(trefoil, 2, search_limit=limit)
    with pytest.raises(ValueError, match="log_mode"):
        twisted_sliceness_obstruction(trefoil, 2, log_mode="x")
    with pytest.raises(ValueError, match="empty"):
        twisted_sliceness_obstruction(trefoil, 2, log_path=" ")
    with pytest.raises(KeyError):
        twisted_sliceness_obstruction(trefoil, 2).record(5)


def _with_record(result, prime, **changes):
    records = tuple(
        dataclasses.replace(r, **changes) if r.prime == prime else r for r in result.primes
    )
    return dataclasses.replace(result, primes=records)


def test_verify_rejects_a_missing_certificate(hkl_result):
    """Without the certificate of (1, 0), that line counts as passing."""
    certificates = hkl_result.record(3).certificates
    tampered = _with_record(hkl_result, 3, certificates=certificates[1:])
    with pytest.raises(ValueError, match="passing subspace exists"):
        tampered.verify()


def test_verify_rejects_a_swapped_certificate(hkl_result):
    (a, cert_a), (b, cert_b) = hkl_result.record(3).certificates[:2]
    swapped = ((a, cert_b), (b, cert_a)) + hkl_result.record(3).certificates[2:]
    with pytest.raises(ValueError, match="stored order"):
        _with_record(hkl_result, 3, certificates=swapped).verify()


def test_verify_rejects_inconsistent_records(hkl_result):
    with pytest.raises(ValueError, match="verdict"):
        dataclasses.replace(hkl_result, verdict="inconclusive").verify()
    with pytest.raises(ValueError, match="order of H_1"):
        dataclasses.replace(hkl_result, homology_order=1).verify()
    with pytest.raises(ValueError, match="square after all"):
        _with_record(hkl_result, 3, nonsquare_order=True).verify()
    with pytest.raises(ValueError, match="not a complete failed search"):
        _with_record(hkl_result, 3, search_complete=False).verify()
    with pytest.raises(ValueError, match="target dimension"):
        _with_record(hkl_result, 3, target_dimension=2).verify()
