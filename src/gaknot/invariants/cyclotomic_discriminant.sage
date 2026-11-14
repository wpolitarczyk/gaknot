#!/usr/bin/env sage -python

r"""Cyclotomic support, relative inert primes, valuations, and discriminants.

This module implements the cyclotomic arithmetic underlying the algebraic
sliceness criterion for generalized algebraic knots:

* the cyclotomic root support :math:`\mathcal S_t` of a cabled torus generator
  :math:`t=(M,p,q)` without factoring expanded high-degree polynomials;
* the decomposition behavior (unramified inert, unramified split, or ramified)
  of a rational prime :math:`\ell` in the relative CM extension
  :math:`F_d/F_{0,d}=\mathbb Q(\zeta_d)/\mathbb Q(\zeta_d+\zeta_d^{-1})`;
* the exact integer valuation formula :math:`\nu_{d,\ell}(M,p,q)` for the
  primary rank-one Hermitian scalar :math:`h_{M;p,q}(\zeta_d)` at every prime
  of :math:`F_d` above :math:`\ell`;
* the local norm-obstruction parity :math:`\lambda_{d,\ell}(c)\in\{0,1\}` at
  each unramified inert pair :math:`(d,\ell)`; and
* optional exact cyclotomic field scalars :math:`h_{M;p,q}(\zeta_d)`, signed
  discriminant representatives :math:`\delta_d(c)`, total-positivity checks,
  prime-ideal valuation checks, and Seifert-matrix eigencomponent checks.

The default decision path uses only exact integer and modular arithmetic:
cyclotomic fields, ideals, and Seifert matrices are constructed only when
explicitly requested for diagnostics or independent verification.
"""

from dataclasses import dataclass, field as dataclass_field
from functools import lru_cache

from sage.all import (
    AA,
    CyclotomicField,
    Integer,
    Mod,
    QQbar,
    ZZ,
    block_matrix,
    copy,
    divisors,
    euler_phi,
    gcd,
    inverse_mod,
    is_prime,
    matrix,
    prod,
    vector,
)


def _is_integer(value):
    """Return whether ``value`` is an exact integer (excluding ``bool``)."""
    return not isinstance(value, bool) and isinstance(value, (int, Integer))


def _validated_integer(value, name):
    """Validate and convert ``value`` to a Sage ``Integer``."""
    if not _is_integer(value):
        raise TypeError(f"{name} must be an integer.")
    return Integer(value)






def normalize_cabling_generator(M, p, q):
    r"""Validate and normalize a cabled torus generator ``(M, p, q)``.

    The outer winding product ``M`` must be at least ``1``, while ``p`` and
    ``q`` must be coprime integers greater than ``1``.  The returned triple
    sorts the torus parameters as ``(M, min(p,q), max(p,q))``.
    """
    M = _validated_integer(M, "M")
    p = _validated_integer(p, "p")
    q = _validated_integer(q, "q")

    if M < 1:
        raise ValueError(f"Outer winding M must be >= 1. Got {M}.")
    if p <= 1 or q <= 1:
        raise ValueError(
            f"Torus parameters p and q must be > 1. Got ({p}, {q})."
        )
    if gcd(p, q) != 1:
        raise ValueError(
            f"Torus parameters p and q must be coprime. Got ({p}, {q})."
        )

    if p > q:
        p, q = q, p
    return M, p, q


@lru_cache(maxsize=None)
def _cached_cyclotomic_support(M, p, q):
    """Internal cached support calculation for normalized ``(M, p, q)``."""
    level = M * p * q
    product_pq = p * q
    supported = []
    for d in divisors(level):
        d = Integer(d)
        if d < 3:
            continue
        d_prime = d // gcd(d, M)
        if (
            product_pq % d_prime == 0
            and p % d_prime != 0
            and q % d_prime != 0
        ):
            supported.append(d)
    return tuple(supported)


def cyclotomic_support(M, p, q):
    r"""Return the sorted tuple of cyclotomic indices supported by ``(M,p,q)``.

    This implements equation ``(eq:support)``:

    .. math::

        \mathcal S_{M,p,q}
        = \left\{
            d \mid Mpq :
            d \ge 3,\ d' = \frac{d}{\gcd(d,M)} \mid pq,
            \ d' \nmid p,\ d' \nmid q
          \right\}.

    Because :math:`d'` must have nontrivial coprime factors dividing both
    :math:`p` and :math:`q`, neither :math:`d=1` nor :math:`d=2` can occur.
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    return _cached_cyclotomic_support(M, p, q)


@lru_cache(maxsize=None)
def _cached_generator_prime_divisors(M, p, q):
    """Return the prime divisors of ``M*p*q`` for normalized ``(M,p,q)``."""
    primes = set()
    for factor in (M, p, q):
        for ell in Integer(factor).prime_divisors():
            primes.add(Integer(ell))
    return tuple(sorted(primes))


def generator_prime_divisors(M, p, q):
    """Return the sorted prime divisors of ``M*p*q`` without forming an LCM."""
    M, p, q = normalize_cabling_generator(M, p, q)
    return _cached_generator_prime_divisors(M, p, q)
















def _iter_normalized_coordinate_items(terms_or_coordinates):
    """Yield ``((M, p, q), coefficient)`` from a coordinate container."""
    if hasattr(terms_or_coordinates, "coordinates"):
        for triple, coeff in terms_or_coordinates.coordinates:
            M, p, q = normalize_cabling_generator(*triple)
            coeff = _validated_integer(coeff, "coefficient")
            if coeff != 0:
                yield (M, p, q), coeff
        return

    if isinstance(terms_or_coordinates, dict):
        items = terms_or_coordinates.items()
        for triple, coeff in items:
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise ValueError(
                    "Coordinate dictionary keys must be triples (M, p, q)."
                )
            M, p, q = normalize_cabling_generator(*triple)
            coeff = _validated_integer(coeff, "coefficient")
            if coeff != 0:
                yield (M, p, q), coeff
        return

    if not isinstance(terms_or_coordinates, (list, tuple)):
        raise TypeError(
            "Coordinate input must be an AlgebraicCablingCoordinates object, "
            "dict, list, or tuple."
        )

    for entry in terms_or_coordinates:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(
                "Each coordinate entry must be a pair (c, (M,p,q)) or ((M,p,q), c)."
            )
        first, second = entry
        if isinstance(second, (list, tuple)) and len(second) == 3 and _is_integer(first):
            coeff = _validated_integer(first, "coefficient")
            M, p, q = normalize_cabling_generator(*second)
        elif isinstance(first, (list, tuple)) and len(first) == 3 and _is_integer(second):
            M, p, q = normalize_cabling_generator(*first)
            coeff = _validated_integer(second, "coefficient")
        else:
            raise ValueError(
                "Each coordinate entry must be a pair (c, (M,p,q)) or ((M,p,q), c)."
            )
        if coeff != 0:
            yield (M, p, q), coeff


def collect_coordinate_mapping(terms_or_coordinates):
    """Collect signed integer coefficients by normalized ``(M, p, q)`` key."""
    collected = {}
    for triple, coeff in _iter_normalized_coordinate_items(terms_or_coordinates):
        collected[triple] = collected.get(triple, Integer(0)) + coeff
    return {
        triple: coeff
        for triple, coeff in sorted(collected.items())
        if coeff != 0
    }
