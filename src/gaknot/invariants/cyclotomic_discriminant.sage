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


@dataclass(frozen=True)
class RelativePrimeDecomposition:
    r"""Decomposition data for a rational prime in :math:`F_d/F_{0,d}`.

    Attributes:
        d: Cyclotomic index :math:`d \ge 3`.
        ell: Rational prime :math:`\ell`.
        a: Exact valuation :math:`v_\ell(d)`.
        m_ell: Prime-to-:math:`\ell` part :math:`d/\ell^a`.
        multiplicative_order: Order of :math:`\ell \bmod m_\ell` when
            :math:`m_\ell > 1`, else ``1``.
        minus_one_in_decomposition: Whether :math:`-1 \in \langle \ell \bmod m_\ell \rangle`.
        behavior: One of ``"inert"``, ``"split"``, or ``"ramified"`` in the
            relative quadratic extension :math:`F_d/F_{0,d}`.
        ramifies_over_rationals: Whether :math:`\ell \mid d`.  A prime may
            ramify over :math:`\mathbb Q` while remaining unramified inert in
            :math:`F_d/F_{0,d}` (for example :math:`(d,\ell)=(6,2)`).
    """

    d: Integer
    ell: Integer
    a: Integer
    m_ell: Integer
    multiplicative_order: Integer
    minus_one_in_decomposition: bool
    behavior: str
    ramifies_over_rationals: bool

    def __post_init__(self):
        d = _validated_integer(self.d, "d")
        ell = _validated_integer(self.ell, "ell")
        a = _validated_integer(self.a, "a")
        m_ell = _validated_integer(self.m_ell, "m_ell")
        multiplicative_order = _validated_integer(
            self.multiplicative_order,
            "multiplicative_order",
        )
        if d < 3:
            raise ValueError("Cyclotomic index d must be at least 3.")
        if not is_prime(ell):
            raise ValueError(f"ell must be a prime number. Got {ell}.")
        if self.behavior not in ("inert", "split", "ramified"):
            raise ValueError(
                "behavior must be 'inert', 'split', or 'ramified'."
            )
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "ell", ell)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "m_ell", m_ell)
        object.__setattr__(self, "multiplicative_order", multiplicative_order)
        object.__setattr__(
            self,
            "minus_one_in_decomposition",
            bool(self.minus_one_in_decomposition),
        )
        object.__setattr__(
            self,
            "ramifies_over_rationals",
            bool(self.ramifies_over_rationals),
        )

    @property
    def is_inert(self):
        """Return whether primes above ``ell`` are unramified inert in ``F_d/F_{0,d}``."""
        return self.behavior == "inert"

    @property
    def is_split(self):
        """Return whether primes above ``ell`` split in ``F_d/F_{0,d}``."""
        return self.behavior == "split"

    @property
    def is_ramified_in_cm(self):
        """Return whether primes above ``ell`` ramify in ``F_d/F_{0,d}``."""
        return self.behavior == "ramified"


@lru_cache(maxsize=None)
def _cached_relative_prime_decomposition(d, ell):
    """Internal cached implementation of :func:`relative_prime_decomposition`."""
    a = d.valuation(ell)
    m_ell = d // (ell ** a)
    threshold = Integer(1) if ell == 2 else Integer(2)

    if m_ell <= threshold:
        return RelativePrimeDecomposition(
            d=d,
            ell=ell,
            a=a,
            m_ell=m_ell,
            multiplicative_order=Integer(1),
            minus_one_in_decomposition=True,
            behavior="ramified",
            ramifies_over_rationals=(a > 0),
        )

    residue = Mod(ell, m_ell)
    order = Integer(residue.multiplicative_order())
    has_minus_one = bool(
        order % 2 == 0 and (residue ** (order // 2)) == Mod(-1, m_ell)
    )
    behavior = "inert" if has_minus_one else "split"
    return RelativePrimeDecomposition(
        d=d,
        ell=ell,
        a=a,
        m_ell=m_ell,
        multiplicative_order=order,
        minus_one_in_decomposition=has_minus_one,
        behavior=behavior,
        ramifies_over_rationals=(a > 0),
    )


def relative_prime_decomposition(d, ell):
    r"""Classify the relative behavior of ``ell`` in :math:`F_d/F_{0,d}`.

    Putting :math:`a=v_\ell(d)` and :math:`m_\ell=d/\ell^a`, the primes of
    :math:`F_{0,d}` above :math:`\ell` are unramified in :math:`F_d/F_{0,d}`
    if and only if :math:`m_\ell > 1` (for :math:`\ell=2`) or :math:`m_\ell > 2`
    (for odd :math:`\ell`).  In the unramified case, they are inert exactly
    when :math:`-1 \in \langle \ell \bmod m_\ell \rangle`, which requires both
    even multiplicative order :math:`h` and :math:`\ell^{h/2} \equiv -1 \pmod{m_\ell}`.
    """
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")
    return _cached_relative_prime_decomposition(d, ell)


def is_relative_inert_prime(d, ell):
    r"""Return whether ``(d, ell)`` is an unramified inert pair in :math:`F_d/F_{0,d}`."""
    return relative_prime_decomposition(d, ell).is_inert


def cyclotomic_prime_power_valuation_term(d, ell, r):
    r"""Return :math:`E_\ell(r)=\varphi(\ell^a)/\varphi(r)` when :math:`r=\ell^b>1`.

    For :math:`r>1`, :math:`1-\zeta_r` is a unit away from :math:`\ell` and is a
    global unit whenever :math:`r` is not a prime power.  When :math:`r=\ell^b`
    with :math:`b\ge 1` and :math:`r\mid d`, its valuation at every prime of
    :math:`F_d` above :math:`\ell` is :math:`\varphi(\ell^a)/\varphi(\ell^b)`.
    """
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    r = _validated_integer(r, "r")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")
    if r <= 1:
        return Integer(0)

    b = r.valuation(ell)
    if b == 0 or r != ell ** b:
        return Integer(0)

    a = d.valuation(ell)
    e = euler_phi(ell ** a)
    phi_r = euler_phi(r)
    quotient, remainder = divmod(e, phi_r)
    if remainder != 0:
        raise ArithmeticError(
            f"Expected phi(ell^a)={e} to be divisible by phi(r)={phi_r} "
            f"for d={d}, ell={ell}, r={r}."
        )
    return Integer(quotient)


@lru_cache(maxsize=None)
def _cached_cyclotomic_scalar_valuation(M, p, q, d, ell):
    """Internal cached implementation of :func:`cyclotomic_scalar_valuation`."""
    a = d.valuation(ell)
    e = euler_phi(ell ** a)
    d_prime = d // gcd(d, M)
    u = gcd(d_prime, p)
    v = gcd(d_prime, q)
    d_two = d // gcd(d, 2)

    # Retain the d' term explicitly to match equation (eq:valuation) of the
    # specification; for supported d, d'=u*v has two coprime factors > 1 so
    # E_ell(d') is zero.
    return Integer(
        (M * p * q).valuation(ell) * e
        + cyclotomic_prime_power_valuation_term(d, ell, d_prime)
        + cyclotomic_prime_power_valuation_term(d, ell, u)
        + cyclotomic_prime_power_valuation_term(d, ell, v)
        - cyclotomic_prime_power_valuation_term(d, ell, d_two)
    )


def cyclotomic_scalar_valuation(M, p, q, d, ell):
    r"""Return :math:`\nu_{d,\ell}(M,p,q)` from equation ``(eq:valuation)``.

    For :math:`d \in \mathcal S_{M,p,q}` and any rational prime :math:`\ell`,
    every prime ideal :math:`\mathfrak P` of :math:`F_d` above :math:`\ell`
    assigns the same valuation :math:`\nu_{d,\ell}(M,p,q)` to the primary
    rank-one coefficient :math:`h_{M;p,q}(\zeta_d)`.
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")
    if d not in _cached_cyclotomic_support(M, p, q):
        raise ValueError(
            f"Cyclotomic index d={d} is not in the support of ({M}, {p}, {q})."
        )
    return _cached_cyclotomic_scalar_valuation(M, p, q, d, ell)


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


def cyclotomic_valuation_sum(terms_or_coordinates, d, ell):
    r"""Return the unreduced integer valuation sum :math:`\sum c_t \nu_{d,\ell}(t)`."""
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")

    collected = collect_coordinate_mapping(terms_or_coordinates)
    total = Integer(0)
    for (M, p, q), coeff in collected.items():
        if d in _cached_cyclotomic_support(M, p, q):
            total += coeff * _cached_cyclotomic_scalar_valuation(M, p, q, d, ell)
    return total


def cyclotomic_valuation_parity(terms_or_coordinates, d, ell):
    r"""Return :math:`\lambda_{d,\ell}(c) \in \{0,1\}` for an inert pair ``(d, ell)``."""
    if not is_relative_inert_prime(d, ell):
        raise ValueError(
            f"Pair (d={d}, ell={ell}) is not an unramified inert pair in F_d/F_{{0,d}}."
        )
    return Integer(cyclotomic_valuation_sum(terms_or_coordinates, d, ell) % 2)
