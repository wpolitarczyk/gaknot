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
from fractions import Fraction
from functools import lru_cache

from sage.all import (
    AA,
    CyclotomicField,
    Integer,
    Mod,
    QQ,
    QQbar,
    Rational,
    ZZ,
    block_matrix,
    copy,
    divisors,
    euler_phi,
    gcd,
    inverse_mod,
    is_prime,
    matrix,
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


def _immutable_matrix(matrix_value):
    """Mark a Sage matrix immutable and return it."""
    matrix_value.set_immutable()
    return matrix_value


def _immutable_vector(vector_value):
    """Mark a Sage vector immutable and return it."""
    vector_value.set_immutable()
    return vector_value


def normalize_cabling_generator(M, p, q):
    r"""Validate and normalize a cabled torus generator ``(M, p, q)``.

    The outer winding product ``M`` must be at least ``1``, while ``p`` and
    ``q`` must be coprime integers greater than ``1``.  The returned triple
    sorts the torus parameters as ``(M, min(p,q), max(p,q))``.

    Args:
        M: Outer winding product, at least ``1``.
        p: A torus parameter, greater than ``1``.
        q: The other torus parameter, greater than ``1`` and coprime to ``p``.

    Returns:
        tuple: ``(M, min(p, q), max(p, q))`` as Sage integers.

    Raises:
        ValueError: If ``M < 1``, if ``p`` or ``q`` is at most ``1``, or if
            they are not coprime.

    Examples:
        ::

            sage: from gaknot import normalize_cabling_generator
            sage: normalize_cabling_generator(1, 3, 2)
            (1, 2, 3)
            sage: normalize_cabling_generator(1, 2, 4)
            Traceback (most recent call last):
            ...
            ValueError: Torus parameters p and q must be coprime. Got (2, 4).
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

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.

    Returns:
        tuple: The sorted indices ``d``.

    Raises:
        ValueError: If ``(M, p, q)`` is not a valid generator.

    Examples:
        Cabling ``T(2,3)`` by ``5`` adds the index ``30``::

            sage: from gaknot import cyclotomic_support
            sage: cyclotomic_support(1, 2, 3), cyclotomic_support(5, 2, 3)
            ((6,), (6, 30))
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
    """Return the sorted prime divisors of ``M*p*q`` without forming an LCM.

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.

    Returns:
        tuple: The sorted prime divisors.

    Raises:
        ValueError: If ``(M, p, q)`` is not a valid generator.

    Examples:
        ::

            sage: from gaknot import generator_prime_divisors
            sage: generator_prime_divisors(5, 2, 3)
            (2, 3, 5)
    """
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
        ramifies_over_rationals: Whether :math:`\ell` ramifies in
            :math:`F_d/\mathbb Q`, i.e., whether the absolute ramification
            index :math:`\varphi(\ell^a) > 1` (equivalently :math:`a \ge 1` for
            odd :math:`\ell`, or :math:`a \ge 2` for :math:`\ell = 2`).  A prime
            may ramify over :math:`\mathbb Q` while remaining unramified inert
            in :math:`F_d/F_{0,d}` (for example :math:`(d,\ell)=(12,2)` or
            :math:`(12,3)`), whereas for :math:`d \equiv 2 \pmod 4` and
            :math:`\ell = 2` (such as :math:`(d,\ell)=(6,2)`),
            :math:`\varphi(2^1) = 1` so :math:`2` is unramified over
            :math:`\mathbb Q`.

    Examples:
        See :func:`relative_prime_decomposition`.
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
        if a < 0 or m_ell < 1 or multiplicative_order < 1:
            raise ValueError(
                "a must be >= 0, and m_ell and multiplicative_order must be >= 1."
            )
        if m_ell % ell == 0 or d != (ell ** a) * m_ell:
            raise ValueError(
                f"Expected d={d} to factor as ell^a * m_ell with ell={ell} not dividing m_ell."
            )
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
    ramifies_over_rationals = bool(euler_phi(ell ** a) > 1)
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
            ramifies_over_rationals=ramifies_over_rationals,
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
        ramifies_over_rationals=ramifies_over_rationals,
    )


def relative_prime_decomposition(d, ell):
    r"""Classify the relative behavior of ``ell`` in :math:`F_d/F_{0,d}`.

    Putting :math:`a=v_\ell(d)` and :math:`m_\ell=d/\ell^a`, the primes of
    :math:`F_{0,d}` above :math:`\ell` are unramified in :math:`F_d/F_{0,d}`
    if and only if :math:`m_\ell > 1` (for :math:`\ell=2`) or :math:`m_\ell > 2`
    (for odd :math:`\ell`).  In the unramified case, they are inert exactly
    when :math:`-1 \in \langle \ell \bmod m_\ell \rangle`, which requires both
    even multiplicative order :math:`h` and :math:`\ell^{h/2} \equiv -1 \pmod{m_\ell}`.

    Args:
        d: Cyclotomic index, at least ``3``.
        ell: A rational prime.

    Returns:
        RelativePrimeDecomposition: The decomposition data.

    Raises:
        ValueError: If ``d < 3`` or ``ell`` is not prime.

    Examples:
        At ``d = 6`` the prime ``5`` is inert, ``3`` ramifies, and at
        ``d = 7`` the prime ``2`` splits::

            sage: from gaknot import relative_prime_decomposition
            sage: relative_prime_decomposition(6, 5).behavior
            'inert'
            sage: relative_prime_decomposition(6, 3).behavior
            'ramified'
            sage: decomposition = relative_prime_decomposition(7, 2)
            sage: decomposition.multiplicative_order, decomposition.is_split
            (3, True)

        A prime can ramify over the rationals and still be inert in the
        relative extension::

            sage: decomposition = relative_prime_decomposition(12, 2)
            sage: decomposition.is_inert, decomposition.ramifies_over_rationals
            (True, True)
    """
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")
    return _cached_relative_prime_decomposition(d, ell)


def is_relative_inert_prime(d, ell):
    r"""Return whether ``(d, ell)`` is an unramified inert pair in :math:`F_d/F_{0,d}`.

    Args:
        d: Cyclotomic index, at least ``3``.
        ell: A rational prime.

    Returns:
        bool: Whether the pair is unramified inert.

    Raises:
        ValueError: If ``d < 3`` or ``ell`` is not prime.

    Examples:
        ::

            sage: from gaknot import is_relative_inert_prime
            sage: is_relative_inert_prime(6, 5), is_relative_inert_prime(6, 3)
            (True, False)
    """
    return relative_prime_decomposition(d, ell).is_inert


def cyclotomic_prime_power_valuation_term(d, ell, r):
    r"""Return :math:`E_\ell(r)=\varphi(\ell^a)/\varphi(r)` when :math:`r=\ell^b>1`.

    For :math:`r>1`, :math:`1-\zeta_r` is a unit away from :math:`\ell` and is a
    global unit whenever :math:`r` is not a prime power.  When :math:`r=\ell^b`
    with :math:`b\ge 1` and :math:`r\mid d`, its valuation at every prime of
    :math:`F_d` above :math:`\ell` is :math:`\varphi(\ell^a)/\varphi(\ell^b)`.

    Args:
        d: Cyclotomic index, at least ``3``.
        ell: A rational prime.
        r: Positive divisor of ``d``.

    Returns:
        Integer: :math:`E_\ell(r)` when ``r`` is a power of ``ell`` greater
        than ``1``, and ``0`` otherwise.

    Raises:
        ValueError: If ``d < 3``, ``ell`` is not prime, ``r < 1``, or ``r``
            does not divide ``d``.
        ArithmeticError: If the expected divisibility fails.

    Examples:
        ::

            sage: from gaknot import cyclotomic_prime_power_valuation_term
            sage: cyclotomic_prime_power_valuation_term(12, 2, 4)
            1
            sage: cyclotomic_prime_power_valuation_term(12, 2, 2)
            2
            sage: cyclotomic_prime_power_valuation_term(12, 3, 4)
            0
    """
    d = _validated_integer(d, "d")
    ell = _validated_integer(ell, "ell")
    r = _validated_integer(r, "r")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    if not is_prime(ell):
        raise ValueError(f"ell must be a rational prime. Got {ell}.")
    if r < 1:
        raise ValueError(f"Parameter r must be >= 1. Got {r}.")
    if r == 1:
        return Integer(0)

    b = r.valuation(ell)
    if b == 0 or r != ell ** b:
        return Integer(0)

    a = d.valuation(ell)
    if b > a:
        raise ValueError(
            f"Prime power r={r} does not divide cyclotomic index d={d}."
        )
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

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: An index in the support of ``(M, p, q)``.
        ell: A rational prime.

    Returns:
        Integer: The valuation :math:`\nu_{d,\ell}(M,p,q)`.

    Raises:
        ValueError: If ``ell`` is not prime or ``d`` is not in the support.

    Examples:
        ::

            sage: from gaknot import cyclotomic_scalar_valuation
            sage: cyclotomic_scalar_valuation(1, 2, 3, 6, 5), cyclotomic_scalar_valuation(5, 2, 3, 6, 5)
            (0, 1)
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
    if type(terms_or_coordinates).__name__ == "AlgebraicCablingCoordinates":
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
        if isinstance(second, (list, tuple)) and len(second) == 3:
            coeff = _validated_integer(first, "coefficient")
            M, p, q = normalize_cabling_generator(*second)
        elif isinstance(first, (list, tuple)) and len(first) == 3:
            M, p, q = normalize_cabling_generator(*first)
            coeff = _validated_integer(second, "coefficient")
        else:
            raise ValueError(
                "Each coordinate entry must be a pair (c, (M,p,q)) or ((M,p,q), c)."
            )
        if coeff != 0:
            yield (M, p, q), coeff


def collect_coordinate_mapping(terms_or_coordinates):
    """Collect signed integer coefficients by normalized ``(M, p, q)`` key.

    Args:
        terms_or_coordinates: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.

    Returns:
        dict: ``{(M, p, q): coefficient}`` with nonzero coefficients.

    Examples:
        ::

            sage: from gaknot.invariants.cyclotomic_discriminant import collect_coordinate_mapping
            sage: collect_coordinate_mapping([(1, (1, 3, 2)), (2, (1, 2, 3))])
            {(1, 2, 3): 3}
    """
    collected = {}
    for triple, coeff in _iter_normalized_coordinate_items(terms_or_coordinates):
        collected[triple] = collected.get(triple, Integer(0)) + coeff
    return {
        triple: coeff
        for triple, coeff in sorted(collected.items())
        if coeff != 0
    }


def cyclotomic_valuation_sum(terms_or_coordinates, d, ell):
    r"""Return the unreduced integer valuation sum :math:`\sum c_t \nu_{d,\ell}(t)`.

    Args:
        terms_or_coordinates: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.
        d: Cyclotomic index, at least ``3``.
        ell: A rational prime.

    Returns:
        Integer: The sum over the generators with ``d`` in their support.

    Raises:
        ValueError: If ``d < 3`` or ``ell`` is not prime.

    Examples:
        See :func:`cyclotomic_valuation_parity`.
    """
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
    r"""Return :math:`\lambda_{d,\ell}(c) \in \{0,1\}` for an inert pair ``(d, ell)``.

    Args:
        terms_or_coordinates: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.
        d: Cyclotomic index, at least ``3``.
        ell: A prime inert in :math:`F_d/F_{0,d}`.

    Returns:
        Integer: ``0`` or ``1``.

    Raises:
        ValueError: If ``(d, ell)`` is not an unramified inert pair.

    Examples:
        For the README knot ``J``, the pair ``(6, 5)`` obstructs and ``(6, 2)``
        does not::

            sage: from gaknot import cyclotomic_valuation_parity, cyclotomic_valuation_sum
            sage: J = {(1, 2, 3): 1, (1, 2, 5): 1, (1, 3, 5): 1, (1, 5, 6): -1, (5, 2, 3): 1}
            sage: cyclotomic_valuation_sum(J, 6, 5)
            1
            sage: cyclotomic_valuation_parity(J, 6, 5), cyclotomic_valuation_parity(J, 6, 2)
            (1, 0)
    """
    if not is_relative_inert_prime(d, ell):
        raise ValueError(
            f"Pair (d={d}, ell={ell}) is not an unramified inert pair in F_d/F_{{0,d}}."
        )
    return Integer(cyclotomic_valuation_sum(terms_or_coordinates, d, ell) % 2)


@lru_cache(maxsize=None)
def _cached_cyclotomic_field(d):
    """Internal cached constructor for ``CyclotomicField(d)``."""
    return CyclotomicField(d)


def cyclotomic_field_cached(d):
    """Return ``CyclotomicField(d)`` cached by integer index ``d``.

    Args:
        d: Cyclotomic index, at least ``3``.

    Returns:
        The cyclotomic field ``Q(zeta_d)``, the same object on every call.

    Raises:
        ValueError: If ``d < 3``.
    """
    d = _validated_integer(d, "d")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    return _cached_cyclotomic_field(d)


@lru_cache(maxsize=None)
def _cached_cyclotomic_hermitian_scalar(M, p, q, d):
    """Internal cached computation of :func:`cyclotomic_hermitian_scalar`."""
    F = cyclotomic_field_cached(d)
    z = F.gen()
    w = z ** M
    xi_p = w ** (q * inverse_mod(q, p))
    xi_q = w / xi_p

    if xi_p ** p != 1 or xi_q ** q != 1 or xi_p * xi_q != w:
        raise ArithmeticError(
            f"Failed to factor w=z^M into p-th and q-th roots for ({M},{p},{q}) at d={d}."
        )

    value = (
        -M
        * p
        * q
        * (w - 1)
        * (1 - xi_p ** (-1))
        * (1 - xi_q ** (-1))
        / (z - z ** (-1))
    )
    if value.is_zero():
        raise ArithmeticError(
            f"Primary Hermitian scalar vanished unexpectedly for ({M},{p},{q}) at d={d}."
        )
    if value != value.conjugate():
        raise ArithmeticError(
            f"Primary Hermitian scalar is not conjugation-invariant for ({M},{p},{q}) at d={d}."
        )
    return value


def cyclotomic_hermitian_scalar(M, p, q, d):
    r"""Return the primary Hermitian coefficient :math:`h_{M;p,q}(\zeta_d) \in F_{0,d}^\times`.

    Implements equation ``(eq:scalar)``:

    .. math::

        h_{M;p,q}(\zeta_d)
        = -Mpq\,\frac{(\zeta_d^M - 1)(1 - \xi_p^{-1})(1 - \xi_q^{-1})}{\zeta_d - \zeta_d^{-1}},

    where :math:`\xi_p = w^{q(q^{-1}\bmod p)}` and :math:`\xi_q = w/\xi_p` for
    :math:`w = \zeta_d^M`.

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: An index in the support of ``(M, p, q)``.

    Returns:
        An element of :math:`\mathbb Q(\zeta_d)` fixed by complex
        conjugation.

    Raises:
        ValueError: If ``d`` is not in the support.

    Examples:
        ::

            sage: from gaknot import cyclotomic_hermitian_scalar
            sage: cyclotomic_hermitian_scalar(1, 2, 3, 6), cyclotomic_hermitian_scalar(5, 2, 3, 6)
            (-12, 60)
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    d = _validated_integer(d, "d")
    if d not in _cached_cyclotomic_support(M, p, q):
        raise ValueError(
            f"Cyclotomic index d={d} is not in the support of ({M}, {p}, {q})."
        )
    return _cached_cyclotomic_hermitian_scalar(M, p, q, d)


def is_totally_positive_in_real_subfield(element):
    r"""Return whether a conjugation-invariant cyclotomic element is totally positive.

    Each complex embedding of :math:`F_d` maps a conjugation-fixed element into
    the real algebraic numbers :math:`\mathbb R \cap \overline{\mathbb Q}`.
    Coercing those images into Sage's exact Algebraic Real Field ``AA`` decides
    positivity without floating-point approximation.

    Args:
        element: A rational number or an element of a cyclotomic field.

    Returns:
        bool: Whether every embedding of ``element`` is positive.

    Raises:
        TypeError: If ``element`` is a ``bool`` or lies outside the rationals
            and cyclotomic fields.

    Examples:
        ::

            sage: from gaknot import is_totally_positive_in_real_subfield
            sage: z = CyclotomicField(5).gen()
            sage: is_totally_positive_in_real_subfield(z + z^-1 + 3)
            True
            sage: is_totally_positive_in_real_subfield(QQ(-2))
            False
    """
    if isinstance(element, bool):
        raise TypeError("element must be an exact rational or cyclotomic number, not bool.")
    if isinstance(element, Fraction):
        return bool(QQ((element.numerator, element.denominator)) > 0)
    if isinstance(element, (int, Integer, Rational)):
        return bool(QQ(element) > 0)
    if not (
        hasattr(element, "parent")
        and hasattr(element, "is_zero")
        and hasattr(element, "conjugate")
    ):
        raise TypeError(
            f"element must be an exact rational or cyclotomic field element. Got {type(element)}."
        )
    parent = element.parent()
    if not parent.is_exact() or "cyclotomic" not in type(parent).__name__.lower():
        raise TypeError(
            f"element must belong to an exact rational or CyclotomicField. Got {parent}."
        )
    if element.is_zero() or element != element.conjugate():
        return False
    embeddings = parent.embeddings(QQbar)
    if not embeddings:
        return bool(AA(element) > 0)
    for phi in embeddings:
        real_val = AA(phi(element))
        if not (real_val > 0):
            return False
    return True


@dataclass(frozen=True)
class CyclotomicDiscriminantRepresentative:
    r"""Exact signed discriminant representative :math:`\delta_d(c)` in :math:`F_d`.

    For a signature-zero coordinate vector :math:`c`, the signed sum
    :math:`s_d(c) = \sum_{t: d\in\mathcal S_t} c_t` is even and

    .. math::

        \delta_d(c)
        = (-1)^{s_d(c)/2} \prod_{t: d\in\mathcal S_t} h_t(\zeta_d)^{c_t}.

    The class of :math:`\delta_d(c)` is well-defined in
    :math:`F_{0,d}^\times / \operatorname{N}_{F_d/F_{0,d}}(F_d^\times)`.

    Attributes:
        d: The cyclotomic index.
        field: The field :math:`F_d = \mathbb Q(\zeta_d)`.
        signed_rank_sum: :math:`s_d(c)`, which is even.
        reduced_rank: The sum of the absolute values of the contributing
            coefficients.
        sign_prefactor: :math:`(-1)^{s_d(c)/2}`.
        representative: :math:`\delta_d(c)`.
        term_scalars: ``((M, p, q), coefficient, h_t(zeta_d))`` triples, one
            per contributing generator.
        defined_modulo: A description of the norm subgroup the class is taken
            modulo.

    Raises:
        ValueError: If ``d < 3``, the ranks or sign are inconsistent,
            ``field`` is not :math:`\mathbb Q(\zeta_d)`, or the representative
            is zero or not fixed by complex conjugation.
        TypeError: If the representative does not lie in ``field``.

    Examples:
        See :func:`cyclotomic_discriminant_representative`.
    """

    d: Integer
    field: object = dataclass_field(repr=False)
    signed_rank_sum: Integer
    reduced_rank: Integer
    sign_prefactor: Integer
    representative: object
    term_scalars: tuple = dataclass_field(repr=False)
    defined_modulo: str = "N_{Q(zeta_d)/Q(zeta_d+zeta_d^-1)}(Q(zeta_d)^*)"

    def __post_init__(self):
        d = _validated_integer(self.d, "d")
        signed_rank_sum = _validated_integer(
            self.signed_rank_sum,
            "signed_rank_sum",
        )
        reduced_rank = _validated_integer(self.reduced_rank, "reduced_rank")
        sign_prefactor = _validated_integer(
            self.sign_prefactor,
            "sign_prefactor",
        )
        if d < 3:
            raise ValueError("d must be at least 3.")
        if signed_rank_sum % 2 != 0:
            raise ValueError(
                "Signed discriminant representative requires an even signed_rank_sum."
            )
        if reduced_rank < 0 or reduced_rank % 2 != 0:
            raise ValueError(
                "reduced_rank must be a nonnegative even integer."
            )
        if abs(signed_rank_sum) > reduced_rank:
            raise ValueError(
                "abs(signed_rank_sum) cannot exceed reduced_rank."
            )
        expected_sign = (
            Integer(1) if (signed_rank_sum // 2) % 2 == 0 else Integer(-1)
        )
        if sign_prefactor != expected_sign:
            raise ValueError(
                f"sign_prefactor must equal (-1)^(signed_rank_sum/2)={expected_sign}."
            )
        expected_field = cyclotomic_field_cached(d)
        if self.field != expected_field:
            raise ValueError(f"field must be CyclotomicField({d}).")
        if (
            not hasattr(self.representative, "parent")
            or self.representative.parent() != expected_field
        ):
            raise TypeError(
                f"representative must belong to CyclotomicField({d})."
            )
        if self.representative.is_zero():
            raise ValueError("Discriminant representative must be nonzero.")
        if self.representative != self.representative.conjugate():
            raise ValueError(
                "Discriminant representative must be fixed by complex conjugation."
            )
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "signed_rank_sum", signed_rank_sum)
        object.__setattr__(self, "reduced_rank", reduced_rank)
        object.__setattr__(self, "sign_prefactor", sign_prefactor)
        object.__setattr__(self, "term_scalars", tuple(self.term_scalars))

    @property
    def is_conjugation_invariant(self):
        """Return whether the representative is fixed by the cyclotomic involution."""
        return bool(self.representative == self.representative.conjugate())

    def involution(self, element=None):
        """Apply complex conjugation in ``field`` (defaults to ``representative``).

        Args:
            element: An element of ``field``, or ``None`` for the representative.

        Returns:
            The complex conjugate.
        """
        target = self.representative if element is None else self.field(element)
        return target.conjugate()

    def is_totally_positive(self):
        """Check total positivity at all real embeddings using exact ``AA`` arithmetic."""
        return is_totally_positive_in_real_subfield(self.representative)

    def ideal_valuations_above(self, ell):
        """Return the tuple of prime-ideal valuations above ``ell`` in ``Q(zeta_d)``.

        Args:
            ell: A rational prime.

        Returns:
            tuple: One valuation per prime ideal of ``field`` above ``ell``.

        Raises:
            ValueError: If ``ell`` is not prime.
        """
        ell = _validated_integer(ell, "ell")
        if not is_prime(ell):
            raise ValueError(f"ell must be a rational prime. Got {ell}.")
        fractional_ideal = self.field.ideal(self.representative)
        return tuple(
            Integer(fractional_ideal.valuation(prime_ideal))
            for prime_ideal in self.field.primes_above(ell)
        )


def cyclotomic_discriminant_representative(terms_or_coordinates, d):
    r"""Compute :class:`CyclotomicDiscriminantRepresentative` at index ``d``.

    Args:
        terms_or_coordinates: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.
        d: A cyclotomic index supported by the coordinates.

    Returns:
        CyclotomicDiscriminantRepresentative: :math:`\delta_d(c)`.

    Raises:
        ValueError: If ``d < 3``, no generator supports ``d``, or
            :math:`s_d(c)` is odd.

    Examples:
        For the README knot ``J``, the index ``6`` gets contributions
        ``-12`` from ``(1,2,3)`` and ``60`` from ``(5,2,3)``; the prime ``5``
        has odd valuation, which is the obstruction at ``(6, 5)``::

            sage: from gaknot import cyclotomic_discriminant_representative
            sage: J = {(1, 2, 3): 1, (1, 2, 5): 1, (1, 3, 5): 1, (1, 5, 6): -1, (5, 2, 3): 1}
            sage: delta = cyclotomic_discriminant_representative(J, 6)
            sage: delta.representative, delta.sign_prefactor
            (720, -1)
            sage: delta.term_scalars
            (((1, 2, 3), 1, -12), ((5, 2, 3), 1, 60))
            sage: delta.ideal_valuations_above(5), delta.is_totally_positive()
            ((1,), True)
            sage: cyclotomic_discriminant_representative({(1, 2, 3): 1}, 6)
            Traceback (most recent call last):
            ...
            ValueError: Primary rank sum s_6(c)=1 is odd; signed discriminant requires signature-zero (even-rank) coordinates.
    """
    d = _validated_integer(d, "d")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")

    collected = collect_coordinate_mapping(terms_or_coordinates)
    contributing = [
        (triple, coeff)
        for triple, coeff in collected.items()
        if d in _cached_cyclotomic_support(*triple)
    ]
    if not contributing:
        raise ValueError(
            f"Cyclotomic index d={d} is not supported by the supplied coordinates."
        )

    signed_rank_sum = sum((coeff for _, coeff in contributing), Integer(0))
    reduced_rank = sum((abs(coeff) for _, coeff in contributing), Integer(0))
    if signed_rank_sum % 2 != 0:
        raise ValueError(
            f"Primary rank sum s_{d}(c)={signed_rank_sum} is odd; signed "
            "discriminant requires signature-zero (even-rank) coordinates."
        )

    # Use exact integer parity for (-1)^(s_d/2) so negative half-sums never
    # produce Python floats.
    half_sum = signed_rank_sum // 2
    sign_prefactor = Integer(1) if (half_sum % 2 == 0) else Integer(-1)

    F = cyclotomic_field_cached(d)
    term_scalars = []
    product_value = F(sign_prefactor)
    for (M, p, q), coeff in contributing:
        h_val = _cached_cyclotomic_hermitian_scalar(M, p, q, d)
        term_scalars.append(((M, p, q), coeff, h_val))
        product_value *= h_val ** coeff

    return CyclotomicDiscriminantRepresentative(
        d=d,
        field=F,
        signed_rank_sum=signed_rank_sum,
        reduced_rank=reduced_rank,
        sign_prefactor=sign_prefactor,
        representative=product_value,
        term_scalars=tuple(term_scalars),
    )


def _gamma_matrix(m):
    """Return the ``(m-1) x (m-1)`` upper-bidiagonal matrix ``Gamma_m``."""
    m = _validated_integer(m, "m")
    return _immutable_matrix(
        matrix(
            ZZ,
            m - 1,
            m - 1,
            lambda i, j: 1 if i == j else (-1 if j == i + 1 else 0),
        )
    )


def cabled_torus_seifert_matrix(M, p, q):
    r"""Return the Seifert matrices :math:`V=-\Gamma_p\otimes\Gamma_q` and :math:`A=V^{(M)}`.

    :math:`\Gamma_m` is the upper-bidiagonal :math:`(m-1)\times(m-1)` matrix
    with ``1`` on the diagonal and ``-1`` above it.  The cabled matrix
    :math:`A` is the :math:`M\times M` block matrix with :math:`V` on and
    below the block diagonal and :math:`V^T` above it.

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.

    Returns:
        tuple: ``(V, A)``, immutable integer matrices.

    Raises:
        ValueError: If ``(M, p, q)`` is not a valid generator.

    Examples:
        ::

            sage: from gaknot import cabled_torus_seifert_matrix
            sage: V, A = cabled_torus_seifert_matrix(2, 2, 3)
            sage: V
            [-1  1]
            [ 0 -1]
            sage: A
            [-1  1|-1  0]
            [ 0 -1| 1 -1]
            [-----+-----]
            [-1  1|-1  1]
            [ 0 -1| 0 -1]
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    V_mut = -_gamma_matrix(p).tensor_product(_gamma_matrix(q))
    if M == 1:
        A = copy(V_mut)
    else:
        blocks = [
            [copy(V_mut) if row >= col else copy(V_mut.transpose()) for col in range(M)]
            for row in range(M)
        ]
        A = block_matrix(blocks)
    return _immutable_matrix(V_mut), _immutable_matrix(A)


@dataclass(frozen=True)
class SeifertMatrixPrimaryCheck:
    r"""Independent Seifert-matrix verification record for ``(M, p, q)`` at ``d``.

    Attributes:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: The cyclotomic index checked.
        field: The field :math:`\mathbb Q(\zeta_d)`.
        V: The torus Seifert matrix :math:`V`.
        A: The cabled Seifert matrix :math:`V^{(M)}`.
        eigenvector: The lifted eigenvector :math:`\widetilde v`.
        gamma_p_identity_holds: Whether the bidiagonal identity holds for
            :math:`\Gamma_p`.
        gamma_q_identity_holds: Whether it holds for :math:`\Gamma_q`.
        eigenvalue_equation_holds: Whether
            :math:`(zA - A^T)\widetilde v = 0`.
        hermitian_pairing_value: :math:`\widetilde v^*(A + A^T)\widetilde v`.
        norm_factor: :math:`(1+z)(1+z^{-1})`.
        scalar_value: :math:`h_{M;p,q}(z)`.
        scalar_identity_holds: Whether the trace-transfer identity holds.

    Examples:
        See :func:`seifert_matrix_primary_check`.
    """

    M: Integer
    p: Integer
    q: Integer
    d: Integer
    field: object = dataclass_field(repr=False)
    V: object = dataclass_field(repr=False)
    A: object = dataclass_field(repr=False)
    eigenvector: object = dataclass_field(repr=False)
    gamma_p_identity_holds: bool
    gamma_q_identity_holds: bool
    eigenvalue_equation_holds: bool
    hermitian_pairing_value: object
    norm_factor: object
    scalar_value: object
    scalar_identity_holds: bool


def seifert_matrix_primary_check(M, p, q, d):
    r"""Verify Proposition 3.1 directly against the cabled Seifert matrix :math:`V^{(M)}`.

    Checks the corrected bidiagonal eigenvector identity

    .. math::

        \Gamma_m^T u_m(\xi) = -\xi\,\Gamma_m u_m(\xi),

    the lifted eigenvalue equation :math:`(zA - A^T)\widetilde v = 0`, and the
    Hermitian trace-transfer identity

    .. math::

        \widetilde v^*(A + A^T)\widetilde v
        = h_{M;p,q}(z)\,(1+z)(1+z^{-1}).

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: An index in the support of ``(M, p, q)``.

    Returns:
        SeifertMatrixPrimaryCheck: The values and the result of each check.

    Raises:
        ValueError: If ``d`` is not in the support.

    Examples:
        ::

            sage: from gaknot import seifert_matrix_primary_check
            sage: check = seifert_matrix_primary_check(1, 2, 3, 6)
            sage: check.hermitian_pairing_value, check.norm_factor, check.scalar_value
            (-36, 3, -12)
            sage: check.eigenvalue_equation_holds, check.scalar_identity_holds
            (True, True)
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    d = _validated_integer(d, "d")
    if d not in _cached_cyclotomic_support(M, p, q):
        raise ValueError(
            f"Cyclotomic index d={d} is not in the support of ({M}, {p}, {q})."
        )

    V, A = cabled_torus_seifert_matrix(M, p, q)
    F = cyclotomic_field_cached(d)
    z = F.gen()
    w = z ** M
    xi_p = w ** (q * inverse_mod(q, p))
    xi_q = w / xi_p

    gamma_p = _gamma_matrix(p)
    gamma_q = _gamma_matrix(q)
    u_p = vector(F, [1 - xi_p ** (-j) for j in range(1, p)])
    u_q = vector(F, [1 - xi_q ** (-j) for j in range(1, q)])

    gamma_p_ok = bool(gamma_p.transpose() * u_p == -xi_p * (gamma_p * u_p))
    gamma_q_ok = bool(gamma_q.transpose() * u_q == -xi_q * (gamma_q * u_q))

    base_vec = vector(F, [a * b for a in u_p for b in u_q])
    lifted_vec = _immutable_vector(
        vector(F, [z ** (-i) * entry for i in range(M) for entry in base_vec])
    )

    eigen_ok = bool((z * A - A.transpose()) * lifted_vec == 0)
    pairing_val = lifted_vec.conjugate().dot_product(
        (A + A.transpose()) * lifted_vec
    )
    norm_factor = (1 + z) * (1 + z.conjugate())
    scalar_val = _cached_cyclotomic_hermitian_scalar(M, p, q, d)
    scalar_ok = bool(pairing_val == scalar_val * norm_factor)

    return SeifertMatrixPrimaryCheck(
        M=M,
        p=p,
        q=q,
        d=d,
        field=F,
        V=V,
        A=A,
        eigenvector=lifted_vec,
        gamma_p_identity_holds=gamma_p_ok,
        gamma_q_identity_holds=gamma_q_ok,
        eigenvalue_equation_holds=eigen_ok,
        hermitian_pairing_value=pairing_val,
        norm_factor=norm_factor,
        scalar_value=scalar_val,
        scalar_identity_holds=scalar_ok,
    )
