#!/usr/bin/env sage -python

r"""Yanagida's ordinary Blanchfield pairing for torus and cabled torus knots.

This module implements the cyclic ordinary Blanchfield pairing from Theorem 1.1
and Remark 2.1 of Koki Yanagida, *Blanchfield pairings and twisted Blanchfield
pairings of torus knots* [Y26]_, together with its satellite
cabling blocks and primary cyclotomic localizations.

Mathematical normalization and conversion to the manuscript's scalar
--------------------------------------------------------------------

For coprime integers :math:`p,q > 1`, let :math:`(r,s)` be the canonical Bezout
pair satisfying :math:`pr + qs = 1` with :math:`-q < r < 0 < s < p`, and put
:math:`g = (p-1)(q-1)/2`.  The symmetric normalized Alexander polynomial is

.. math::

    \Delta_{p,q}(t)
    = t^{-g}\,\frac{(t^{pq}-1)(t-1)}{(t^p-1)(t^q-1)}
    \in \mathbb Z[t, t^{-1}].

Yanagida's polynomial is

.. math::

    B_{p,q}(t)
    = t^{-(p+1)(q+1)/2}\,
      \frac{(1-t^{pr})(1-t^{qs})(t^p-t^q)^2}{(1-t^p)(1-t^q)}
    \in \mathbb Z[t, t^{-1}],

and the pairing numerator on the cyclic Alexander module
:math:`\mathbb Z[t,t^{-1}]/(\Delta_{p,q}(t))` is
:math:`b_{p,q}(t) = t^{pq} B_{p,q}(t)`.  Under the involution
:math:`\bar f(t) = f(t^{-1})`, one has :math:`B_{p,q}(t^{-1}) = b_{p,q}(t)` and
:math:`b_{p,q}(t^{-1}) - b_{p,q}(t) = (1 - t^{pq}) B_{p,q}(t)`, which is an
exact multiple of :math:`\Delta_{p,q}(t)` in :math:`\mathbb Z[t,t^{-1}]`.

For a cabled generator :math:`t = (M,p,q)`, substituting :math:`t \mapsto t^M`
gives the symmetric denominator :math:`D(t) = \Delta_{p,q}(t^M)` and numerator
:math:`b_{M;p,q}(t) = b_{p,q}(t^M)`.  For each supported cyclotomic index
:math:`d \in \mathcal S_{M,p,q}`, choose the self-reciprocal Laurent cyclotomic
factor

.. math::

    \pi_d(t) = t^{-\varphi(d)/2}\,\Phi_d(t) \in \mathbb Z[t,t^{-1}]

and the primary cofactor :math:`Q_d(t) = D(t)/\pi_d(t)`.  On the Chinese
Remainder Theorem summand :math:`\mathbb Q[t,t^{-1}]/(\pi_d(t)) \cong F_d = \mathbb Q(\zeta_d)`
(sending :math:`t \mapsto z = \zeta_d`), the localized linking coefficient of
the CRT generator is

.. math::

    \beta_{t,d}(z)
    = \bigl(b_{M;p,q}(t)\,Q_d(t)^{-1} \bmod \pi_d(t)\bigr)\big|_{t=z}
    = \frac{b_{M;p,q}(z)}{Q_d(z)} \in F_{0,d}^\times.

To relate :math:`\beta_{t,d}(z)` to the manuscript's primary Hermitian scalar
:math:`h_{M;p,q}(z)`, differentiate :math:`D(t) = \pi_d(t) Q_d(t)` at
:math:`t = z = \zeta_d`.  Putting :math:`w = z^M`, :math:`\xi_p = w^{qs}`, and
:math:`\xi_q = w^{pr}` gives

.. math::

    Q_d(z) = \frac{D'(z)}{\pi_d'(z)},
    \qquad
    D'(z) = w^{-g}\,\frac{-Mpq\,z^{-1}(1-w)}{(1-w^p)(1-w^q)}.

Using :math:`pq - (p+1)(q+1)/2 = g - 1`, :math:`w^{2g-1} = w^{-p-q}`,
:math:`w^{-p-q}(w^p-w^q)^2 = -\operatorname{N}_{F_d/F_{0,d}}(w^p-w^q)`, and
:math:`(1-\xi_p)(1-\xi_q)/(1-w) = (w-1)(1-\xi_p^{-1})(1-\xi_q^{-1})/\operatorname{N}_{F_d/F_{0,d}}(w-1)`,
the denominator :math:`(1-w^p)(1-w^q)` cancels identically and yields the
exact conversion identity

.. math::

    \beta_{t,d}(z)
    = \kappa_d(z)\,
      \operatorname{N}_{F_d/F_{0,d}}\!\bigl(\alpha_{t,d}(z)\bigr)\,
      h_{M;p,q}(z),

where

.. math::

    \kappa_d(z)
    = -\pi_d'(z)\,z\,(z - z^{-1})
    = -\Phi_d'(z)\,z^{1 - \varphi(d)/2}(z - z^{-1}) \in F_{0,d}^\times

is the universal uniformizer-to-trace-transfer factor depending **only on**
:math:`d`, and

.. math::

    \alpha_{t,d}(z)
    = \frac{w^p - w^q}{Mpq\,(w - 1)} \in F_d^\times

is the explicit generator-change factor between the CRT generator and the
Seifert-matrix eigenvector.  Dividing :math:`\beta_{t,d}(z)` by
:math:`\kappa_d(z)` gives the trace-normalized Yanagida scalar
:math:`h^{\mathrm{Yan}}_{t,d}(z) = \operatorname{N}(\alpha_{t,d}(z)) h_{M;p,q}(z)`.
Moreover, at even rank :math:`s_d(c) = 2k`, the common factor
:math:`\kappa_d(z)^{2k} = \operatorname{N}(\kappa_d(z)^k)` is itself a norm, so
both :math:`h^{\mathrm{Yan}}_{t,d}(z)` and the raw localized coefficient
:math:`\beta_{t,d}(z)` define the exact same signed-discriminant norm class in
:math:`F_{0,d}^\times/\operatorname{N}(F_d^\times)` as :math:`h_{M;p,q}(z)`.
"""

from dataclasses import dataclass, field as dataclass_field
from functools import lru_cache

from sage.all import (
    Integer,
    LaurentPolynomialRing,
    PolynomialRing,
    QQ,
    ZZ,
    cyclotomic_polynomial,
    euler_phi,
    gcd,
)

from gaknot.core.gaknot import GeneralizedAlgebraicKnot
from gaknot.invariants.algebraic_concordance import (
    AlgebraicCablingCoordinates,
    CablingExpansionTerm,
    _extract_coordinates_from_description,
    _looks_like_coordinate_sequence,
    algebraic_cabling_coordinates,
    algebraic_concordance_invariants,
)
from gaknot.invariants.cyclotomic_discriminant import (
    _validated_integer,
    cyclotomic_field_cached,
    cyclotomic_hermitian_scalar,
    cyclotomic_support,
    normalize_cabling_generator,
    seifert_matrix_primary_check,
)
from gaknot.invariants.torus_twisted_blanchfield import (
    canonical_bezout_coefficients,
)
from gaknot.utils.utility import alexander_polynomial_torus_knot


def laurent_involution(element):
    r"""Apply the Laurent-polynomial involution :math:`f(t) \mapsto \overline{f}(t^{-1})`.

    Coefficients supporting ``.conjugate()`` are complex-conjugated alongside
    inverting the indeterminate :math:`t \mapsto t^{-1}`.

    Args:
        element: An element of an exact univariate Laurent polynomial ring.

    Returns:
        The image :math:`\overline{f}(t^{-1})` in the same ring.

    Raises:
        TypeError: If ``element`` does not belong to an exact univariate
            Laurent polynomial ring.

    Examples:
        ::

            sage: from gaknot import laurent_involution
            sage: R.<t> = LaurentPolynomialRing(QQ)
            sage: laurent_involution(t + 2*t^-3)
            t^-1 + 2*t^3
            sage: K.<w> = CyclotomicField(3)
            sage: S.<s> = LaurentPolynomialRing(K)
            sage: laurent_involution(w*s)
            (-w - 1)*s^-1
    """
    if not hasattr(element, "parent"):
        raise TypeError(
            f"element must belong to an exact univariate LaurentPolynomialRing. Got {type(element)}."
        )
    parent = element.parent()
    if (
        "LaurentPolynomial" not in type(parent).__name__
        or not hasattr(parent, "ngens")
        or parent.ngens() != 1
        or not parent.is_exact()
    ):
        raise TypeError(
            f"element must belong to an exact univariate LaurentPolynomialRing. Got {parent}."
        )
    t = parent.gen()
    exponents = element.exponents()
    coefficients = element.coefficients()
    result = parent.zero()
    for exp, coeff in zip(exponents, coefficients):
        if hasattr(coeff, "conjugate"):
            coeff = coeff.conjugate()
        result += coeff * (t ** (-Integer(exp)))
    return result


def _laurent_shifted_quo_rem(dividend, divisor):
    """Return ``(laurent_ring, min_div_exp, min_den_exp, quotient_poly, remainder_poly)``."""
    laurent_ring = dividend.parent()
    if divisor.parent() != laurent_ring:
        raise TypeError("dividend and divisor must belong to the same Laurent ring.")
    t = laurent_ring.gen()
    poly_ring = PolynomialRing(laurent_ring.base_ring(), "t")
    min_div_exp = Integer(min(dividend.exponents()))
    min_den_exp = Integer(min(divisor.exponents()))
    shifted_num = poly_ring(dividend * (t ** (-min_div_exp)))
    shifted_den = poly_ring(divisor * (t ** (-min_den_exp)))
    quotient_poly, remainder_poly = shifted_num.quo_rem(shifted_den)
    return laurent_ring, min_div_exp, min_den_exp, quotient_poly, remainder_poly


def _laurent_exact_quotient(dividend, divisor):
    r"""Divide two nonzero Laurent polynomials over ``ZZ`` or ``QQ`` exactly.

    Converts both arguments to ordinary polynomials by factoring out their
    minimum exponents, performs exact polynomial ``quo_rem``, and restores the
    Laurent shift.
    """
    if dividend.parent() != divisor.parent():
        raise TypeError("dividend and divisor must belong to the same Laurent ring.")
    if divisor.is_zero():
        raise ZeroDivisionError("Cannot divide by zero Laurent polynomial.")
    if dividend.is_zero():
        return dividend

    laurent_ring, min_div_exp, min_den_exp, quotient_poly, remainder_poly = (
        _laurent_shifted_quo_rem(dividend, divisor)
    )
    if not remainder_poly.is_zero():
        raise ArithmeticError(
            f"Laurent division was not exact: remainder={remainder_poly}."
        )
    t = laurent_ring.gen()
    return laurent_ring(quotient_poly) * (t ** (min_div_exp - min_den_exp))


def _laurent_is_divisible_by(dividend, divisor):
    """Return whether ``divisor`` divides ``dividend`` in their Laurent ring."""
    if dividend.parent() != divisor.parent():
        raise TypeError("dividend and divisor must belong to the same Laurent ring.")
    if dividend.is_zero():
        return True
    if divisor.is_zero():
        return False
    _, _, _, _, rem = _laurent_shifted_quo_rem(dividend, divisor)
    return rem.is_zero()


def _substitute_laurent_power(laurent_poly, M):
    r"""Return :math:`f(t^M)` for a Laurent polynomial :math:`f(t)`."""
    M = _validated_integer(M, "M")
    parent = laurent_poly.parent()
    t = parent.gen()
    result = parent.zero()
    for exp, coeff in zip(laurent_poly.exponents(), laurent_poly.coefficients()):
        result += coeff * (t ** (Integer(exp) * M))
    return result


def _evaluate_laurent_at_unit(laurent_poly, z):
    r"""Evaluate a Laurent polynomial at an invertible element ``z``."""
    if z.is_zero():
        raise ZeroDivisionError("Cannot evaluate Laurent polynomial at zero.")
    parent = z.parent()
    result = parent.zero()
    for exp, coeff in zip(laurent_poly.exponents(), laurent_poly.coefficients()):
        result += parent(coeff) * (z ** Integer(exp))
    return result


def _laurent_mod_cyclotomic_at_root(numerator_laurent, cofactor_laurent, d):
    r"""Compute :math:`(b(t)\,Q_d(t)^{-1} \bmod \pi_d(t))|_{t=\zeta_d}` via ``xgcd``.

    Rather than evaluating :math:`b/D` at a root of :math:`D`, this helper
    reduces :math:`b(t)` and the primary cofactor :math:`Q_d(t) = D(t)/\pi_d(t)`
    in :math:`\mathbb Q[t]/(\Phi_d(t))`, inverts :math:`Q_d(t)` modulo
    :math:`\Phi_d(t)` using the extended Euclidean algorithm in :math:`\mathbb Q[t]`,
    and maps the reduced residue polynomial to :math:`F_d = \mathbb Q(\zeta_d)`.
    """
    d = _validated_integer(d, "d")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    poly_ring = PolynomialRing(QQ, "t")
    t_poly = poly_ring.gen()
    phi_d = poly_ring(cyclotomic_polynomial(d))

    def _mod_pow(base, exp, mod):
        base = base % mod
        res = base.parent().one()
        exp = int(exp)
        while exp > 0:
            if exp % 2 == 1:
                res = (res * base) % mod
            base = (base * base) % mod
            exp //= 2
        return res

    def to_mod_phi(laurent_elem):
        if laurent_elem.is_zero():
            return poly_ring.zero()
        min_exp = Integer(min(laurent_elem.exponents()))
        laurent_t = laurent_elem.parent().gen()
        shifted = poly_ring(laurent_elem * (laurent_t ** (-min_exp)))
        reduced = shifted % phi_d
        if min_exp >= 0:
            return (reduced * _mod_pow(t_poly, int(min_exp), phi_d)) % phi_d
        # Invert t modulo Phi_d(t) via xgcd.
        g_t, inv_t, _ = t_poly.xgcd(phi_d)
        if g_t != 1:
            raise ArithmeticError("t is not invertible modulo Phi_d(t).")
        return (reduced * _mod_pow(inv_t, int(-min_exp), phi_d)) % phi_d

    num_mod = to_mod_phi(numerator_laurent)
    cof_mod = to_mod_phi(cofactor_laurent)
    gcd_poly, cof_inv_mod, _ = cof_mod.xgcd(phi_d)
    if gcd_poly != 1:
        raise ArithmeticError(
            f"Primary cofactor Q_{d}(t) is not invertible modulo Phi_{d}(t); "
            f"gcd={gcd_poly}."
        )
    residue_poly = (num_mod * cof_inv_mod) % phi_d

    F = cyclotomic_field_cached(d)
    z = F.gen()
    return residue_poly(z), residue_poly


@dataclass(frozen=True)
class YanagidaOrdinaryTorusBlanchfield:
    r"""Yanagida's cyclic ordinary Blanchfield data for ``T(p, q)``.

    Implements Theorem 1.1 and Remark 2.1 of [Y26]_ in
    :math:`\mathbb Z[t, t^{-1}]` using finite geometric sums instead of
    rational-function division.

    Attributes:
        p: A torus parameter, as given.
        q: The other torus parameter, as given.
        r: The Bezout coefficient of ``p`` in :math:`rp + sq = 1`, negative.
        s: The Bezout coefficient of ``q``, positive.
        genus: :math:`(p-1)(q-1)/2`.
        laurent_ring: The ring :math:`\mathbb Z[t, t^{-1}]`.
        polynomial_ring: The ring :math:`\mathbb Z[t]`.
        ordinary_alexander: The Alexander polynomial :math:`\Delta(t)`.
        symmetric_alexander: :math:`t^{-g}\Delta(t)`, fixed by the involution.
        B_polynomial: Yanagida's Laurent polynomial :math:`B_{p,q}(t)`.
        numerator: :math:`b(t) = t^{pq} B_{p,q}(t)`, the numerator of the
            form.
        hermitian_defect_quotient: :math:`(\overline b - b)` divided by the
            symmetric Alexander polynomial.
        hermitian_symmetry_holds: Whether that division is exact.
        is_nonsingular: Whether :math:`b` is coprime to :math:`\Delta`.

    Raises:
        ArithmeticError: If the form fails symmetry or nonsingularity.

    Examples:
        See :func:`yanagida_torus_blanchfield`.
    """

    p: Integer
    q: Integer
    r: Integer = dataclass_field(init=False)
    s: Integer = dataclass_field(init=False)
    genus: Integer = dataclass_field(init=False)
    laurent_ring: object = dataclass_field(init=False, repr=False)
    polynomial_ring: object = dataclass_field(init=False, repr=False)
    ordinary_alexander: object = dataclass_field(init=False, repr=False)
    symmetric_alexander: object = dataclass_field(init=False, repr=False)
    B_polynomial: object = dataclass_field(init=False, repr=False)
    numerator: object = dataclass_field(init=False, repr=False)
    hermitian_defect_quotient: object = dataclass_field(init=False, repr=False)
    hermitian_symmetry_holds: bool = dataclass_field(init=False)
    is_nonsingular: bool = dataclass_field(init=False)

    def __post_init__(self):
        p = _validated_integer(self.p, "p")
        q = _validated_integer(self.q, "q")
        r, s = canonical_bezout_coefficients(p, q)
        genus = Integer((p - 1) * (q - 1) // 2)

        poly_ring = PolynomialRing(ZZ, "t")
        laurent_ring = LaurentPolynomialRing(ZZ, "t")
        t = laurent_ring.gen()

        ord_alex = poly_ring(alexander_polynomial_torus_knot(p, q))
        sym_alex = (t ** (-genus)) * laurent_ring(ord_alex)

        # Exact finite geometric sums for (1-t^(pr))/(1-t^p) and (1-t^(qs))/(1-t^q).
        # Since r < 0 < s:
        #   (1 - t^(pr)) / (1 - t^p) = -sum_{k=1..|r|} t^(-k*p)
        #   (1 - t^(qs)) / (1 - t^q) =  sum_{j=0..s-1} t^(j*q)
        r_quotient = -sum(
            (t ** (-k * p) for k in range(1, int(-r) + 1)),
            laurent_ring.zero(),
        )
        s_quotient = sum(
            (t ** (j * q) for j in range(int(s))),
            laurent_ring.zero(),
        )
        half_sum_exp = Integer((p + 1) * (q + 1) // 2)
        B_poly = (
            (t ** (-half_sum_exp))
            * r_quotient
            * s_quotient
            * ((t ** p - t ** q) ** 2)
        )
        numerator = (t ** (p * q)) * B_poly

        # Verify symmetric denominator and modular Hermitian symmetry:
        # B(t^-1) == b(t) and b(t^-1) - b(t) is divisible by Delta(t).
        if laurent_involution(sym_alex) != sym_alex:
            raise ArithmeticError(
                "Symmetric Alexander polynomial is not invariant under t -> t^-1."
            )
        if laurent_involution(B_poly) != numerator:
            raise ArithmeticError(
                "Yanagida polynomial B_{p,q}(t) failed B(t^-1) == t^(pq) B(t)."
            )
        hermitian_diff = laurent_involution(numerator) - numerator
        hermitian_quotient = _laurent_exact_quotient(hermitian_diff, sym_alex)
        symmetry_ok = bool(
            hermitian_diff == hermitian_quotient * sym_alex
        )

        # Nonsingularity on Q[t,t^-1]/(Delta): gcd(numerator, Delta) == 1.
        min_num_exp = Integer(min(numerator.exponents()))
        num_poly_qq = PolynomialRing(QQ, "t")(
            numerator * (t ** (-min_num_exp))
        )
        alex_poly_qq = PolynomialRing(QQ, "t")(ord_alex)
        nonsingular = bool(gcd(num_poly_qq, alex_poly_qq) == 1)
        if not symmetry_ok or not nonsingular:
            raise ArithmeticError(
                f"Yanagida ordinary Blanchfield form failed symmetry={symmetry_ok} "
                f"or nonsingularity={nonsingular} for T({p},{q})."
            )

        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "genus", genus)
        object.__setattr__(self, "laurent_ring", laurent_ring)
        object.__setattr__(self, "polynomial_ring", poly_ring)
        object.__setattr__(self, "ordinary_alexander", ord_alex)
        object.__setattr__(self, "symmetric_alexander", sym_alex)
        object.__setattr__(self, "B_polynomial", B_poly)
        object.__setattr__(self, "numerator", numerator)
        object.__setattr__(
            self,
            "hermitian_defect_quotient",
            hermitian_quotient,
        )
        object.__setattr__(self, "hermitian_symmetry_holds", symmetry_ok)
        object.__setattr__(self, "is_nonsingular", nonsingular)

    def involution(self, element):
        r"""Apply the Laurent involution :math:`f(t) \mapsto f(t^{-1})`.

        Args:
            element: An element coercible into ``laurent_ring``.

        Returns:
            The image under :math:`t \mapsto t^{-1}`.
        """
        return laurent_involution(self.laurent_ring(element))


@lru_cache(maxsize=None)
def _cached_yanagida_torus_blanchfield(p, q):
    """Internal cached constructor for :class:`YanagidaOrdinaryTorusBlanchfield`."""
    return YanagidaOrdinaryTorusBlanchfield(p, q)


def yanagida_torus_blanchfield(p, q):
    """Return cached :class:`YanagidaOrdinaryTorusBlanchfield` for ``T(p,q)``.

    Args:
        p: A torus parameter.
        q: The other torus parameter.

    Returns:
        YanagidaOrdinaryTorusBlanchfield: The data for ``T(p, q)``, cached by
        ``(p, q)`` as given.

    Raises:
        ArithmeticError: If the form fails symmetry or nonsingularity.

    Examples:
        The trefoil::

            sage: from gaknot import yanagida_torus_blanchfield
            sage: Y = yanagida_torus_blanchfield(2, 3)
            sage: Y.r, Y.s, Y.genus
            (-1, 1, 1)
            sage: Y.ordinary_alexander, Y.symmetric_alexander
            (t^2 - t + 1, t^-1 - 1 + t)
            sage: Y.numerator
            -t^2 + 2*t^3 - t^4
            sage: Y.hermitian_symmetry_holds, Y.is_nonsingular
            (True, True)
    """
    p = _validated_integer(p, "p")
    q = _validated_integer(q, "q")
    return _cached_yanagida_torus_blanchfield(p, q)


@dataclass(frozen=True)
class PrimaryBlanchfieldLocalization:
    r"""Localization of a cabled torus Blanchfield block at :math:`\Phi_d(t)`.

    Stores the self-reciprocal uniformizer
    :math:`\pi_d(t) = t^{-\varphi(d)/2}\Phi_d(t)`, the primary cofactor
    :math:`Q_d(t) = D(t)/\pi_d(t)`, the CRT localized coefficient
    :math:`\beta_{t,d}(z) = (b Q_d^{-1} \bmod \pi_d)|_{t=\zeta_d}`, the
    derived uniformizer conversion factor :math:`\kappa_d(z)`, the explicit
    generator-change element :math:`\alpha_{t,d}(z) \in F_d^\times`, and the
    verified identity with the manuscript's scalar :math:`h_{M;p,q}(z)`.

    Attributes:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: The cyclotomic index.
        field: The field :math:`F_d = \mathbb Q(\zeta_d)`.
        pi_d: The uniformizer :math:`\pi_d(t)`.
        cofactor_Q_d: The cofactor :math:`Q_d(t)`.
        residue_polynomial: :math:`b Q_d^{-1} \bmod \pi_d`.
        raw_numerator_at_root: :math:`b(\zeta_d)`.
        cofactor_at_root: :math:`Q_d(\zeta_d)`.
        localized_coefficient: :math:`\beta_{t,d}(\zeta_d)`.
        uniformizer_conversion_factor: :math:`\kappa_d(\zeta_d)`.
        trace_normalized_scalar: :math:`\beta_{t,d}/\kappa_d`.
        generator_change_element: :math:`\alpha_{t,d}(\zeta_d)`.
        generator_change_norm: Its relative norm to :math:`F_{0,d}`.
        manuscript_scalar: :math:`h_{M;p,q}(\zeta_d)`.
        cofactor_is_nontrivial: Whether :math:`Q_d(t) \ne 1`.
        conversion_identity_holds: Whether the trace-normalized scalar equals
            ``generator_change_norm`` times the manuscript scalar.

    Examples:
        See :meth:`CabledTorusBlanchfieldBlock.localize_at`.
    """

    M: Integer
    p: Integer
    q: Integer
    d: Integer
    field: object = dataclass_field(repr=False)
    pi_d: object = dataclass_field(repr=False)
    cofactor_Q_d: object = dataclass_field(repr=False)
    residue_polynomial: object = dataclass_field(repr=False)
    raw_numerator_at_root: object
    cofactor_at_root: object
    localized_coefficient: object
    uniformizer_conversion_factor: object
    trace_normalized_scalar: object
    generator_change_element: object
    generator_change_norm: object
    manuscript_scalar: object
    cofactor_is_nontrivial: bool
    conversion_identity_holds: bool


@lru_cache(maxsize=None)
def _cached_uniformizer_conversion_factor(d):
    r"""Return :math:`\kappa_d(z) = -\pi_d'(z)\,z\,(z-z^{-1}) \in F_{0,d}^\times`."""
    d = _validated_integer(d, "d")
    F = cyclotomic_field_cached(d)
    z = F.gen()
    phi_d = PolynomialRing(ZZ, "t")(cyclotomic_polynomial(d))
    phi_d_prime_z = phi_d.derivative()(z)
    half_euler = Integer(euler_phi(d) // 2)
    kappa = -phi_d_prime_z * (z ** (1 - half_euler)) * (z - z ** (-1))
    if kappa.is_zero() or kappa != kappa.conjugate():
        raise ArithmeticError(
            f"Uniformizer conversion factor kappa_{d} is invalid: {kappa}."
        )
    return kappa


def uniformizer_conversion_factor(d):
    r"""Return the universal :math:`d`-dependent factor :math:`\kappa_d(\zeta_d) \in F_{0,d}^\times`.

    For the self-reciprocal uniformizer :math:`\pi_d(t) = t^{-\varphi(d)/2}\Phi_d(t)`,
    passing from the residue linking coefficient :math:`(b Q_d^{-1} \bmod \pi_d)`
    to the manuscript's trace-transfer convention divides by

    .. math::

        \kappa_d(\zeta_d)
        = -\pi_d'(\zeta_d)\,\zeta_d\,(\zeta_d - \zeta_d^{-1})
        = -\Phi_d'(\zeta_d)\,\zeta_d^{1 - \varphi(d)/2}(\zeta_d - \zeta_d^{-1}).

    Args:
        d: Cyclotomic index, at least ``3``.

    Returns:
        An element of :math:`\mathbb Q(\zeta_d)` fixed by complex
        conjugation.

    Raises:
        ValueError: If ``d < 3``.

    Examples:
        ::

            sage: from gaknot import uniformizer_conversion_factor
            sage: uniformizer_conversion_factor(6)
            3
    """
    d = _validated_integer(d, "d")
    if d < 3:
        raise ValueError(f"Cyclotomic index d must be >= 3. Got {d}.")
    return _cached_uniformizer_conversion_factor(d)


@dataclass(frozen=True)
class CabledTorusBlanchfieldBlock:
    r"""Substituted Yanagida Blanchfield block for a cabled generator ``(M,p,q)``.

    The block is Yanagida's form for ``T(p, q)`` with :math:`t` replaced by
    :math:`t^M`.

    Attributes:
        M: Outer winding product.
        p: The smaller torus parameter.
        q: The larger torus parameter.
        base_blanchfield: The :class:`YanagidaOrdinaryTorusBlanchfield` of
            ``T(p, q)``.
        symmetric_denominator: The symmetric Alexander polynomial at
            :math:`t^M`.
        B_polynomial: :math:`B_{p,q}(t^M)`.
        numerator: :math:`b(t^M)`.
        supported_cyclotomic_indices: The support
            :math:`\mathcal S_{M,p,q}`.
        hermitian_symmetry_holds: Whether the substituted form is Hermitian.
        is_nonsingular: Whether the substituted numerator and denominator are
            coprime.

    Raises:
        ValueError: If ``(M, p, q)`` is not a valid generator.
        ArithmeticError: If the block fails symmetry or nonsingularity.

    Examples:
        See :func:`cabled_torus_blanchfield_block`.
    """

    M: Integer
    p: Integer
    q: Integer
    base_blanchfield: YanagidaOrdinaryTorusBlanchfield = dataclass_field(
        init=False,
        repr=False,
    )
    symmetric_denominator: object = dataclass_field(init=False, repr=False)
    B_polynomial: object = dataclass_field(init=False, repr=False)
    numerator: object = dataclass_field(init=False, repr=False)
    supported_cyclotomic_indices: tuple = dataclass_field(init=False)
    hermitian_symmetry_holds: bool = dataclass_field(init=False)
    is_nonsingular: bool = dataclass_field(init=False)

    def __post_init__(self):
        M, p, q = normalize_cabling_generator(self.M, self.p, self.q)
        base = yanagida_torus_blanchfield(p, q)
        sym_den = _substitute_laurent_power(base.symmetric_alexander, M)
        B_sub = _substitute_laurent_power(base.B_polynomial, M)
        num_sub = _substitute_laurent_power(base.numerator, M)
        support = cyclotomic_support(M, p, q)

        symmetry_ok = bool(
            laurent_involution(sym_den) == sym_den
            and _laurent_is_divisible_by(
                laurent_involution(num_sub) - num_sub,
                sym_den,
            )
        )
        t = base.laurent_ring.gen()
        min_num = Integer(min(num_sub.exponents()))
        min_den = Integer(min(sym_den.exponents()))
        num_poly_qq = PolynomialRing(QQ, "t")(num_sub * (t ** (-min_num)))
        den_poly_qq = PolynomialRing(QQ, "t")(sym_den * (t ** (-min_den)))
        nonsingular = bool(gcd(num_poly_qq, den_poly_qq) == 1)
        if not symmetry_ok or not nonsingular:
            raise ArithmeticError(
                f"Cabled Blanchfield block ({M},{p},{q}) failed symmetry or nonsingularity."
            )

        object.__setattr__(self, "M", M)
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "base_blanchfield", base)
        object.__setattr__(self, "symmetric_denominator", sym_den)
        object.__setattr__(self, "B_polynomial", B_sub)
        object.__setattr__(self, "numerator", num_sub)
        object.__setattr__(self, "supported_cyclotomic_indices", support)
        object.__setattr__(self, "hermitian_symmetry_holds", symmetry_ok)
        object.__setattr__(self, "is_nonsingular", nonsingular)

    def localize_at(self, d):
        r"""Return :class:`PrimaryBlanchfieldLocalization` at :math:`d \in \mathcal S_{M,p,q}`.

        Args:
            d: An index in ``supported_cyclotomic_indices``.

        Returns:
            PrimaryBlanchfieldLocalization: The localized data.

        Raises:
            ValueError: If ``d`` is not in the support.
            ArithmeticError: If an internal consistency check fails.

        Examples:
            For the trefoil at ``d = 6``, the trace-normalized scalar ``-1/3`` is
            the norm ``1/36`` times the manuscript scalar ``-12``::

                sage: from gaknot import cabled_torus_blanchfield_block
                sage: local = cabled_torus_blanchfield_block(1, 2, 3).localize_at(6)
                sage: local.localized_coefficient, local.uniformizer_conversion_factor
                (-1, 3)
                sage: local.trace_normalized_scalar, local.manuscript_scalar
                (-1/3, -12)
                sage: local.generator_change_norm, local.conversion_identity_holds
                (1/36, True)
        """
        d = _validated_integer(d, "d")
        if d not in self.supported_cyclotomic_indices:
            raise ValueError(
                f"Cyclotomic index d={d} is not in the support of ({self.M}, {self.p}, {self.q})."
            )
        return _cached_primary_localization(self.M, self.p, self.q, d)


@lru_cache(maxsize=None)
def _cached_cabled_block(M, p, q):
    """Internal cached constructor for :class:`CabledTorusBlanchfieldBlock`."""
    M, p, q = normalize_cabling_generator(M, p, q)
    return CabledTorusBlanchfieldBlock(M, p, q)


def cabled_torus_blanchfield_block(M, p, q):
    """Return the cached :class:`CabledTorusBlanchfieldBlock` for ``(M, p, q)``.

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.

    Returns:
        CabledTorusBlanchfieldBlock: The block, cached by its arguments.

    Raises:
        ValueError: If ``(M, p, q)`` is not a valid generator.

    Examples:
        ::

            sage: from gaknot import cabled_torus_blanchfield_block
            sage: block = cabled_torus_blanchfield_block(5, 2, 3)
            sage: block.supported_cyclotomic_indices
            (6, 30)
            sage: block.hermitian_symmetry_holds, block.is_nonsingular
            (True, True)
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    return _cached_cabled_block(M, p, q)


@lru_cache(maxsize=None)
def _cached_primary_localization(M, p, q, d):
    """Internal cached primary localization for ``(M, p, q)`` at ``d``."""
    block = _cached_cabled_block(M, p, q)
    laurent_ring = block.base_blanchfield.laurent_ring
    t = laurent_ring.gen()

    phi_d_poly = block.base_blanchfield.polynomial_ring(
        cyclotomic_polynomial(d)
    )
    half_euler = Integer(euler_phi(d) // 2)
    pi_d = (t ** (-half_euler)) * laurent_ring(phi_d_poly)
    if laurent_involution(pi_d) != pi_d:
        raise ArithmeticError(f"Uniformizer pi_{d}(t) is not self-reciprocal.")

    cofactor_Q_d = _laurent_exact_quotient(block.symmetric_denominator, pi_d)
    localized_coeff, residue_poly = _laurent_mod_cyclotomic_at_root(
        block.numerator,
        cofactor_Q_d,
        d,
    )

    F = cyclotomic_field_cached(d)
    z = F.gen()
    w = z ** M
    raw_num_z = _evaluate_laurent_at_unit(block.numerator, z)
    cofactor_z = _evaluate_laurent_at_unit(cofactor_Q_d, z)
    if cofactor_z.is_zero():
        raise ArithmeticError(
            f"Primary cofactor Q_{d}(zeta_{d}) vanished unexpectedly."
        )
    if localized_coeff != raw_num_z / cofactor_z:
        raise ArithmeticError(
            "Polynomial xgcd reduction disagrees with evaluation of b*Q_d^-1."
        )
    if localized_coeff != localized_coeff.conjugate():
        raise ArithmeticError(
            f"Localized Blanchfield coefficient at d={d} is not conjugation-invariant."
        )

    kappa_d = _cached_uniformizer_conversion_factor(d)
    trace_scalar = localized_coeff / kappa_d

    alpha = (w ** p - w ** q) / (M * p * q * (w - 1))
    alpha_norm = alpha * alpha.conjugate()
    h_manuscript = cyclotomic_hermitian_scalar(M, p, q, d)

    identity_ok = bool(
        trace_scalar == alpha_norm * h_manuscript
        and localized_coeff == kappa_d * alpha_norm * h_manuscript
    )
    if not identity_ok:
        raise ArithmeticError(
            f"Derived normalization identity failed for ({M},{p},{q}) at d={d}."
        )

    return PrimaryBlanchfieldLocalization(
        M=M,
        p=p,
        q=q,
        d=d,
        field=F,
        pi_d=pi_d,
        cofactor_Q_d=cofactor_Q_d,
        residue_polynomial=residue_poly,
        raw_numerator_at_root=raw_num_z,
        cofactor_at_root=cofactor_z,
        localized_coefficient=localized_coeff,
        uniformizer_conversion_factor=kappa_d,
        trace_normalized_scalar=trace_scalar,
        generator_change_element=alpha,
        generator_change_norm=alpha_norm,
        manuscript_scalar=h_manuscript,
        cofactor_is_nontrivial=bool(cofactor_Q_d != laurent_ring.one()),
        conversion_identity_holds=identity_ok,
    )


@dataclass(frozen=True)
class YanagidaPrimaryDiscriminantComparison:
    r"""Cross-backend comparison at one primary cyclotomic index ``d``.

    Compares the manuscript's signed discriminant :math:`\delta_d(c)` with both
    the trace-normalized Yanagida discriminant :math:`\delta^{\mathrm{Yan}}_d(c)`
    and the raw localized Yanagida discriminant
    :math:`\delta^{\mathrm{raw\text{-}Yan}}_d(c)` built from
    :math:`\beta_{t,d}(z) = (b Q_d^{-1} \bmod \pi_d)|_{t=\zeta_d}`.

    Attributes:
        d: The cyclotomic index.
        field: The field :math:`F_d = \mathbb Q(\zeta_d)`.
        signed_rank_sum: :math:`s_d(c)`.
        reduced_rank: The sum of the absolute values of the contributing
            coefficients.
        manuscript_discriminant: :math:`\delta_d(c)`.
        yanagida_trace_discriminant: :math:`\delta^{\mathrm{Yan}}_d(c)`.
        yanagida_localized_discriminant:
            :math:`\delta^{\mathrm{raw\text{-}Yan}}_d(c)`.
        trace_norm_witness: An element whose relative norm is the ratio of
            the trace-normalized and manuscript discriminants.
        localized_norm_witness: The same for the localized discriminant.
        trace_ratio_is_explicit_norm: Whether ``trace_norm_witness`` has that
            norm.
        localized_ratio_is_explicit_norm: Whether ``localized_norm_witness``
            has that norm.
        inert_primes: Candidate primes inert in :math:`F_d/F_{0,d}`.
        manuscript_inert_parities: ``(ell, parity)`` pairs from
            :math:`\delta_d(c)`.
        yanagida_trace_inert_parities: The same from the trace-normalized
            discriminant.
        yanagida_localized_inert_parities: The same from the localized
            discriminant.
        obstruction_primes: Inert primes with parity ``1``.
        parities_agree: Whether all three parity lists agree.

    Examples:
        See :func:`yanagida_discriminant_comparison`.
    """

    d: Integer
    field: object = dataclass_field(repr=False)
    signed_rank_sum: Integer
    reduced_rank: Integer
    manuscript_discriminant: object
    yanagida_trace_discriminant: object
    yanagida_localized_discriminant: object
    trace_norm_witness: object
    localized_norm_witness: object
    trace_ratio_is_explicit_norm: bool
    localized_ratio_is_explicit_norm: bool
    inert_primes: tuple
    manuscript_inert_parities: tuple
    yanagida_trace_inert_parities: tuple
    yanagida_localized_inert_parities: tuple
    obstruction_primes: tuple
    parities_agree: bool


@dataclass(frozen=True)
class YanagidaConcordanceComparison:
    r"""Complete cross-backend comparison for a signature-zero knot or vector.

    ``blocks`` (also accessible as :attr:`reduced_witt_blocks`) stores the
    collected reduced Witt representative blocks
    :func:`yanagida_reduced_witt_blocks`, where opposite cabled torus summands
    cancel in the Witt group.

    Attributes:
        coordinates: The collected
            :class:`~gaknot.invariants.algebraic_concordance.AlgebraicCablingCoordinates`.
        blocks: The signed reduced Witt blocks.
        supported_cyclotomic_indices: The tested indices ``d``.
        candidate_primes: Prime divisors of :math:`N(c)`.
        primary_comparisons: One :class:`YanagidaPrimaryDiscriminantComparison`
            per index.
        manuscript_obstruction_pairs: Pairs ``(d, ell)`` obstructed by
            :math:`\delta_d(c)`.
        yanagida_obstruction_pairs: Pairs obstructed by Yanagida's forms.
        all_norm_relations_hold: Whether every norm relation was verified.
        all_parities_agree: Whether every index's parities agree.
        is_algebraically_slice: Whether no pair is obstructed.
        algebraic_order: ``1`` or ``2``.

    Examples:
        See :func:`yanagida_discriminant_comparison`.
    """

    coordinates: AlgebraicCablingCoordinates
    blocks: tuple = dataclass_field(repr=False)
    supported_cyclotomic_indices: tuple
    candidate_primes: tuple
    primary_comparisons: tuple = dataclass_field(repr=False)
    manuscript_obstruction_pairs: tuple
    yanagida_obstruction_pairs: tuple
    all_norm_relations_hold: bool
    all_parities_agree: bool
    is_algebraically_slice: bool
    algebraic_order: Integer

    @property
    def reduced_witt_blocks(self):
        """Return the collected reduced Witt representative blocks."""
        return self.blocks


def yanagida_reduced_witt_blocks(knot_or_terms):
    r"""Return the collected reduced Witt representative blocks.

    Collects like cabled torus generators :math:`(M, p, q)` in the free
    coordinate group :math:`\mathscr C` and cancels opposite summands
    :math:`B \oplus (-B)`, which are metabolic in the Witt group of rational
    Blanchfield forms (and in Levine's algebraic concordance group
    :math:`\mathcal{AC}`).

    Because Witt cancellation discards metabolic pairs, this reduced
    representative returns ``()`` for a formal inverse pair such as
    ``K + (-K)`` even when the underlying Alexander module of ``K # -K`` is
    nonzero.  Use :func:`yanagida_satellite_blanchfield_blocks` on a knot or
    raw knot description to retain uncancelled satellite summands.

    Args:
        knot_or_terms: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.

    Returns:
        tuple: ``(coefficient, CabledTorusBlanchfieldBlock)`` pairs, one per
        generator with nonzero coefficient.

    Examples:
        ::

            sage: from gaknot import GeneralizedAlgebraicKnot, yanagida_reduced_witt_blocks
            sage: T = GeneralizedAlgebraicKnot.torus_knot(2, 3)
            sage: yanagida_reduced_witt_blocks(T - T)
            ()
            sage: [(sign, block.M, block.p, block.q) for sign, block in yanagida_reduced_witt_blocks(T + T)]
            [(2, 1, 2, 3)]
    """
    coords = algebraic_cabling_coordinates(knot_or_terms)
    return tuple(
        (coeff, cabled_torus_blanchfield_block(*triple))
        for triple, coeff in coords.coordinates
    )


def yanagida_satellite_blanchfield_blocks(
    knot_or_terms,
    *,
    reduce_witt=False,
):
    r"""Return the signed tuple of :class:`CabledTorusBlanchfieldBlock` summands.

    For a :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot` (or a raw knot
    description or sequence of :class:`~gaknot.invariants.algebraic_concordance.CablingExpansionTerm` records) with
    ``reduce_witt=False`` (the default), this returns the **uncollected
    structural satellite Blanchfield blocks**
    :math:`(\varepsilon_j, \operatorname{Bl}_{T(p_j,q_j)}(t^{M_j}))` in
    component and outer-to-inner cabling order, without cancelling opposite
    summands.  In particular, for a connected sum such as ``K + (-K)``, both
    the ``+1`` and ``-1`` blocks are preserved so that the returned direct sum
    reflects the actual (metabolic, nonzero) rational Blanchfield form and
    underlying Alexander module rather than collapsing to ``()``.

    When ``reduce_witt=True``, or when ``knot_or_terms`` is already a collected
    coordinate representation (:class:`~gaknot.invariants.algebraic_concordance.AlgebraicCablingCoordinates`, a
    coordinate ``dict``, or a sequence of ``(coeff, (M, p, q))`` pairs), this
    returns the reduced Witt representative
    :func:`yanagida_reduced_witt_blocks`.

    Args:
        knot_or_terms: A knot, a knot description, a sequence of expansion
            terms, or collected coordinates.
        reduce_witt: Whether to return the reduced Witt representative
            instead (keyword only, default ``False``).

    Returns:
        tuple: ``(sign, CabledTorusBlanchfieldBlock)`` pairs.  Without
        reduction there is one pair per cabling stage, with sign ``+1`` or
        ``-1``.

    Examples:
        ::

            sage: from gaknot import GeneralizedAlgebraicKnot, yanagida_satellite_blanchfield_blocks
            sage: T = GeneralizedAlgebraicKnot.torus_knot(2, 3)
            sage: [sign for sign, block in yanagida_satellite_blanchfield_blocks(T - T)]
            [1, -1]
            sage: yanagida_satellite_blanchfield_blocks(T - T, reduce_witt=True)
            ()
    """
    if reduce_witt:
        return yanagida_reduced_witt_blocks(knot_or_terms)

    if isinstance(knot_or_terms, GeneralizedAlgebraicKnot):
        coords = AlgebraicCablingCoordinates.from_knot(knot_or_terms)
        return tuple(
            (term.sign, cabled_torus_blanchfield_block(*term.generator))
            for term in coords.expanded_terms
        )

    if isinstance(knot_or_terms, (list, tuple)) and len(knot_or_terms) > 0:
        if any(isinstance(t, CablingExpansionTerm) for t in knot_or_terms):
            coords = AlgebraicCablingCoordinates.from_expanded_terms(
                knot_or_terms
            )
            return tuple(
                (term.sign, cabled_torus_blanchfield_block(*term.generator))
                for term in coords.expanded_terms
            )
        if not _looks_like_coordinate_sequence(knot_or_terms):
            coords = _extract_coordinates_from_description(knot_or_terms)
            return tuple(
                (term.sign, cabled_torus_blanchfield_block(*term.generator))
                for term in coords.expanded_terms
            )

    return yanagida_reduced_witt_blocks(knot_or_terms)


def yanagida_discriminant_comparison(knot_or_terms):
    r"""Compare Yanagida's localized Blanchfield forms with the manuscript criterion.

    Requires signature-zero coordinates.  At every supported cyclotomic index
    ``d``, constructs the localized CRT coefficients
    :math:`\beta_{t,d}(z) = (b Q_d^{-1} \bmod \pi_d)|_{t=\zeta_d}`, verifies the
    explicit relative-norm identities with :math:`\delta_d(c)`, and computes the
    inert-prime valuation parities directly from prime-ideal factorizations in
    :math:`F_d = \mathbb Q(\zeta_d)`.

    Args:
        knot_or_terms: Anything
            :func:`~gaknot.invariants.algebraic_concordance.algebraic_cabling_coordinates`
            accepts.

    Returns:
        YanagidaConcordanceComparison: The comparison at every supported
        index.

    Raises:
        ValueError: If the signature function of the coordinates is not
            zero.
        ArithmeticError: If an internal consistency check fails.

    Examples:
        For the README knot ``J``, both backends find the same obstruction
        pairs::

            sage: from gaknot import yanagida_discriminant_comparison
            sage: J = {(1, 2, 3): 1, (1, 2, 5): 1, (1, 3, 5): 1, (1, 5, 6): -1, (5, 2, 3): 1}
            sage: comparison = yanagida_discriminant_comparison(J)
            sage: comparison.all_norm_relations_hold, comparison.all_parities_agree
            (True, True)
            sage: comparison.yanagida_obstruction_pairs
            ((6, 5), (10, 3), (30, 3), (30, 5))
            sage: primary = comparison.primary_comparisons[0]
            sage: primary.d, primary.manuscript_discriminant, primary.yanagida_trace_discriminant
            (6, 720, 1/45)
            sage: primary.trace_norm_witness
            1/180
    """
    concordance = algebraic_concordance_invariants(
        knot_or_terms,
        include_discriminants=True,
    )
    if not concordance.signature_is_zero:
        raise ValueError(
            "Discriminant comparison requires signature-zero coordinates."
        )

    coords = concordance.coordinates
    blocks = yanagida_reduced_witt_blocks(coords)
    if coords.is_empty:
        return YanagidaConcordanceComparison(
            coordinates=coords,
            blocks=(),
            supported_cyclotomic_indices=(),
            candidate_primes=(),
            primary_comparisons=(),
            manuscript_obstruction_pairs=(),
            yanagida_obstruction_pairs=(),
            all_norm_relations_hold=True,
            all_parities_agree=True,
            is_algebraically_slice=True,
            algebraic_order=Integer(1),
        )

    primary_comparisons = []
    yanagida_obstructions = []

    for comp in concordance.primary_components:
        d = comp.d
        F = cyclotomic_field_cached(d)
        half_sum = comp.signed_rank_sum // 2
        sign_prefactor = Integer(1) if (half_sum % 2 == 0) else Integer(-1)

        manuscript_disc = comp.discriminant.representative
        yan_trace_disc = F(sign_prefactor)
        yan_loc_disc = F(sign_prefactor)
        alpha_prod = F.one()

        for (M, p, q), coeff in comp.contributing_coordinates:
            loc = _cached_primary_localization(M, p, q, d)
            yan_trace_disc *= loc.trace_normalized_scalar ** coeff
            yan_loc_disc *= loc.localized_coefficient ** coeff
            alpha_prod *= loc.generator_change_element ** coeff

        kappa_d = _cached_uniformizer_conversion_factor(d)
        gamma_witness = (kappa_d ** half_sum) * alpha_prod

        trace_norm = alpha_prod * alpha_prod.conjugate()
        loc_norm = gamma_witness * gamma_witness.conjugate()

        trace_norm_ok = bool(yan_trace_disc == trace_norm * manuscript_disc)
        loc_norm_ok = bool(yan_loc_disc == loc_norm * manuscript_disc)

        # Compute inert-prime parities of the Yanagida discriminants directly
        # from prime-ideal valuations in F_d.
        trace_ideal = F.ideal(yan_trace_disc)
        loc_ideal = F.ideal(yan_loc_disc)
        trace_parities = []
        loc_parities = []
        comp_obs = []
        for ell in comp.inert_primes:
            primes_above = F.primes_above(ell)
            trace_vals = {
                Integer(trace_ideal.valuation(P)) for P in primes_above
            }
            loc_vals = {Integer(loc_ideal.valuation(P)) for P in primes_above}
            if len(trace_vals) != 1 or len(loc_vals) != 1:
                raise ArithmeticError(
                    f"Expected uniform valuation above inert prime ell={ell} at d={d}."
                )
            t_par = Integer(next(iter(trace_vals)) % 2)
            l_par = Integer(next(iter(loc_vals)) % 2)
            trace_parities.append((ell, t_par))
            loc_parities.append((ell, l_par))
            if l_par != 0:
                comp_obs.append(ell)
                yanagida_obstructions.append((d, ell))

        trace_parities = tuple(trace_parities)
        loc_parities = tuple(loc_parities)
        parities_ok = bool(
            trace_parities == comp.inert_parities
            and loc_parities == comp.inert_parities
        )

        primary_comparisons.append(
            YanagidaPrimaryDiscriminantComparison(
                d=d,
                field=F,
                signed_rank_sum=comp.signed_rank_sum,
                reduced_rank=comp.reduced_rank,
                manuscript_discriminant=manuscript_disc,
                yanagida_trace_discriminant=yan_trace_disc,
                yanagida_localized_discriminant=yan_loc_disc,
                trace_norm_witness=alpha_prod,
                localized_norm_witness=gamma_witness,
                trace_ratio_is_explicit_norm=trace_norm_ok,
                localized_ratio_is_explicit_norm=loc_norm_ok,
                inert_primes=comp.inert_primes,
                manuscript_inert_parities=comp.inert_parities,
                yanagida_trace_inert_parities=trace_parities,
                yanagida_localized_inert_parities=loc_parities,
                obstruction_primes=tuple(comp_obs),
                parities_agree=parities_ok,
            )
        )

    all_norms_ok = all(
        c.trace_ratio_is_explicit_norm and c.localized_ratio_is_explicit_norm
        for c in primary_comparisons
    )
    all_parities_ok = all(c.parities_agree for c in primary_comparisons) and (
        tuple(yanagida_obstructions) == concordance.obstruction_pairs
    )

    return YanagidaConcordanceComparison(
        coordinates=coords,
        blocks=blocks,
        supported_cyclotomic_indices=concordance.tested_cyclotomic_indices,
        candidate_primes=concordance.candidate_primes,
        primary_comparisons=tuple(primary_comparisons),
        manuscript_obstruction_pairs=concordance.obstruction_pairs,
        yanagida_obstruction_pairs=tuple(yanagida_obstructions),
        all_norm_relations_hold=all_norms_ok,
        all_parities_agree=all_parities_ok,
        is_algebraically_slice=(len(yanagida_obstructions) == 0),
        algebraic_order=(
            Integer(1) if len(yanagida_obstructions) == 0 else Integer(2)
        ),
    )


@dataclass(frozen=True)
class SeifertBlanchfieldPrimaryCheck:
    r"""Direct comparison between the cabled Seifert matrix and Yanagida's block.

    Attributes:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: The cyclotomic index checked.
        seifert_alexander_matches_denominator: Whether check 1 holds.
        seifert_eigen_check: The
            :class:`~gaknot.invariants.cyclotomic_discriminant.SeifertMatrixPrimaryCheck`
            behind check 2.
        blanchfield_localization: The :class:`PrimaryBlanchfieldLocalization`
            at ``d``.
        combined_norm_element: The element whose relative norm appears in
            check 3.
        seifert_to_yanagida_identity_holds: Whether check 3 holds.

    Examples:
        See :func:`seifert_blanchfield_primary_check`.
    """

    M: Integer
    p: Integer
    q: Integer
    d: Integer
    seifert_alexander_matches_denominator: bool
    seifert_eigen_check: object = dataclass_field(repr=False)
    blanchfield_localization: PrimaryBlanchfieldLocalization = dataclass_field(
        repr=False
    )
    combined_norm_element: object
    seifert_to_yanagida_identity_holds: bool


def seifert_blanchfield_primary_check(M, p, q, d):
    r"""Compare the cabled Seifert matrix :math:`A=V^{(M)}` with Yanagida's block at ``d``.

    Verifies:

    1. the Seifert determinant :math:`\det(tA - A^T)` equals
       :math:`t^{Mg}\,D(t)` in :math:`\mathbb Z[t,t^{-1}]`;
    2. the Seifert eigenvector identity
       :math:`\widetilde v^*(A+A^T)\widetilde v = \operatorname{N}(1+z)\,h_{M;p,q}(z)`; and
    3. the direct relation between the Seifert eigenvector pairing and
       Yanagida's localized CRT coefficient:

       .. math::

           \kappa_d(z)\,
           \operatorname{N}_{F_d/F_{0,d}}\!\left(\frac{\alpha_{t,d}(z)}{1+z}\right)
           \widetilde v^*(A+A^T)\widetilde v
           = \beta_{t,d}(z).

    Args:
        M: Outer winding product.
        p: A torus parameter.
        q: The other torus parameter.
        d: An index in the support of ``(M, p, q)``.

    Returns:
        SeifertBlanchfieldPrimaryCheck: The values and the result of each
        check.

    Raises:
        ValueError: If ``d`` is not in the support.

    Examples:
        ::

            sage: from gaknot import seifert_blanchfield_primary_check
            sage: check = seifert_blanchfield_primary_check(1, 2, 3, 6)
            sage: check.seifert_alexander_matches_denominator, check.seifert_to_yanagida_identity_holds
            (True, True)
            sage: check.seifert_eigen_check.scalar_value
            -12
    """
    M, p, q = normalize_cabling_generator(M, p, q)
    d = _validated_integer(d, "d")
    block = cabled_torus_blanchfield_block(M, p, q)
    loc = block.localize_at(d)
    seifert_check = seifert_matrix_primary_check(M, p, q, d)

    poly_ring = PolynomialRing(ZZ, "t")
    t_poly = poly_ring.gen()
    A_poly = seifert_check.A.change_ring(poly_ring)
    seifert_det = (t_poly * A_poly - A_poly.transpose()).det()

    laurent_ring = block.base_blanchfield.laurent_ring
    t_laurent = laurent_ring.gen()
    expected_det = (
        t_laurent ** (M * block.base_blanchfield.genus)
    ) * block.symmetric_denominator
    det_ok = bool(laurent_ring(seifert_det) == expected_det)

    z = loc.field.gen()
    combined_elem = loc.generator_change_element / (1 + z)
    combined_norm = combined_elem * combined_elem.conjugate()
    bridge_ok = bool(
        seifert_check.gamma_p_identity_holds
        and seifert_check.gamma_q_identity_holds
        and seifert_check.eigenvalue_equation_holds
        and seifert_check.scalar_identity_holds
        and loc.conversion_identity_holds
        and (
            loc.uniformizer_conversion_factor
            * combined_norm
            * seifert_check.hermitian_pairing_value
            == loc.localized_coefficient
        )
    )

    return SeifertBlanchfieldPrimaryCheck(
        M=M,
        p=p,
        q=q,
        d=d,
        seifert_alexander_matches_denominator=det_ok,
        seifert_eigen_check=seifert_check,
        blanchfield_localization=loc,
        combined_norm_element=combined_elem,
        seifert_to_yanagida_identity_holds=bridge_ok,
    )
