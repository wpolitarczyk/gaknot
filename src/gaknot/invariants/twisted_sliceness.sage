r"""Twisted Alexander sliceness obstruction for GA-knots: square tests.

Theorem 1 of notes/ga-twisted-sliceness.tex states that a slice, or more
generally 2-solvable, GA-knot has, in each prime-power degree n, a
deck-invariant metabolizer L such that the zero-surgery order P_chi is a
square in F[t] for every nonzero character chi of prime-power order
vanishing on L. Every root of P_chi is a root of unity (Lemma 2), so by
Proposition 4 the square condition does not depend on the coefficient
field and is decided by the odd part of P_chi.

SquareCertificate and square_certificate implement the exact odd-part
algorithm of Section 5 of the note, with a self-checking certificate.
"""

from dataclasses import dataclass

from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic


# ----------------------------------------------------------------------
# Step 1: odd parts and square certificates
# ----------------------------------------------------------------------

def _validated_polynomial(P):
    """Return P as a nonzero univariate polynomial over a field of characteristic zero.

    Polynomials over an integral domain such as ZZ move to its fraction field.

    Raises:
        TypeError: P is not a univariate polynomial.
        ValueError: P is zero or its coefficients have positive characteristic.
    """
    if not isinstance(getattr(P, "parent", lambda: None)(), PolynomialRing_generic):
        raise TypeError(f"Expected a univariate polynomial, got {type(P)}.")
    base = P.base_ring()
    if base.characteristic() != 0:
        raise ValueError("Coefficients must lie in a field of characteristic zero.")
    if not base.is_field():
        P = P.change_ring(base.fraction_field())
    if P.is_zero():
        raise ValueError("The zero polynomial has no odd part.")
    return P


def odd_part_and_root(P):
    r"""Return ``(O, g)`` with ``P.monic() == O * g**2`` and ``O`` square-free.

    This is the algorithm of Section 5 of the note. Start with ``U = P`` and
    ``O = 1``. While ``U`` is not constant, put ``G = gcd(U, U')`` and let
    ``B = U/G`` be the radical of ``U``, whose roots are those of
    multiplicity at least ``k`` in ``P`` at the ``k``-th pass. Replace ``O`` by
    ``O*B/gcd(O,B)^2``, which toggles exactly those roots, and ``U`` by ``G``.

    A root of multiplicity ``m`` lies in ``B_1, ..., B_m``. It ends in ``O``
    exactly when ``m`` is odd, and ``floor(m/2)`` of these radicals have even
    index, so ``g`` is the product of the even-index radicals. All gcds are
    monic, so ``O`` and ``g`` are monic.

    Args:
        P: A nonzero univariate polynomial over a field of characteristic
            zero, or over an integral domain of characteristic zero.

    Returns:
        The monic odd part ``O`` and the monic ``g``, in the parent of ``P``
        (over its fraction field when the base ring is not a field).

    Raises:
        TypeError: P is not a univariate polynomial.
        ValueError: P is zero or has coefficients of positive characteristic.
    """
    P = _validated_polynomial(P)
    one = P.parent().one()
    U, O, g = P.monic(), one, one
    index = 0
    while U.degree() > 0:
        index += 1
        G = U.gcd(U.derivative()).monic()
        B = U // G
        common = O.gcd(B).monic()
        O = (O * B) // common ** 2
        if index % 2 == 0:
            g *= B
        U = G
    return O.monic(), g.monic()


def odd_part(P):
    """Return the monic product of the roots of ``P`` of odd multiplicity.

    See :func:`odd_part_and_root` for the algorithm, accepted inputs and errors.
    """
    return odd_part_and_root(P)[0]


@dataclass(frozen=True)
class SquareCertificate:
    """Exact record that a polynomial is or is not a square.

    ``order == odd_part * square_root**2`` with all three polynomials monic
    and ``odd_part`` square-free. For a polynomial whose roots are roots of
    unity, such as an order P_chi of a GA-knot, Proposition 4 of the note
    shows that it is a square over any field exactly when ``odd_part == 1``.
    A nonconstant odd part, together with this identity and
    ``gcd(odd_part, odd_part') == 1``, certifies failure of the square test.
    """

    order: object
    odd_part: object
    square_root: object

    @property
    def field(self):
        """Return the coefficient field of the certificate."""
        return self.order.base_ring()

    @property
    def is_square(self):
        """Return whether the certified polynomial is a square."""
        return self.odd_part.degree() == 0

    def verify(self):
        """Recheck every claim of the certificate from its polynomials.

        Returns:
            True when all checks pass.

        Raises:
            ValueError: A check fails, naming the first failing claim.
        """
        order, odd, root = self.order, self.odd_part, self.square_root
        parent = order.parent()
        if odd.parent() is not parent or root.parent() is not parent:
            raise ValueError("All certificate polynomials must share one parent.")
        if order.is_zero() or not order.is_monic():
            raise ValueError("The certified order must be nonzero and monic.")
        if not odd.is_monic() or not root.is_monic():
            raise ValueError("The odd part and square root must be monic.")
        if order != odd * root ** 2:
            raise ValueError("The identity order == odd_part * square_root**2 fails.")
        if odd.gcd(odd.derivative()).degree() > 0:
            raise ValueError("The odd part is not square-free.")
        return True


def square_certificate(P):
    """Return the :class:`SquareCertificate` of the monic normalization of ``P``.

    Accepted inputs and errors are those of :func:`odd_part_and_root`.
    """
    P = _validated_polynomial(P)
    odd, root = odd_part_and_root(P)
    return SquareCertificate(P.monic(), odd, root)
