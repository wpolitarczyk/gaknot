"""Metabelian Alexander torsion for signed sums of iterated torus knots."""

from sage.all import CyclotomicField, Integer, PolynomialRing, QQ, gcd, lcm, prod

from gaknot.core.gaknot import GeneralizedAlgebraicKnot
from gaknot.invariants.character import Character
from gaknot.invariants.ckp import _validate_positive_torus_character, ckp_torus_knot_data
from gaknot.utils.utility import alexander_polynomial_iterated_knot, mod_one


def twisted_alexander_torus_knot(knot, character):
    r"""Compute the metabelian twisted Alexander representative of T(p,q).

    For a character on the r-fold cover, where r divides p and m=p/r,
    the exterior Fox quotient extends Conway--Kim--Politarczyk, Proposition
    3.3, to

    .. math::

        \frac{(1-t^{mq})^r}
             {(1-t^q)\prod_{j=0}^{r-1}(t^m\zeta_q^{a_j}-1)}.

    For other degrees the general cycle formula uses the Smith basis of
    the original knot. The CKP matrix records remain divisor-specific.
    """
    p, _ = _validate_positive_torus_character(knot, character)
    if p % character.homology.cover_degree == 0:
        return ckp_torus_knot_data(knot, character).exterior_twisted_alexander
    return _cycle_torsion(character)


def _meridian_det(character, t):
    """The shift closes after n sheets with weight t."""
    return (-1) ** (character.homology.cover_degree - 1) * (t - 1)


def _cycle_phases(phases, cycles):
    """Sum the diagonal arguments around each cycle of a monomial matrix."""
    return tuple(
        mod_one(sum(phases[j::cycles], QQ(0))) for j in range(cycles)
    )


def _first_generator_phases(p, q, phases, b):
    r"""Compute the cycle products for X from the known phases of Y.

    Write X=A^q D_x, Y=A^p D_y, with A the meridian and D_y given by
    ``phases``. Choose qk-pL=1, so X^k=A Y^L. The preferred longitude
    is trivial in the metabelian quotient, hence X^p=Y^q=A^(pq) and
    X=(A Y^L)^q A^(-pqL).

    In the b=gcd(n,q) residue classes the shifts by q disappear. Thus
    each X cycle sums q copies of the L successive Y contributions.
    For A^p D_y, moving a diagonal through A^p shifts its index by -p.
    """
    if b == 1:
        # The full deck norm vanishes on the Alexander module.
        return (QQ(0),)
    k = Integer(q).inverse_mod(p)
    length = (q * k - 1) // p
    sums = _cycle_phases(phases, b)
    return tuple(
        mod_one(q * sum(sums[(j - i * p) % b] for i in range(length)))
        for j in range(b)
    )


def _cable_torsion(character, variable, zeta, order):
    r"""Glue exterior torsions recursively in a single cyclotomic field.

    At a layer with cover degree n and winding p the companion meridian
    Y has h=gcd(n,p) cycles. Each block has dimension d=n/h and variable
    u_j equal to its cycle product. Removing the solid torus from the
    pattern multiplies its exterior torsion by det(Y-I). Inserting the
    companion contributes one exterior torsion per block. The gluing
    torus is acyclic over the function field and has unit torsion.

    The Fox denominator det(Y-I) therefore cancels at every cable step.
    At a leaf det(Y-I)=(-1)^n prod(1-u_j). Keeping this denominator
    fixes the signs and H_0 factors consistently with the CKP convention.
    """
    sequence = character.homology.knot.description[0][1]
    p, q = sequence[-1]
    n = character.homology.cover_degree
    h, b = gcd(n, p), gcd(n, q)
    if len(sequence) > 1 and h < n:
        # Use the same ordered closed lifts as the signature calculation.
        # X still needs the individual sheet values, before cycle summation.
        transport = character.induced_companion_characters()
        phases = transport.pattern_phase_orbit.phase_arguments
        meridian_phases = transport.phase_arguments
    else:
        phases = character.outer_torus_pattern_phase_orbit().phase_arguments
        meridian_phases = _cycle_phases(phases, h)

    def phase_root(argument):
        return zeta ** Integer(order * argument)

    # det(I-A^(pq)) / det(I-X) is the determinant of the Fox sum.
    # Since p,q are coprime, gcd(n,pq) = h*b.
    c = h * b
    x_phases = _first_generator_phases(p, q, phases, b)
    fox = (1 - variable ** (p * q // c)) ** c / prod(
        1 - phase_root(angle) * variable ** (q // b) for angle in x_phases
    )
    variables = tuple(
        phase_root(angle) * variable ** (p // h)
        for angle in meridian_phases
    )

    if len(sequence) == 1:
        return (-1) ** n * fox / prod(1 - u for u in variables)

    if h == n:
        # One-dimensional restrictions. The full inner cable enters via
        # its classical Alexander polynomial, with the original windings.
        delta = alexander_polynomial_iterated_knot(sequence[:-1])
        return fox * prod(delta(u) / (u - 1) for u in variables)

    # The character of the j-th copy and its meridian cycle must stay
    # paired. In particular the cycle product uses all n/h phases, even
    # when the single-step phase repeats at every sheet in that cycle.
    return fox * prod(
        _cable_torsion(child, u, zeta, order)
        for child, u in zip(transport.characters, variables)
    )


def twisted_alexander_iterated_torus_knot(knot, character):
    r"""Compute the exterior Fox quotient of a positive iterated torus knot.

    Use the Litherland decomposition of branched-cover homology and
    multiplicativity of Reidemeister torsion under torus gluing.
    Character coordinates are grouped by layer, outermost first.
    The coefficient field contains all phases of the original character.
    Free Smith coordinates use the zero extension specified by Character.

    Divisor covers of ordinary torus knots retain the CKP coefficient field.
    For a cable, companion covers have degree n/gcd(n,p) at each step,
    so the internal torus computation allows arbitrary cover degrees.
    """
    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError("knot must be a GeneralizedAlgebraicKnot object.")
    if not knot.is_iterated_torus_knot():
        raise ValueError("Expected a single positive iterated torus knot.")
    return twisted_alexander_polynomial(knot, character)


def _cycle_torsion(character):
    order = lcm([value.denominator() for value in character.values] or [1])
    knot = character.homology.knot
    if knot.is_negative_torus_knot():
        # Match the field of the positive CKP representative on divisor covers.
        p, q = knot.description[0][1][0]
        if p % character.homology.cover_degree == 0:
            order = q
    field = CyclotomicField(order)
    t = PolynomialRing(field, "t").fraction_field().gen()
    zeta = field.gen()
    if len(knot) == 1:
        return _cable_torsion(character, t, zeta, order)

    # Deleting the common meridian column gives one block per summand.
    # Each separate Fox quotient already divided by the meridian determinant.
    factors = (
        _cable_torsion(character.restrict_to_component(i), t, zeta, order)
        for i in range(len(knot))
    )
    return _meridian_det(character, t) ** (len(knot) - 1) * prod(factors)


def zero_surgery_twisted_alexander_iterated_torus_knot(knot, character):
    """Apply the meridian filling factor in the same sign convention as CKP."""
    exterior = twisted_alexander_iterated_torus_knot(knot, character)
    t = exterior.parent().gen()
    return exterior / _meridian_det(character, t)


def twisted_alexander_polynomial(knot, character):
    r"""Return the exterior Fox quotient of a signed GA-knot in any cyclic degree.

    The marking on an orientation-reversed mirror transports the positive
    meridian, deck action and Smith basis. The recursion therefore uses the
    same phase arguments on either sign. Keep all summands, even inverse pairs.
    """
    if not isinstance(knot, GeneralizedAlgebraicKnot):
        raise TypeError("knot must be a GeneralizedAlgebraicKnot object.")
    if not isinstance(character, Character):
        raise TypeError("Expected a Character object.")
    if character.homology.knot != knot:
        raise ValueError("Character must be defined on the homology of the supplied knot.")
    if knot.is_positive_torus_knot():
        return twisted_alexander_torus_knot(knot, character)
    return _cycle_torsion(character)


def zero_surgery_twisted_alexander(knot, character):
    """Fill the final exterior once, including for a connected sum."""
    exterior = twisted_alexander_polynomial(knot, character)
    return exterior / _meridian_det(character, exterior.parent().gen())


def twisted_alexander_h1_order(knot, character, *, zero_surgery=False):
    """Return the monic twisted H_1 order of the exterior or zero surgery.

    A trivial character contributes H_0 of order t-1, and also H_2 of
    that order after filling. Detect it from all coordinates because
    cancellation may hide these factors in the torsion denominator.
    """
    if not isinstance(zero_surgery, bool):
        raise TypeError("zero_surgery must be a boolean.")
    torsion = zero_surgery_twisted_alexander if zero_surgery else twisted_alexander_polynomial
    result = torsion(knot, character)
    if not any(character.values):
        t = result.parent().gen()
        result *= (t - 1) ** (2 if zero_surgery else 1)
    if result.denominator().degree() > 0:
        raise ArithmeticError("Twisted H_1 order has an unexpected denominator.")
    return result.numerator().monic()
