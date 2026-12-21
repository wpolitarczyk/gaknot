from gaknot.invariants.ckp import ckp_torus_knot_data


def twisted_alexander_torus_knot(knot, character):
    r"""Compute the metabelian twisted Alexander representative of T(p,q).

    For a character on the r-fold cover, where r divides p and m=p/r,
    the exterior Fox quotient extends Conway--Kim--Politarczyk, Proposition
    3.3, to

    .. math::

        \frac{(1-t^{mq})^r}
             {(1-t^q)\prod_{j=0}^{r-1}(t^m\zeta_q^{a_j}-1)}.

    For r=p this gives the original representative with the same sign.
    For a nontrivial character the quotient is the order of twisted H_1
    up to units. For the trivial character it retains the pole at t=1
    from twisted H_0, as in the original torsion convention.

    Args:
        knot: A positive torus knot T(p,q).
        character: A Character on the same knot's r-fold branched cover,
            with r >= 2 dividing p. No prime-power assumption is needed.

    Returns:
        The fixed rational function over the q-th cyclotomic field.
    """
    return ckp_torus_knot_data(knot, character).exterior_twisted_alexander
