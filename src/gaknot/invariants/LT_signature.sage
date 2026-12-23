#!/usr/bin/env sage -python

r"""Levine--Tristram signatures for the knot descriptions used by gaknot.

The signature functions in this module are represented by
``SignatureFunction`` objects.  A ``SignatureFunction`` stores a ``Counter``
whose keys are exact points in ``[0, 1)`` and whose values are jump weights.
Crossing a point of weight ``j`` changes the signature by ``2*j``; at the
discontinuity itself the class uses the midpoint value.

There are three levels of input:

* ``(p, q)`` describes the positive torus knot ``T(p, q)``;
* ``[(p_1, q_1), ..., (p_n, q_n)]`` describes an iterated torus knot, starting
  with the innermost knot and listing successive outer cables;
* ``[(sign, knot_description), ...]`` describes a signed connected sum of
  iterated torus knots, where every sign is either ``1`` or ``-1``.

All computations use Sage rational numbers for jump locations.  Keeping the
locations exact is essential: two mathematically equal jumps must become the
same ``Counter`` key so that cancellation works reliably.
"""

from collections import Counter

from gaknot.invariants.signature import SignatureFunction

from sage.all import Integer, gcd, inverse_mod


# ---------------------------------------------------------------------------
# Validation and the elementary torus-knot jump formula
# ---------------------------------------------------------------------------

def _validate_torus_knot_parameters(p, q):
    """Validate the two integer parameters defining a nontrivial torus knot.

    Python booleans need an explicit check because ``bool`` is a subclass of
    ``int``.  Treating ``True`` as the cabling parameter ``1`` would otherwise
    produce a misleading positivity error instead of a type error.
    """
    # Accept both ordinary Python integers and Sage's exact Integer objects.
    if (
        isinstance(p, bool)
        or isinstance(q, bool)
        or not isinstance(p, (int, Integer))
        or not isinstance(q, (int, Integer))
    ):
        raise TypeError('Parameters p and q have to be integers.')

    # Parameters 0, 1, and negative integers do not define the nontrivial
    # positive torus knots supported by this API.
    if p <= 1 or q <= 1:
        raise ValueError('Parameters p and q must be >1.')

    # Coprimality makes T(p, q) a knot rather than a multi-component torus link.
    # It also guarantees that the modular inverse used below exists.
    if gcd(p, q) != 1:
        raise ValueError('Parameters p and q must be relatively prime.')


def _torus_knot_signature_counter(p, q):
    """Return the signature-jump counter for already validated ``p`` and ``q``.

    Validation deliberately lives at the public-entry-point level.  This
    internal helper is shared by the torus and iterated computations so that
    the modular-arithmetic formula has only one implementation.
    """
    # Since gcd(p, q) = 1, p has an inverse modulo q.  It lets us recover the
    # coefficient a in i = a*p + b*q without searching over lattice points.
    p_inv_q = inverse_mod(p, q)
    counter = Counter()

    # Candidate roots lie at x = i/(p*q).  Multiples of p or q are excluded:
    # at those locations one of q*x or p*x is integral and there is no jump.
    for i in range(1, p * q):
        if i % p == 0 or i % q == 0:
            continue

        # Choose the unique representative 0 <= a < q in i = a*p + b*q.
        # Since 1 <= i < p*q and p, q do not divide i, we have a*p + b*q = i
        # with 1 <= a < q and -(p - 1) <= b <= p - 1, b != 0.  Hence
        # floor(a/q + b/p) = floor(i/(p*q)) = 0, and floor(b/p) is -1 for b < 0
        # and 0 for b > 0.
        a_val = (i * p_inv_q) % q
        b_val = (i - a_val * p) // q

        # Integer(i)/(p*q) is a Sage rational, not a floating-point number.
        # Exact keys are necessary when several summands contribute at the
        # same jump location, and Integer(+-1) avoids QQ(-1) from (-1)**(-1).
        counter[Integer(i) / (p * q)] = Integer(1) if b_val > 0 else Integer(-1)

    return counter


def _validate_iterated_torus_knot_description(desc):
    """Validate every cabling pair in an iterated-knot description.

    Errors are annotated with the pair's index so that a bad outer cabling
    parameter can be located in a long description.  The original exception
    category is preserved: container/number type problems remain ``TypeError``
    and mathematically invalid integer values remain ``ValueError``.
    """
    # Lists are the canonical representation, while tuples are accepted for
    # callers who prefer immutable descriptions.
    if not isinstance(desc, (list, tuple)):
        raise TypeError('The variable desc should be a list or tuple.')

    # An empty sequence has no base torus knot and therefore cannot describe
    # an iterated torus knot.
    if len(desc) == 0:
        raise ValueError('The description must contain at least one cabling pair.')

    for i, element in enumerate(desc):
        # Check the pair shape before unpacking it, avoiding low-level unpacking
        # errors with little information about the offending layer.
        if not isinstance(element, (list, tuple)) or len(element) != 2:
            raise ValueError(
                f'Cable parameter at index {i} must be a pair (p, q).'
            )

        p, q = element
        try:
            # Every cable obeys exactly the same numerical contract as a
            # standalone torus knot.
            _validate_torus_knot_parameters(p, q)
        except TypeError as error:
            raise TypeError(
                f'Invalid cable parameter at index {i}: {error}'
            ) from error
        except ValueError as error:
            raise ValueError(
                f'Invalid cable parameter at index {i}: {error}'
            ) from error


def _validate_generalized_algebraic_knot_description(desc):
    """Validate a signed connected sum of iterated torus knots.

    Each outer element must have the form ``(sign, knot_desc)``.  Nested
    validation errors receive the summand index in addition to any cabling
    index already supplied by the iterated validator.
    """
    if not isinstance(desc, (list, tuple)):
        raise TypeError('The variable desc should be a list or tuple.')

    # The empty connected-sum description is intentionally not used as an
    # encoding of the unknot; every public description must contain a summand.
    if len(desc) == 0:
        raise ValueError('The description must contain at least one summand.')

    for i, element in enumerate(desc):
        # Validate structure before unpacking for a stable, contextual error.
        if not isinstance(element, (list, tuple)) or len(element) != 2:
            raise ValueError(
                f'Element at index {i} must be a pair '
                '(sign, knot_description).'
            )

        sign, knot_desc = element
        # Exclude booleans and non-integers explicitly because True == 1,
        # 1.0 == 1, and QQ(1) == 1 in Python/Sage.
        if isinstance(sign, bool) or not isinstance(sign, (int, Integer)):
            raise TypeError(f'Sign at index {i} must be an integer (1 or -1).')
        if sign not in (1, -1):
            raise ValueError(f'Sign at index {i} must be 1 or -1.')

        try:
            # Delegate the nested format and arithmetic checks to the same
            # validator used by the standalone iterated-signature API.
            _validate_iterated_torus_knot_description(knot_desc)
        except TypeError as error:
            raise TypeError(
                f'Invalid knot description at index {i}: {error}'
            ) from error
        except ValueError as error:
            raise ValueError(
                f'Invalid knot description at index {i}: {error}'
            ) from error


# ---------------------------------------------------------------------------
# Public signature constructors
# ---------------------------------------------------------------------------

def LT_signature_torus_knot(p, q):
    """Compute the Levine--Tristram signature of the torus knot ``T(p, q)``.

    The modular-arithmetic implementation visits the ``p*q - 1`` possible
    rational locations once, so its running time is ``O(p*q)``.

    The returned function uses exact rational jump locations and the midpoint
    convention at discontinuities implemented by
    :class:`~gaknot.invariants.signature.SignatureFunction`.

    Args:
        p: First torus parameter, greater than one.
        q: Second torus parameter, greater than one and coprime to ``p``.

    Returns:
        SignatureFunction: The signature function of ``T(p, q)``.

    Raises:
        TypeError: If a parameter is not an integer.
        ValueError: If a parameter is at most one or ``gcd(p, q) != 1``.

    Examples:
        ::

            sage: from gaknot.invariants.LT_signature import LT_signature_torus_knot
            sage: sigma = LT_signature_torus_knot(2, 3)
            sage: sigma
            1/6: -1, 5/6: 1.
            sage: sigma(1/2)
            -2
    """
    # Validate before modular inversion so callers receive an API-level error
    # instead of a low-level arithmetic exception.
    _validate_torus_knot_parameters(p, q)
    return SignatureFunction(counter=_torus_knot_signature_counter(p, q))


def reparametrize(sig_func, p):
    r"""Return the reparametrized function ``theta -> sig_func(p*theta)``.

    A jump at ``x`` has one preimage in every interval ``[k/p, (k+1)/p)``.
    Thus its preimages are ``(x+k)/p`` for ``k = 0, ..., p-1`` and all retain
    the original jump weight.  This is the reparametrization appearing in the
    cable-signature formula (with ``p`` the longitudinal winding number;
    periodicity assumes ``sig_func.total_sign_jump() == 0``).

    Args:
        sig_func: A :class:`~gaknot.invariants.signature.SignatureFunction`.
        p: A positive integer.

    Returns:
        SignatureFunction: The reparametrized function.

    Raises:
        TypeError: If ``sig_func`` or ``p`` has the wrong type.
        ValueError: If ``p < 1``.

    Examples:
        ::

            sage: from gaknot.invariants.LT_signature import LT_signature_torus_knot, reparametrize
            sage: reparametrize(LT_signature_torus_knot(2, 3), 2)
            1/12: -1, 5/12: 1, 7/12: -1, 11/12: 1.
    """
    if not isinstance(sig_func, SignatureFunction):
        raise TypeError('sig_func must be a SignatureFunction.')
    if isinstance(p, bool) or not isinstance(p, (int, Integer)):
        raise TypeError('p must be an integer.')
    p_int = Integer(p)
    if p_int < 1:
        raise ValueError('p must be >= 1.')

    # Read the sparse jump representation directly; sampling function values
    # would lose the exact discontinuity information.
    old_counter = sig_func.jumps_counter
    new_counter = Counter()

    for x, jump_val in old_counter.items():
        # Multiplication of the argument by p wraps around the unit interval p
        # times, so each old jump gives rise to p new jumps.
        for k in range(p_int):
            new_x = (x + k) / p_int
            # Use += because different contributions may meet and cancel at an
            # identical exact rational location.
            new_counter[new_x] += jump_val

    return SignatureFunction(counter=new_counter)


def _iterated_torus_knot_signature_counter(desc):
    """Compute the combined jump counter for an already-validated iterated knot."""
    total_counter = Counter()
    # This is the product of p-values in the outer layers already processed.
    current_p_prod = Integer(1)

    # Work from the outermost cable back toward the innermost torus knot so the
    # required winding-number product is available incrementally.
    for i in range(len(desc) - 1, -1, -1):
        p, q = desc[i]
        # Reuse the elementary torus formula rather than maintaining a second
        # copy of its modular arithmetic here.
        component_counter = _torus_knot_signature_counter(p, q)

        for base_jump, jump_val in component_counter.items():
            if current_p_prod == 1:
                # The outermost pattern is not reparametrized.
                total_counter[base_jump] += jump_val
            else:
                # A jump x in sigma(theta) becomes a jump at (x+k)/w in
                # sigma(w*theta), for k = 0, ..., w-1.
                for k in range(current_p_prod):
                    total_counter[(base_jump + k) / current_p_prod] += jump_val

        # Inner components see this cabling winding number as well as every
        # winding number accumulated from still farther outside.
        current_p_prod *= p

    return Counter({k: v for k, v in total_counter.items() if v != 0})


def LT_signature_iterated_torus_knot_counter(desc):
    r"""Return the combined jump counter of an iterated torus knot.

    If ``desc = [(p_1,q_1), ..., (p_n,q_n)]``, the first pair is the innermost
    torus knot and later pairs are successive cables (with ``p`` the
    longitudinal winding number).  The cable formula is

    ``sigma_{K_{p,q}}(theta) = sigma_K(p*theta) + sigma_{T(p,q)}(theta)``.

    Consequently the component at index ``i`` is reparametrized by the product
    of the ``p`` parameters belonging to all outer layers ``j > i``.  Returning
    a ``Counter`` (with zero cancellations pruned) lets generalized connected
    sums combine sparse jumps without repeatedly constructing temporary
    ``SignatureFunction`` objects.

    Args:
        desc: A list of ``(p, q)`` pairs, innermost first.

    Returns:
        Counter: The map from jump locations to nonzero weights.

    Raises:
        TypeError: If the description or a parameter has the wrong type.
        ValueError: If the description is empty or a pair is invalid.

    Examples:
        ::

            sage: from gaknot.invariants.LT_signature import LT_signature_iterated_torus_knot_counter
            sage: sorted(LT_signature_iterated_torus_knot_counter([(2, 3), (2, 5)]).items())
            [(1/12, -1), (1/10, -1), (3/10, -1), (5/12, 1), (7/12, -1), (7/10, 1), (9/10, 1), (11/12, 1)]
    """
    # Validate the entire input first.  No partial counter is returned if a
    # later layer is malformed.
    _validate_iterated_torus_knot_description(desc)
    return _iterated_torus_knot_signature_counter(desc)


def LT_signature_iterated_torus_knot(desc):
    r"""Compute the Levine--Tristram signature of an iterated torus knot.

    See :func:`LT_signature_iterated_torus_knot_counter` for the description
    order and cable formula.  This wrapper converts the accumulated sparse
    counter to the public
    :class:`~gaknot.invariants.signature.SignatureFunction` representation.

    Args:
        desc: A list of ``(p, q)`` pairs, innermost first.

    Returns:
        SignatureFunction: The signature function of the iterated torus knot.

    Raises:
        TypeError: If the description or a parameter has the wrong type.
        ValueError: If the description is empty or a pair is invalid.

    Examples:
        The ``(2,5)``-cable of the trefoil::

            sage: from gaknot.invariants.LT_signature import LT_signature_iterated_torus_knot
            sage: LT_signature_iterated_torus_knot([(2, 3), (2, 5)])
            1/12: -1, 1/10: -1, 3/10: -1, 5/12: 1, 7/12: -1, 7/10: 1, 9/10: 1, 11/12: 1.
    """
    counter = LT_signature_iterated_torus_knot_counter(desc)
    return SignatureFunction(counter=counter)


def LT_signature_generalized_algebraic_knot(desc):
    """Compute the signature of a signed sum of iterated torus knots.

    Signature is additive under connected sum and changes sign under the
    concordance inverse.  Therefore a summand tagged by ``1`` contributes its
    jump counter and a summand tagged by ``-1`` subtracts that counter.

    Accumulating counters first avoids creating a temporary signature function
    after every addition and allows exact cancellations to happen immediately.

    Args:
        desc: A list of ``(sign, knot_description)`` pairs, with ``sign`` in
            ``{1, -1}`` and each ``knot_description`` a list of ``(p, q)``
            pairs, innermost first.

    Returns:
        SignatureFunction: The signature function of the signed sum.

    Raises:
        TypeError: If the description or an entry has the wrong type.
        ValueError: If a sign or a knot description is invalid.

    Examples:
        A knot and its inverse cancel::

            sage: from gaknot.invariants.LT_signature import LT_signature_generalized_algebraic_knot
            sage: LT_signature_generalized_algebraic_knot([(1, [(2, 3)]), (-1, [(2, 3)])])
            SignatureFunction()
            sage: LT_signature_generalized_algebraic_knot([(1, [(2, 3)]), (1, [(2, 5)])])
            1/10: -1, 1/6: -1, 3/10: -1, 7/10: 1, 5/6: 1, 9/10: 1.
    """
    # Complete validation precedes computation, giving consistent error types
    # and index context even when an invalid summand occurs late in the list.
    _validate_generalized_algebraic_knot_description(desc)

    total_counter = Counter()

    for sign, knot_desc in desc:
        # Obtain sparse component data directly rather than constructing and
        # immediately unpacking an intermediate SignatureFunction.
        component_counter = _iterated_torus_knot_signature_counter(knot_desc)

        if sign == 1:
            # Counter.update performs coefficient-wise addition.
            total_counter.update(component_counter)
        else:
            # Counter.subtract performs coefficient-wise subtraction and keeps
            # negative jump weights, exactly as required for the inverse knot.
            total_counter.subtract(component_counter)

    # SignatureFunction removes any zero entries created by cancellation and
    # precomputes its sorted jump data for efficient later evaluation.
    return SignatureFunction(counter=total_counter)
