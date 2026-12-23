# Metabelian twisted signatures

Signature jumps of metabelian twisted Blanchfield forms for iterated torus
knots. See the [metabelian signatures](../reference/metabelian-signatures.rst)
reference page.

## Metabelian signature jumps of common-`p` iterated torus knots

The first end-to-end twisted-signature interface supports one positive
iterated torus knot whose cabling layers have a common first parameter:

```text
T(p,q_1; p,q_2; ...; p,q_l).
```

The character must be defined on the `p`-fold branched cover. The knot
description is ordered from the innermost companion to the outermost pattern,
whereas character values follow the homology decomposition from the outermost
layer inward. For example, the double cover of `T(2,3;2,5)` has one outer
`Z/5Z` generator and no inner character coordinates:

```python
from sage.all import QQ
from gaknot import (
    BranchedCoverHomology,
    Character,
    GeneralizedAlgebraicKnot,
    iterated_torus_metabelian_signature_function,
    iterated_torus_metabelian_signature_jumps,
)

cable = GeneralizedAlgebraicKnot.iterated_torus_knot(
    [(2, 3), (2, 5)]
)
cable_h1 = BranchedCoverHomology(cable, 2)
cable_character = Character(
    cable_h1,
    [[[QQ(1) / 5], []]],
)

twisted = iterated_torus_metabelian_signature_jumps(
    cable,
    cable_character,
)

print(twisted.orbit.a_values)          # (4, 1)
print(twisted.orbit.phase_arguments)   # (4/5, 1/5)
print(twisted.satellite_result.case)   # ordinary_companion
print(twisted.unresolved_arguments)    # (0,)
```

The computation converts the outer Smith-basis character to its exact deck
orbit, applies Yanagida's torus-pattern formulas, and then applies the
divisible-winding branch of Theorem 4.19. The inner iterated torus knot enters
through its ordinary Levine--Tristram signature at each phase selected by the
orbit.

The returned object records signature *jumps*, not a globally normalized full
twisted signature function. It separates proved jumps from unresolved local
contributions. In particular, Yanagida's formulas exclude `t=1`, and some
characters also produce positive-dimensional exceptional primary modules.
Those roots appear in `unresolved_arguments`; they are never silently assigned
jump zero. Use `total_profile.known_jump_at(x)` to inspect the proved part, or
`total_profile.jump_at(x)` when a complete value is required. The latter raises
`NotImplementedError` at a coverage gap.

For a nontrivial prime-power-order character, the package can proceed one step
further when `t=1` is the only unresolved root:

```python
signature = iterated_torus_metabelian_signature_function(
    cable,
    cable_character,
)

# The averaged twisted signature is normalized to vanish at t=1.
print(signature(0))            # 0
print(signature(QQ(1) / 10))   # 2

# BCP-II, Theorem 4.14(b): this is sign_av_omega(tau)-sign_av_1(tau).
print(signature.casson_gordon_signature_difference_at(QQ(1) / 10))  # -2
```

Theorem 4.14 proves that the corresponding metabelian Blanchfield form is
representable. Its total signature jump is therefore zero, which determines
the missing jump at `t=1` from the known nontrivial-root jumps; representability
also gives the normalization `sigma_av(1)=0`. The returned diagnostic record
retains the original coverage-aware jump result so that this inference remains
visible. If Yanagida's formula leaves an exceptional nontrivial root unresolved,
the function-level call still raises `NotImplementedError`: the zero-total-jump
condition determines only the sum of missing contributions, not their separate
locations.

## One nondivisible outer cabling stage

The high-level API can also assemble the nondivisible branch of BCP-II,
Theorem 4.19, for one outer cabling stage.  Starting from a character on the
satellite's `n`-fold cover, it performs all of the following bookkeeping:

1. removes the outer pattern and constructs the `h=gcd(n,w)` induced
   characters on the companion's `n/h`-fold cover;
2. retains the exact outer-pattern phase paired with each character;
3. computes the twisted signature-jump profile of every induced companion
   character independently; and
4. applies the substitutions `phase_j * t^(w/h)` and takes the direct sum
   prescribed by Theorem 4.19.

The current implementation can compute those lower-cover profiles when the
remaining inner companion is a positive common-`p` iterated torus knot and
its induced cover degree equals `p`.  For instance, the four-cover of
`T(2,3;2,5)` has two induced characters on the double cover of `T(2,3)`, so
its companion side lies in this domain:

```python
from gaknot import iterated_torus_nondivisible_signature_jumps

# ``four_cover_character`` is the character constructed in the preceding
# "Induced characters" example.  ``outer_pattern_profile`` must be the
# separately calculated four-dimensional twisted profile of the outer
# T(2,5) pattern, including every known jump and every coverage gap.
nondivisible = iterated_torus_nondivisible_signature_jumps(
    cable,
    four_cover_character,
    outer_pattern_profile,
)

print([chi.values for chi in nondivisible.induced_characters])
# [[1/3], [2/3]]
print(nondivisible.phase_arguments)  # (3/5, 2/5)
print(nondivisible.satellite_result.case)  # metabelian_companion
```

The outer `pattern_profile` is a required argument rather than something the
function fabricates internally.  Yanagida's currently implemented explicit
matrices compute an `m`-dimensional representation of a pattern `T(m,q)`.  In
a genuinely nondivisible outer stage, the cover degree `n` differs from the
winding `w`, so those matrices do not supply the required `n`-dimensional
profile of `T(w,q)`.  Passing a profile with the wrong `cover_degree` is an
error, and passing no genuine calculation is not interpreted as a zero
pattern contribution.  This explicit boundary keeps the implemented part of
the cabling theorem mathematically honest while providing the full transport
and assembly pipeline for profiles obtained by a future formula or another
method.

## Tutorials

The executed notebooks on this topic:

- [04 - Metabelian twisted signature functions](../tutorials/04_metabelian_twisted_signatures.ipynb)
- [05 - Nondivisible satellite signature assembly](../tutorials/05_nondivisible_satellite_signatures.ipynb)
