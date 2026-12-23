# Characters and twisted Alexander polynomials

Homology of cyclic branched covers, characters on it, their transport to
satellite companions, and the twisted Alexander polynomials they define.
See the [branched covers](../reference/branched-covers.rst) and
[twisted Alexander](../reference/twisted-alexander.rst) reference pages.

## Branched-cover homology and its elements

`BranchedCoverHomology` computes
`H_1(Sigma_N(K); Z)` for an `N`-fold cyclic branched cover:

```python
from gaknot import BranchedCoverHomology

# H_1 of the double cover of the trefoil is Z/3Z.
h1 = BranchedCoverHomology(trefoil, 2)
print(h1)  # (Z/3Z)[T(2,3)]

generator = h1.element([1])
print(3 * generator == h1.zero())  # True
```

The group retains a structural decomposition by connected-sum component and
satellite layer. Use `h1.invariant_factors` for the sorted structural factors,
`h1.canonical_invariant_factors` for the canonical Smith-normal-form factors,
and `h1.decomposition` for the complete provenance data.

## Characters and twisted Alexander polynomials

A `Character` stores exact values in `Q/Z` on the structural generators of
branched-cover homology. Character values are nested by component, layer, and
generator:

```python
from sage.all import QQ
from gaknot import Character

# There is one component, one layer, and one Z/3Z generator.
character = Character(h1, [[[QQ(1) / 3]]])
print(character(generator))  # 1/3

# This character is on the double cover of T(2,3).
twisted_alexander = character.twisted_alexander_polynomial()
print(twisted_alexander)
```

For a positive torus knot `T(p,q)`, the method reads the cover degree `r`
from the character. Every `r >= 2` is supported. For example,
the six-fold cover of `T(12,5)` has five generators of order five.

```python
knot = GeneralizedAlgebraicKnot.torus_knot(12, 5)
cover = BranchedCoverHomology(knot, 6)
chi = Character(cover, [[[QQ(1) / 5, QQ(2) / 5, 0, 0, 0]]])
print(chi.twisted_alexander_polynomial())
```

The free rank for an arbitrary cyclic cover of a torus knot is
`(gcd(r,p) - 1) * (gcd(r,q) - 1)`. When `r` divides `p`, the group is
`(Z/qZ)^(r-1)` even if `r` has several prime factors.

When $r$ divides $p$, set $m=p/r$ and write $a_j$ for the integer deck
exponents modulo $q$. The geometric sum in the Fox derivative extends
the exterior torsion formula of [CKP23, Proposition 3.3](https://arxiv.org/pdf/1910.01368#page=11)
from $r=p$ to every divisor cover. See also
[Morifuji and Tran, equation (3.1)](https://arxiv.org/pdf/2605.22308#page=5).

$$
\frac{(1-t^{mq})^r}{(1-t^q)\prod_{j=0}^{r-1}(t^m\zeta_q^{a_j}-1)}.
$$

For a nontrivial character the Fox quotient above gives the order of
twisted first homology up to Laurent units. **For the trivial character**,
multiply the exterior torsion by $t-1$ to recover that order. The analogous
correction for the zero-surgery quotient in CKP23, Corollary 3.4, is
$(t-1)^2$. The function `twisted_alexander_h1_order` applies these corrections
automatically.

## Conway--Kim--Politarczyk reconstruction data

The CKP interface retains the representation matrices and Fox determinants
behind the twisted Alexander formula instead of exposing only their quotient:

```python
from gaknot import (
    ckp_torus_knot_data,
    zero_surgery_twisted_alexander_torus_knot,
)

ckp_data = ckp_torus_knot_data(trefoil, character)

print(ckp_data.orbit.a_values)
print(ckp_data.A)                         # A_p(t)
print(ckp_data.c1_image)                  # A_p(t)^q
print(ckp_data.c2_image)                  # t*diag(zeta_q^a_j)
print(ckp_data.relation_holds)             # c1^p = c2^q
print(ckp_data.fox_numerator_determinant)
print(ckp_data.fox_denominator_determinant)
print(ckp_data.exterior_twisted_alexander)
print(zero_surgery_twisted_alexander_torus_knot(trefoil, character))
```

The fields `ckp_data.r` and `ckp_data.m` record the cover degree and `p // r`.
The zero-surgery representative is the exterior quotient times
$(-1)^{r-1}/(t-1)$. The two root-multiplicity tuples cover all $(mq)$-th
roots of unity. Positive multiplicities are zeros, negative values are poles,
and zero means that numerator and denominator factors cancel. The distinction
is important for the displayed rational representatives associated to trivial
characters. For a trivial character, multiply the exterior torsion by
`t-1` or the zero-surgery torsion by `(t-1)^2` to obtain the corresponding
first homology order up to units.

For a signed sum of iterated torus knots with common first cabling parameter
`p`, `knot.ckp_cable_levels()` returns the `s`-levels from CKP Proposition 5.4.
Each immutable level record includes its expanded source terms, collected
signed multiplicities, substitution power `p^s`, formal-cancellation status,
and the cyclotomic root moduli used in the level-separation argument.

## Induced characters on a satellite companion

For the nondivisible branch of BCP-II, Theorem 4.19, put
`h = gcd(n,w)`, where `n` is the satellite-cover degree and `w` is the outer
winding number. The satellite character restricts to `h` characters on the
`n/h`-fold cover of the inner companion. The structural homology decomposition
records those deck-translated copies, and the transport API restores them in
the theorem's order:

```python
# Here n=4, w=2, h=2, and the companion cover has degree two.
cable = GeneralizedAlgebraicKnot.iterated_torus_knot(
    [(2, 3), (2, 5)]
)
four_cover = BranchedCoverHomology(cable, 4)
four_cover_character = Character(
    four_cover,
    [[[QQ(1) / 5], [QQ(1) / 3, QQ(2) / 3]]],
)

transport = four_cover_character.induced_companion_characters()

print(transport.h)                   # 2
print(transport.lower_cover_degree)  # 2
print([chi.values for chi in transport])  # [[1/3], [2/3]]
print(transport.phase_arguments)     # (3/5, 2/5)
```

Entry `j` of the returned record is the paper's character `chi_(j+1)`, namely
the restriction to `t_Q^j iota_n(H_1(Sigma_(n/h)(K)))`. Copy order is
lexicographic across successive cabling layers, so the same operation also
handles a companion with several deeper satellite layers. For the standard
torus-cable infection curve, put `a = transport.pattern_phase_orbit.phase_arguments`.
Each `a[j]` evaluates the character on `t_Q^j q_Q(mu_Q^(-w) eta)`.
The corrected phase `transport.phase_arguments[j]` is the fractional part of `sum(a[j::h])`,
paired with the character at the same index. The closed lift visits all
`n/h` sheets in that cycle, even when their values repeat. In this example
the two sums are `8/5` and `2/5` before reduction modulo one.
The underlying `pattern_phase_orbit` also records the Smith
coordinates of every distinguished deck translate, making the basis and
cyclic starting-point conventions auditable.

## Twisted Alexander polynomials of iterated torus knots

For a single positive iterated cable, `Character.twisted_alexander_polynomial()`
uses Litherland's decomposition at each layer. Cabling parameters can vary
between layers. Both of these examples use the cable defined above.

```python
from gaknot import zero_surgery_twisted_alexander_iterated_torus_knot

# The double cover contributes two ordinary trefoil factors.
chi2 = Character(BranchedCoverHomology(cable, 2), [[[QQ(1) / 5], []]])
print(chi2.twisted_alexander_polynomial())

# The four-fold cover contributes two twisted trefoil factors.
print(four_cover_character.twisted_alexander_polynomial())
print(zero_surgery_twisted_alexander_iterated_torus_knot(
    cable, four_cover_character
))
```

For the outer pattern $P=T(p,q)$, write $n$ for the current cover degree,
$h=\gcd(n,p)$ and $d=n/h$. The image $Y$ of the companion meridian is a
weighted permutation with $h$ cycles. If $a_i$ are the full deck-orbit
arguments in $\mathbb Q/\mathbb Z$, the product around cycle $j$ is

$$
u_j = t^{p/h}\exp\left(2\pi i\sum_{k=0}^{d-1}a_{j+kh}\right).
$$

For $d=1$, the exterior torsion is the pattern torsion times
$\prod_j \Delta_K(u_j)$, where $K$ is the entire inner companion.
For $d>1$, the $j$-th copy uses the induced character on the $d$-fold
companion cover. Gluing exterior torsions gives

$$
\tau_{P(K)}(t)=\tau_P(t)\det(Y-I)\prod_{j=0}^{h-1}\tau_{K,\chi_j}(u_j).
$$

For proofs of the twisted Alexander cabling formulas, see
[Section 3, *Cabling and closed lifts*](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L210)
of the mathematical note. Proposition 2 proves the homology splitting
for every cyclic cover degree and explains why each companion character
is paired with the product around its entire meridian cycle.

The determinant cancels the pattern's Fox denominator. Each companion
contributes its **torsion**, so for a trivial restriction the order of
twisted first homology is divided by $u_j-1$ up to units. This factor
can cancel when the companion cover has positive first Betti number.
For the four-fold example the meridian phases are
$(-1,1,-1,1)/5$ modulo one. The two cycle products are
$\zeta_5^{-2}t$ and $\zeta_5^2t$. The single-sheet values are in
`transport.pattern_phase_orbit.phase_arguments`. The two closed-lift
arguments in `transport.phase_arguments` are already summed modulo one.

The computation uses one cyclotomic field containing all character values.
As elsewhere in `Character`, free Smith coordinates are set to zero.
The CKP representation records returned by `ckp_torus_knot_data` require
$n\mid p$. The general torsion calculation also covers $n\nmid p$.

## Twisted Alexander polynomials of signed sums

Use `twisted_alexander_polynomial` for exterior torsion and
`zero_surgery_twisted_alexander` for the filled manifold. For example,
the three-fold cover of a trefoil and its concordance inverse gives

```python
from sage.all import QQ
from gaknot import (
    GeneralizedAlgebraicKnot, BranchedCoverHomology, Character,
    twisted_alexander_polynomial, zero_surgery_twisted_alexander,
    twisted_alexander_h1_order,
)

K = GeneralizedAlgebraicKnot.torus_knot(2, 3)
J = K + (-K)
coords = [[QQ(1)/2, 0]]
chi = Character(BranchedCoverHomology(J, 3), [coords, coords])
print(chi.restrict_to_component(1).values)          # [1/2, 0]
print([part.values for part in chi.iter_component_characters()])
# [[1/2, 0], [1/2, 0]]
print(twisted_alexander_polynomial(J, chi))         # (t-1)^3, expanded
print(zero_surgery_twisted_alexander(J, chi))       # (t-1)^2, expanded
print(twisted_alexander_h1_order(J, chi, zero_surgery=True))
```

Use `chi.restrict_to_component(i)` for one zero-based summand or
`chi.iter_component_characters()` to visit all summands in their original
order. The iterator indexes the coordinates in one linear pass, preserving
empty layers and the order of repeated companion copies.

For a negative summand the Smith generators and sheet labels are transported
by reflection to the orientation-reversed mirror. In this marking the
character coordinates stay unchanged. For $r$ summands the exterior
representative is $D^{r-1}\prod_i E_i$ with $D=(-1)^{n-1}(t-1)$.
Zero surgery divides this result by $D$ once.

`twisted_alexander_h1_order` returns the monic first-homology order $P_X$
of the exterior by default. Pass `zero_surgery=True` for the order $P_M$
after filling. For $J=K_1\#\cdots\#K_r$, let $k$ count the **nontrivial
character restrictions** and put $a=\max(k-1,0)$. Up to Laurent units,

$$
P_X(J)\doteq D^a\prod_i P_X(K_i),\qquad
P_M(J)\doteq D^{2a}\prod_i P_M(K_i).
$$

Thus when at most one restriction is nontrivial, the component orders
multiply directly. The correction depends on the characters because the
$H_0$ and $H_2$ factors can cancel in the torsion. See Propositions 3 and 4
in [Section 4, *Signed sums and homology orders*](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L279).

## Where the formulas are proved and tested

Start with [notebook 02](../tutorials/02_branched_covers_and_characters.ipynb)
for a worked example of a signed sum. The [mathematical note](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex)
explains the meridian convention and proves the formulas used by the package.

| Calculation | Proof | Implementation | Regression tests |
| --- | --- | --- | --- |
| Torus knots and divisor covers | [Proposition 1](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L145) | [CKP matrices and root tables](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/ckp.sage) | [Fox quotients](https://github.com/wpolitarczyk/gaknot/blob/master/tests/test_ckp.py) and [general cover degrees](https://github.com/wpolitarczyk/gaknot/blob/master/tests/test_twisted_alexander.py) |
| Iterated cabling | [Proposition 2](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L220) | [Character transport](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/character_transport.sage) and [recursive torsion](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/twisted_alexander.sage) | [Cable presentation and cyclic resultants](https://github.com/wpolitarczyk/gaknot/blob/master/tests/test_iterated_torus_twisted_alexander.py) |
| Mirrors and signed sums | [Proposition 3](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L284) | [Component restrictions](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/character.sage) and [exterior torsion](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/twisted_alexander.sage) | [Independent braid and inverse-braid Fox calculations](https://github.com/wpolitarczyk/gaknot/blob/master/tests/test_ga_braid_fox.py) |
| First-homology orders | [Proposition 4](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-torsion.tex#L314) | [Exterior and zero-surgery orders](https://github.com/wpolitarczyk/gaknot/blob/master/src/gaknot/invariants/twisted_alexander.sage) | [Trivial and mixed character restrictions](https://github.com/wpolitarczyk/gaknot/blob/master/tests/test_ga_twisted_alexander.py) |

For the matrices and Fox determinants of the three-fold cover of `T(3,19)`, see
[notebook 07](../tutorials/07_conway_kim_politarczyk_computation.ipynb).

## Tutorials

The executed notebooks on this topic:

- [02 - Branched-cover homology and characters](../tutorials/02_branched_covers_and_characters.ipynb)
- [07 - Reconstructing the Conway–Kim–Politarczyk calculations](../tutorials/07_conway_kim_politarczyk_computation.ipynb)
- [11 - Finite characters, the deck action and blocks](../tutorials/11_characters_deck_action_and_blocks.ipynb)
