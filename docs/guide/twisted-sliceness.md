# Twisted Alexander sliceness obstructions

The sliceness criterion of the [note on twisted sliceness](../notes.md),
with certificates that can be checked independently. See the
[twisted sliceness](../reference/twisted-sliceness.rst) reference page.

## Twisted Alexander sliceness obstructions

`twisted_sliceness_obstruction` tests the criterion of the
[mathematical note](https://github.com/wpolitarczyk/gaknot/blob/master/notes/ga-twisted-sliceness.tex), which follows Miller and
Powell [[MP18]](../references.rst). If a GA-knot is slice, or only 2-solvable, then in every
prime-power degree `n` the group $H_1(\Sigma_n K)$ has a deck-invariant
metabolizer on which every nonzero character of prime-power order gives a
zero-surgery twisted homology order that is a square:

```python
from gaknot import GeneralizedAlgebraicKnot, twisted_sliceness_obstruction

def cable(l):
    return GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, l)])

# The Hedden--Kirk--Livingston knot C_13 # T(2,15) # -C_15 # -T(2,13).
J = (
    cable(13)
    + GeneralizedAlgebraicKnot.torus_knot(2, 15)
    + (-cable(15))
    + (-GeneralizedAlgebraicKnot.torus_knot(2, 13))
)

result = twisted_sliceness_obstruction(J, 2)
print(result.verdict)                      # obstructed
print(result.obstructing_primes)           # (3, 5, 13)
print(result.record(3).failing_lines)      # ((0, 1), (1, 0), (1, 1), (1, 2))
print(result.verify())                     # True

# A ribbon knot is never obstructed.
T25 = GeneralizedAlgebraicKnot.torus_knot(2, 5)
print(twisted_sliceness_obstruction(T25 + (-T25), 2).verdict)  # inconclusive
```

The [note](../notes.md) explains every step of this procedure exactly and
proves each one. Its Section 6.5 draws the procedure as a flowchart (Figure 1),
with each step pointing to the result it rests on, and Section 6.6 tabulates
where the analysis of the deck-action blocks is implemented and what is
deliberately left out. The rest of this page summarizes the steps.

Each prime $q$ of $|H_1|$ is decided separately. It is obstructed when
$|H_q|$ is not a square, when a self-dual block of the deck action on $H_q$
has odd length (then no invariant metabolizer exists), or when no deck-invariant subspace of order-$q$
characters of dimension between $\lceil \kappa/e \rceil$ and $\kappa$ has
every line passing the square test, where $|H_q| = q^{2\kappa}$ and $q^e$ is
the exponent of $H_q$. With `exact_subgroups=True`, primes of higher exponent
are also searched for a deck-invariant subgroup of characters of order exactly
$q^\kappa$, testing characters of every order. By default (`rigid=True`) a
prime the subspace search leaves open is instead searched over sums of
invariant submodules of the blocks $H_u$, testing characters of every order.
A candidate group $\Xi$ must satisfy
$\operatorname{type}(\Xi_u) = \operatorname{type}(C_{-u}/\Xi_{-u})$ on every
block, where $C_u$ holds the characters supported on $H_u$; this holds for the
annihilator of a metabolizer of any invariant linking form, so the obstruction
needs no form. On elementary blocks it says $\xi_u + \xi_{-u} = d_u$ for every
dual pair, and in odd degree the rigidity of equivariant linking forms
(Politarczyk, arXiv:2612.12781, Thm. 5.2.6) shows that no better filter is
available without the form. This search replaces `exact_subgroups`, and
`rigid=False` restores the earlier behaviour. Characters are grouped into
deck and Galois orbits so that each orbit costs one twisted computation, and a
line is evaluated only when the search reaches it, so a witness found early
leaves most lines untouched. An obstructed record stores the full order
certificate of every failing line, and `verify()` recomputes these orders and
reruns the search. An obstruction shows that the knot is not 2-solvable, hence
not slice. An `inconclusive` result is not evidence of sliceness.

By default the search ignores the linking form, because gaknot does not
compute linking forms of GA-knots. If you know the form, pass it on the
structural basis of $H_1$ as a `StructuralLinkingForm`. Candidate character
groups must then annihilate an isotropic subgroup of the right order, and an
`inconclusive` record names the surviving metabolizer. The driver checks that
the form is well defined, symmetric, nonsingular and deck-invariant, but it
cannot check that it is the true linking form, so an obstruction that needs
the form is reported as conditional. In odd degree a supplied form is rarely
worth the trouble: the module determines the form up to equivariant isometry
(Politarczyk, arXiv:2612.12781, Thm. 5.2.6), so the default block search
already uses everything the module and the isometry class of the form can
give; a supplied form only says which of these isometric forms is the true one.
The note proves this for elementary blocks. The example below is in degree
two, where the form on the singular block `t + 1` is not determined by the
module and a supplied form matters:

```python
from gaknot import BranchedCoverHomology, StructuralLinkingForm

H = BranchedCoverHomology(T25 + (-T25), 2)
form = StructuralLinkingForm.diagonal(H, [1, -1])  # lambda + (-lambda)
result = twisted_sliceness_obstruction(T25 + (-T25), 2, linking_form=form)
print(result.verdict)                                   # inconclusive
print(result.record(5).subgroup_search.metabolizer)     # ((1, 4),)

wrong = StructuralLinkingForm.diagonal(H, [1, 1])
print(twisted_sliceness_obstruction(T25 + (-T25), 2, linking_form=wrong))
# ... obstructed at q = 5: not 2-solvable, hence not slice,
#     if the supplied linking form is correct)
```

## Tutorials

The executed notebooks on this topic:

- [09 - Twisted Alexander sliceness obstructions](../tutorials/09_twisted_sliceness.ipynb)
- [11 - Finite characters, the deck action and blocks](../tutorials/11_characters_deck_action_and_blocks.ipynb)
- [10 - Comparing the obstructions](../tutorials/10_comparing_obstructions.ipynb)
