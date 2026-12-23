# Algebraic concordance

Levine's algebraic concordance class of a GA-knot, decided by signatures and
cyclotomic discriminants. See the
[algebraic concordance](../reference/algebraic-concordance.rst) reference
page.

## Levine algebraic concordance and cyclotomic discriminant obstructions

For any signed connected sum of positive iterated torus knots, `gaknot` can
decide whether its class in Levine's integral algebraic concordance group
$\mathcal{AC}$ is zero (algebraic order `1`), nonzero of order `2`, or of
infinite order (`Infinity`):

```python
from gaknot import (
    GeneralizedAlgebraicKnot,
    algebraic_cabling_coordinates,
    algebraic_concordance_invariants,
    yanagida_discriminant_comparison,
)

# Six-summand realization J of the level-30 signature relation R_30.
J = (
    GeneralizedAlgebraicKnot.torus_knot(2, 3)
    + GeneralizedAlgebraicKnot.torus_knot(2, 5)
    + GeneralizedAlgebraicKnot.torus_knot(3, 5)
    - GeneralizedAlgebraicKnot.torus_knot(5, 6)
    + GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (5, 31)])
    - GeneralizedAlgebraicKnot.torus_knot(5, 31)
)

result = J.algebraic_concordance_invariants(include_discriminants=True)

print(J.is_algebraically_slice())          # False
print(result.algebraic_order)              # 2
print(result.signature_is_zero)            # True
print(result.obstruction_pairs)            # ((6, 5), (10, 3), (30, 3), (30, 5))
print(result.discriminant_at(6).representative)  # 720

# Doubling kills all order-two discriminant obstructions.
two_J = J + J
print(two_J.is_algebraically_slice())      # True
print(two_J.algebraic_concordance_invariants().algebraic_order)  # 1

# Independent verification through Yanagida's ordinary Blanchfield formula.
comparison = yanagida_discriminant_comparison(J)
print(comparison.all_norm_relations_hold)  # True
print(comparison.all_parities_agree)       # True
```

The decision proceeds in two exact stages:

1. **Collected cabling coordinates and signature screening**: each iterated
   torus summand is expanded from outermost to innermost into formal cabled
   torus generators $e_{M;p,q}$, where $M$ accumulates the original outer
   longitudinal winding parameters and $(p,q)$ is sorted only in the emitted
   key. If the sparse exact Levine--Tristram signature jump function is
   nonzero, the class has infinite order in $\mathcal{AC}$ and an exact
   `SignatureJumpWitness` is returned.
2. **Relative inert-prime valuation parities**: when all signature jumps
   vanish, every primary cyclotomic Hermitian component over
   $F_d = \mathbb{Q}(\zeta_d)$ has even rank and zero real signatures. By
   Landherr's classification, the Hasse norm theorem for the quadratic CM
   extension $F_d / F_{0,d} = \mathbb{Q}(\zeta_d) / \mathbb{Q}(\zeta_d+\zeta_d^{-1})$,
   and Hilbert reciprocity at the unique possible finite ramified place, the
   class is algebraically slice if and only if for every supported cyclotomic
   index $d$ and every prime $\ell \mid N(c)$ that is unramified inert in
   $F_d / F_{0,d}$, the valuation parity $\lambda_{d,\ell}(c) \in \mathbb{F}_2$
   vanishes. Otherwise the class has exact order two.

The default decision path uses only exact integer and modular arithmetic without
constructing number fields or invoking a generic norm solver. Passing
`include_discriminants=True` constructs the exact conjugation-invariant
discriminant representatives $\delta_d(c) \in \mathbb{Q}(\zeta_d)$. As an
independent backend, `torus_blanchfield` implements Yanagida's cyclic ordinary
Blanchfield pairing (Theorem 1.1 and Remark 2.1 of [[Y26]](../references.rst)), distinguishing the
uncollected structural satellite blocks of a knot
(`yanagida_satellite_blanchfield_blocks`) from the collected reduced Witt
representative (`yanagida_reduced_witt_blocks`), localizing each cabled block at
$\pi_d(t) = t^{-\varphi(d)/2}\Phi_d(t)$ using its primary cofactor
$Q_d(t) = D(t)/\pi_d(t)$, and verifying the explicit relative-norm conversion to
the manuscript's primary Hermitian scalar. For a divisibility
level $N$, `algebraic_concordance_lattice(N)` computes the saturated integer
signature kernel $L_N$ and lifts its binary parity kernel to an integral basis
of the algebraically slice sublattice $A_N$. Note that `tests/test_torsion_logic.py`
tests torsion elements in cyclic branched-cover homology
$H_1(\Sigma_N(K);\mathbb{Z})$, whereas `tests/test_algebraic_concordance.py`,
`tests/test_cyclotomic_discriminant.py`, and `tests/test_torus_blanchfield.py`
test Levine algebraic concordance and its order-two discriminant torsion. Algebraic
sliceness does not by itself decide topological or smooth sliceness.

## Tutorials

The executed notebooks on this topic:

- [08 - Algebraic sliceness and cyclotomic discriminants](../tutorials/08_algebraic_sliceness_and_discriminants.ipynb)
- [10 - Comparing the obstructions](../tutorials/10_comparing_obstructions.ipynb)
