# Implementation plan: discriminant torsion invariants and algebraic sliceness

Prepared 13 November 2026 against gaknot commit `3740c234396cdf75d8f3275683a591027c6118e4`.

The recommended implementation computes the cyclotomic discriminant obstruction by exact integer arithmetic, reuses the existing ordinary signature calculation, and returns a complete algebraic-sliceness decision with an inspectable certificate. Exact number-field discriminants and an independent ordinary Blanchfield calculation provide diagnostics and validation.

The mathematical specification is the corrected companion manuscript [algebraically-slice-ga-knots.tex](../algebraically-slice-ga-knots.tex), especially the equations labelled `eq:support`, `eq:scalar`, `eq:discriminant`, `eq:inert`, and `eq:valuation`, and Theorem `thm:main`. The earlier Markdown draft contains corrections documented in [the audit](../review/mathematical-audit-2026-11-11.md); do not copy its lattice-rank interpretation. The script [check_note.py](../review/check_note.py) already prototypes support, inertness, valuations, scalar coefficients, and discriminants, but is an audit script with top-level computations and document parsing, not a reusable package module.

The target is Levine algebraic concordance. For the supported signed sums of positive iterated torus knots, the answer is one of: zero class, nonzero class of order two, or infinite-order class. The criterion does not require plane-curve growth inequalities: its satellite and torus-knot ingredients apply to the package's broader positive iterated-torus domain. Algebraic sliceness alone does not decide topological or smooth sliceness.

**1. Introduce collected cabling coordinates and a precise result contract.**

Add `src/gaknot/invariants/algebraic_concordance.sage`. Start with immutable records for a collected coordinate vector and the final result. Proposed public entry points are:

```python
algebraic_cabling_coordinates(knot)
algebraic_concordance_invariants(knot, *, include_discriminants=False)

# Thin, locally importing methods on GeneralizedAlgebraicKnot:
knot.algebraic_concordance_invariants()
knot.is_algebraically_slice()
```

For a signed component with original cable sequence `[(p_1,q_1), ..., (p_r,q_r)]`, walk from outermost to innermost, starting at `M=1`. Add its sign to `(M,min(p_j,q_j),max(p_j,q_j))`, then replace `M` by `M*p_j`, using the **original winding** `p_j`. Sort torus parameters only in the emitted key; interchanging parameters in the cable description changes its winding and generally changes the knot.

Collect signed integer coefficients, remove zeros, and retain source component/layer information separately if requested. Use dictionary addition or `Counter.update`, not the `Counter` addition/subtraction operators that discard negative entries. Do not change the knot's structural description or call these coordinates a unique normal form in algebraic concordance: nontrivial relations exist between their generators.

An empty collected vector is valid and certifies the zero algebraic-concordance class, even though the current knot constructor requires a nonempty description. Coefficients may have arbitrary integer magnitude; the knot constructor itself continues to use signs ±1. A low-level coordinate interface is useful for the manuscript's relation vectors without manufacturing large knot descriptions.

The result should expose:

- `is_algebraically_slice`, `algebraic_order` (`1`, `2`, or Sage `Infinity`), and `reason`;
- collected coordinates and the signature-vanishing result, with a nonzero jump witness when applicable;
- the tested cyclotomic indices and candidate rational primes;
- all tested parity values, nonzero obstruction pairs, and whether the parity stage was completed;
- optional per-term valuation contributions and exact discriminant representatives;
- the criterion/convention version needed to reproduce the certificate.

Do not silently interpret skipped or failed computations as vanishing invariants. The Boolean convenience method should propagate arithmetic failures. The finite parity vector is a complete torsion invariant **on the signature kernel**; it should not be presented as a canonical torsion projection for arbitrary nonzero-signature knots.

Acceptance: mixed-winding examples expand correctly; torus symmetry is respected; `K + (-K)` has empty coordinates without modifying either input; repeated positive and negative terms collect correctly.

**2. Reuse the exact signature calculation as the first decision stage.**

Reuse `LT_signature_torus_knot`, `reparametrize`, and `SignatureFunction.is_zero_everywhere()`. Compute the signature from the collected coordinates, so formally cancelling stages disappear before expensive jump expansion. Compare this with `knot.signature()` in integration tests.

The stored jump weights are half-jumps and their locations are Sage rationals. Test the sparse jump dictionary, rather than evaluating a floating-point grid or traversing every point of a potentially huge common denominator. The knot signature is normalized near 1, so vanishing of all these jumps gives vanishing of the averaged signature function used by the package.

If a jump survives, return infinite algebraic order with its exact location and value. If all jumps vanish, continue to the finite invariants. For every remaining primary component, the Hermitian rank must now be even. Check this as an internal consistency condition.

Acceptance: a trefoil has infinite order; the five-term formal relation `R30` below has zero jumps; signed-coordinate signatures agree exactly with the existing knot API. No Fourier or Dirichlet-character implementation is needed for this stage.

**3. Implement cyclotomic support and finite prime enumeration.**

For each collected generator `t=(M,p,q)`, cache

\[
\mathcal S_t=\{d\mid Mpq:\ d\ge3,\ d'=d/\gcd(d,M),\ d'\mid pq,
\ d'\nmid p,\ d'\nmid q\}.
\]

Enumerate divisors of `M*p*q`; do not factor a large expanded Alexander polynomial. Build a reverse index from `d` to the contributing coordinates. Each individual substituted torus polynomial is squarefree, although sums can have repeated factors. Keep different indices such as `d=15` and `d=30` separate even though their abstract cyclotomic fields are isomorphic: they represent different Alexander-primary components.

The global candidate prime set is the union of prime divisors of `M*p*q` over the nonzero coordinates. This is the same set as the prime divisors of their least common multiple, without needing to construct that integer. It can be restricted for a particular `d` to the union from its contributing terms. Record this finite-support argument in the certificate documentation.

Crucially, do not restrict the prime search to divisors of `d`: `(d,ell)=(6,5)` detects `R30`. Cancelled coordinates need not contribute primes or support to the reduced representative.

The existing `alexander_polynomial()` is the polynomial of the actual knot and ignores concordance signs. A signed product with exponents `c_t` is not that polynomial. Validate support against an individual generator's `Delta_T(t^M)`; use `sum(abs(c_t))` for the rank of the chosen reduced primary representative, not the signed exponent of a formal polynomial product.

Acceptance: supports agree with exact polynomial factorization for small generators; `d=1,2` never occur; the finite prime set includes primes outside `d` when needed.

**4. Implement the inert-pair and valuation formulas.**

Keep these arithmetic helpers in a focused module, proposed as `src/gaknot/invariants/cyclotomic_discriminant.sage`, independent of character and twisted-signature modules.

For a prime `ell`, put `a=v_ell(d)` and `m=d/ell^a`. The pair is unramified inert in the relative extension
\(F_d/F_{0,d}=\mathbb Q(\zeta_d)/\mathbb Q(\zeta_d+\zeta_d^{-1})\)
exactly when

\[
m>\begin{cases}1&\ell=2,\\2&\ell\text{ odd},\end{cases}
\qquad -1\in\langle\ell\bmod m\rangle.
\]

Compute `h=Mod(ell,m).multiplicative_order()`, then require both even `h` and `ell^(h/2) == -1 mod m`. Even order alone is insufficient in a noncyclic unit group. Distinguish relative ramification from ramification over the rationals: primes dividing `d` must not all be excluded. For example, `(6,2)` is a relative unramified inert pair. Conversely `(15,2)` is split: the order is four but its halfway power is not −1.

For supported `d`, put `d'=d/gcd(d,M)`, `u=gcd(d',p)`, `v=gcd(d',q)`, `d_2=d/gcd(d,2)`, and `e=phi(ell^a)`. Define

\[
E_\ell(r)=
\begin{cases}e/\varphi(r)&r>1\text{ is a power of }\ell,\\0&\text{otherwise}.
\end{cases}
\]

Then compute the integer valuation

\[
\nu_{d,\ell}(M,p,q)=e\,v_\ell(Mpq)
 +E_\ell(d')+E_\ell(u)+E_\ell(v)-E_\ell(d_2).
\]

Here `phi(1)=1`, and supported `d'=uv` has two nontrivial coprime factors, so its `E` term vanishes. Initially retain that term to match the specification. “Not a prime power” is the relevant unit condition; “composite” is incorrect because prime powers can be composite. Preserve repeated occurrences among the numerator factors, exact integer division, and negative valuations.

For every inert pair, return

\[
\lambda_{d,\ell}(c)=\sum_{t:d\in\mathcal S_t}c_t\nu_{d,\ell}(t)\pmod2.
\]

Do not reduce the original coordinates modulo two before the signature stage. After signature vanishing, modular reduction is valid for this arithmetic stage. One bit per rational prime suffices for these particular coefficients because their valuations agree at every prime above it; this simplification must not be generalized to arbitrary number-field elements.

The completeness argument is part of the implementation specification: signatures account for real places; split primes impose no norm condition; inert unramified primes impose valuation parity; the cyclotomic CM extension has at most one finite ramified place, whose condition follows from reciprocity after the others vanish. Thus no generic number-field norm solver, prime cutoff, or unit-group computation belongs in the default decision path.

Acceptance: match the audit's direct ideal valuations on a bounded sample, including primes dividing `d`, primes outside `d`, negative valuations, and the special behavior at 2.

**5. Complete the decision API and add exact discriminant diagnostics.**

The default control flow is:

```text
collect coordinates
if empty: return order 1, reason=formal_cancellation
compute exact signature jumps
if nonzero: return order infinity, with jump witness
compute every supported inert-prime parity
if any nonzero: return order 2, with obstruction pairs
return order 1, reason=signature_and_discriminants_vanish
```

Implement the optional exact scalar computation separately, cached by `(M,p,q,d)`. In `F_d`, write `z=zeta_d`, `w=z^M`, and

\[
\xi_p=w^{q(q^{-1}\bmod p)},\quad \xi_q=w/\xi_p,\qquad
h_{M;p,q}(z)=-Mpq\frac{(w-1)(1-\xi_p^{-1})(1-\xi_q^{-1})}{z-z^{-1}}.
\]

Verify nonzero value and exact conjugation invariance. For signature-zero coordinates, set `s_d=sum(c_t)` over supported terms and compute

\[
\delta_d=(-1)^{s_d/2}\prod_t h_t(z)^{c_t}.
\]

Negative coefficients give reciprocal factors in this representative; the prefactor is essential. Use exact integer parity to choose ±1, avoiding Python's floating-point result for negative integer powers of a Python `-1`. Return the field, involution, representative, and the fact that it is defined modulo norms. A field element need not be a canonical representative of its norm class. Coercion into an explicit real subfield can be optional; storing an exactly conjugation-fixed element of `F_d` is sufficient.

Validate total positivity at all real embeddings with exact algebraic arithmetic, and compare its ideal valuations with the formula. These checks are diagnostics, not necessary repeated work for the integer-only decision path.

For a matrix reference calculation use `V=-Gamma_p tensor Gamma_q`, the cabling block matrix with `V` on/below the diagonal and `V^T` above, and the eigenvector in the manuscript. The expected coefficient is `h_t(z)*Norm(1+z)`. Preserve the corrected identity `Gamma_m^T u_m = -xi Gamma_m u_m`. This gives a genuinely different check on the arithmetic formula.

**6. Add Yanagida's ordinary Blanchfield formula as an independent backend.**

Yanagida's [Theorem 1.1 and Remark 2.1](https://arxiv.org/html/2602.07575v2) give a cyclic ordinary pairing. With his normalized symmetric Alexander polynomial `Delta`, canonical `pr+qs=1`, and

\[
B_{p,q}(t)=t^{-(p+1)(q+1)/2}
\frac{(1-t^{pr})(1-t^{qs})(t^p-t^q)^2}{(1-t^p)(1-t^q)},
\]

the numerator is `b=t^(pq)*B`, and the usual linking value is `b/Delta` modulo Laurent polynomials. Hermitian symmetry holds modulo `Delta`. His twisted formulas have additional local hypotheses; the ordinary formula is the relevant input here.

Add `src/gaknot/invariants/torus_blanchfield.sage`, returning the symmetric denominator, numerator class, and involution. Reuse or extract the existing `canonical_bezout_coefficients` helper; its input convention already matches Yanagida. Use exact Laurent-polynomial arithmetic and finite geometric sums to remove apparent denominators. The current Alexander utility returns the ordinary polynomial with constant term 1; multiply by `t^(-g)` to obtain the symmetric normalization, with `g=(p-1)(q-1)/2`.

For `(M,p,q)`, substitute `t^M` into both numerator and denominator. The ordinary satellite splitting assembles these blocks, as described in [Friedl–Leidy–Nagel–Powell, introduction](https://archive.intlpress.com/site/pub/files/_fulltext/journals/hha/2017/0019/0002/HHA-2017-0019-0002-a014.pdf). Keep signed blocks rather than claiming the whole connected-sum module is cyclic.

**Normalization gate:** do not evaluate `b/Delta` at a root of `Delta`, or identify `b(z)` directly with the manuscript's `h_t(z)`. For each primary index choose the self-reciprocal Laurent factor `pi_d=t^(-phi(d)/2)*Phi_d(t)`. For the substituted denominator `D`, set `Q_d=D/pi_d`; the localized linking coefficient on the CRT generator is `b*Q_d^(-1) mod pi_d`. The cofactor is invertible there. This extracts a residue Hermitian form with a specified uniformizer. Derive and document its conversion to the manuscript's trace-transfer convention before comparing rank-one coefficients. A change of generator changes a coefficient by a norm; convention changes may also introduce a factor depending on `d`. Such factors need an explicit derivation, not a fitted sign from one example. At even rank a common scalar changes the signed determinant by a norm, which is useful for comparing the final discriminant obstructions.

Acceptance: exact modular Hermitian symmetry and nonsingularity; small torus and cabled-torus comparisons with Seifert matrices; agreement of final signature-zero discriminant norm classes/obstruction bits across the independent routes. Include several cyclotomic factors of a single torus polynomial so that omission of `Q_d` is detected. This backend strengthens verification and exposes the ordinary pairing; it need not be a runtime dependency of the fast criterion.

**7. Turn the manuscript examples into permanent regression fixtures.**

Store exact relation vectors as structured fixtures; do not parse prose or LaTeX at test runtime. The basic fixture is

\[
R_{30}=e_{1,2,3}+e_{1,2,5}+e_{1,3,5}-e_{1,5,6}+e_{5,2,3}.
\]

| Input | Expected result |
|---|---|
| `K + (-K)` | Algebraic order 1 by coordinate cancellation |
| Positive trefoil | Infinite order, nonzero signature witness |
| `R30` | Zero signatures; order 2; obstruction pairs `(6,5),(10,3),(30,3),(30,5)` |
| `2*R30` | Order 1, nonzero coordinates |
| `psi_2(R30)` | Order 1, nonzero primitive coordinates |
| `psi_k(R30)`, `1 <= k <= 30` | Order 1 for even `k`, order 2 for odd `k` |
| The other five listed relations in the manuscript | Order 1 |

An actual-knot integration fixture for `R30` is

```text
J = T(2,3) + T(2,5) + T(3,5) - T(5,6)
    + T(2,3;5,31) - T(5,31).
```

Check `J` and `J+J` through the public methods. Also check permutation of summands, negation, repeated coefficients, and cancellation of an extra `K+(-K)` pair. Exact representatives include `delta_6(R30)=720`, `delta_10(R30)=1/3`, and `delta_15(R30)=1/2`. For `psi_2(R30)`, retain the `d=60` component: its valuations at `2,3,5` are `2,1,-1`, respectively, and these primes split in the relative extension. It must not be omitted merely because the other components pass.

Put routine arithmetic/API tests in `tests/test_algebraic_concordance.py` and `tests/test_cyclotomic_discriminant.py`; put independent pairing comparisons in `tests/test_torus_blanchfield.py`. Keep a small direct number-field/matrix sample in normal CI and larger searches in an explicitly invoked audit or benchmark. Run the new focused tests, then the existing package suite through `make test`; preserve the existing `.sage` source/preparse workflow.

**8. Add lattice searches only after the single-knot decision is established.**

For a selected finite generator family, form the exact jump matrix `J` and compute its **saturated integer kernel** `L`. Let the columns of `B` be an integer basis of `L`, and let `P` be the matrix of valuation parities on the original generators. Restrict the parity map as `P*B mod 2`.

The slice lattice is the inverse image of its binary kernel, not merely a list of binary vectors. If `K` is a basis of `ker(P*B)` over `F_2`, lift its columns to integer vectors and generate the preimage by those lifts together with `2*I`; use Hermite/Smith normal form to obtain an integer basis, then apply `B`.

For `r=rank_Z(L)` and `s=rank_F2(P*B)`, report

\[
\operatorname{rank}_{\mathbb Z}A=r,\quad [L:A]=2^s,
\quad\dim_{\mathbb F_2}(A/2L)=r-s.
\]

In particular, at level 30, `L=Z*R30` and `A=2Z*R30`. This feature is useful for producing examples but is not required to decide a given knot. Do not reduce an arbitrary rational-nullspace basis modulo two.

**9. Document and deliver in reviewable increments.**

Suggested implementation sequence:

1. Coordinate records/extraction, exact signature gate, and cyclotomic support.
2. Inertness/valuation arithmetic, certificates, public decision methods, and core regression fixtures. This completes the default decision procedure once the reference checks pass.
3. Exact scalar/discriminant diagnostics and independent ideal/matrix checks.
4. Yanagida ordinary pairing, the normalization derivation, and cross-backend checks.
5. README and executable tutorial, changelog, final full-suite validation; optional lattice-search API as a separate extension.

Export the new functions and records through `src/gaknot/__init__.py`, following the existing immutable-result style. Document that the current `tests/test_torsion_logic.py` concerns torsion in branched-cover homology and does not test these algebraic-concordance invariants. Include a tutorial showing the three possible algebraic orders, an explicit local obstruction, an algebraically slice relation with nonzero coordinates, and optional exact discriminants.

Cache support and factorizations by collected triple, splitting tests by `(d,ell)`, and optional fields/scalars by their indices. Do not construct cyclotomic fields in the fast path. Benchmark repeated relation searches separately from correctness tests; jump expansion and integer factorization are the expected practical costs.

The release criterion is a reproducible decision for the full current positive iterated-torus domain, with independently checked arithmetic and no unresolved coverage branches disguised as zero. Constructing an explicit integral metabolizer or a norm preimage is additional functionality, not a prerequisite for this decision certificate.

Preparation checks: inspected the current source and corrected manuscript; independently recomputed exact rational jumps and integer parities for `R30`, `2*R30`, and `psi_k(R30)` for `1 <= k <= 30`. These matched the expected outcomes. The existing audit records 66 direct ideal-valuation checks and eight direct matrix checks; those Sage checks were not rerun during preparation because Sage was unavailable on the current PATH. No package implementation has been changed by this planning task.
