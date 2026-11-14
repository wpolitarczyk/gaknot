# Implementation task for Gemini through Antigravity CLI

Implement the algebraic-sliceness decision procedure for gaknot according to
`IMPLEMENTATION-PLAN-algebraic-sliceness.md` in this repository. The user has
authorized implementation, including the necessary code, tests, and documentation.
Do the implementation, not another proposal. Read the complete plan before editing.

Working directory:

```text
/Users/wojtek/git-projects/math/papers/Lando-graph/Rudolph-conjecture/gaknot
```

The adjacent corrected manuscript `../algebraically-slice-ga-knots.tex` is the
mathematical specification. Read the relevant proofs and the accompanying audit
`../review/mathematical-audit-2026-11-11.md`. The script
`../review/check_note.py` and recorded results `../review/check_results.json`
provide reference computations. Do not import that script as a library or parse
Markdown/LaTeX to obtain fixtures at test runtime.

Read applicable repository instructions and inspect Git status first. Preserve
existing changes, including the implementation plan and this brief. Keep edits
inside gaknot; use the adjacent research materials as read-only references.
Leave the result uncommitted for review. Do not push, publish, release, or change
global CLI settings. Do not switch to another model if Gemini is unavailable;
report that limitation.

Implement the required stages in the plan:

1. Immutable cabling-coordinate and result records, signed coordinate collection,
   exact signature screening, and cyclotomic support enumeration.
2. Relative inertness tests and exact valuation-parity arithmetic, with complete
   certificates, public exports, and convenience methods on
   `GeneralizedAlgebraicKnot`.
3. Optional exact cyclotomic scalar/discriminant diagnostics and independent
   number-field and Seifert-matrix checks.
4. Yanagida's ordinary torus-knot Blanchfield formula as an independent backend,
   including the primary-cofactor and normalization derivation and comparisons
   described in step 6. Consult Theorem 1.1 and Remark 2.1 at
   https://arxiv.org/html/2602.07575v2. The existing twisted backend is not the
   ordinary algebraic-sliceness test.
5. Regression fixtures, meaningful correctness tests, README/API documentation,
   an executable tutorial, and changelog updates.

The lattice-search extension in step 8 of the plan is optional and can be deferred
explicitly. Complete the single-knot decision and its required validation first.
Keep `.sage` files as source of truth and follow the existing preparse workflow;
do not hand-edit generated Python files.

Pay particular attention to these correctness constraints:

- Use original winding parameters when accumulating outer winding products;
  sort `(p,q)` only in emitted torus-generator keys.
- Preserve negative and repeated coordinate coefficients. Coordinate cancellation
  must not modify the knot's structural description.
- Use exact sparse rational signature jumps. Do not reduce coordinates modulo two
  before checking signatures.
- Search all relevant primes dividing contributing `M*p*q`, including primes not
  dividing `d`. `(6,5)` must detect an obstruction for `R30`.
- Distinguish ramification over Q from ramification in the relative CM extension.
  Even multiplicative order alone does not establish inertness.
- Preserve negative valuations, the signed-discriminant prefactor, and exact
  arithmetic. The default decision must not construct number fields or depend on
  a generic norm solver.
- An absent or failed computation is not a zero obstruction. Return algebraic
  order 1, 2, or infinity only when the necessary checks are complete; propagate
  genuine failures rather than returning a misleading Boolean.
- The full Alexander polynomial of the knot is not a signed product of collected
  coordinates. Different cyclotomic indices remain distinct primary components.
- Do not identify Yanagida's numerator evaluated at a root with the manuscript's
  primary Hermitian coefficient without deriving the conversion. Verify the
  primary-cofactor factor and compare modulo norms as specified in the plan.
- If implementing lattice searches, compute the saturated integer signature
  kernel and lift its binary parity kernel. The slice lattice has the same
  integer rank as the signature kernel; its index is the power of two.

Required regression outcomes include:

```text
K + (-K): algebraic order 1
positive trefoil: infinite algebraic order
R30: zero signatures, algebraic order 2,
     obstruction pairs (6,5), (10,3), (30,3), (30,5)
2*R30: algebraic order 1 with nonzero coordinates
psi_k(R30), 1 <= k <= 30: order 1 for even k, order 2 for odd k
```

Include actual-knot API tests using the realization of `R30` in the plan, and
the other stated algebraically slice relation fixtures. Validate the arithmetic
using a bounded independent sample of prime-ideal valuations and Seifert-matrix
computations, not only tests duplicating the production formulas.

Locate an existing Sage environment before running checks. Sage was not on the
preparing agent's noninteractive PATH; do not assume it is uninstalled. Inspect
available Conda environments and project configuration as needed, without changing
global environments or installing a new Sage distribution. Run focused tests,
then the full existing suite through the project's Makefile and the new tutorial.
If an environment problem prevents validation, state exactly which commands ran,
which did not, and what remains unverified. Never claim recorded historical audit
results as newly executed tests.

Continue through implementation and correction of failures. At completion, report
the changed modules and public API, the mathematical normalization used, actual
test commands and results, remaining limitations or deferred optional work, and
the final Git status. A mathematical mismatch is a reason to investigate and
document a blocker, not to weaken assertions or fabricate a successful result.
