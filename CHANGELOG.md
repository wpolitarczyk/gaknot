# Changelog

This file records user-visible changes to `gaknot`. The project follows
[Semantic Versioning](https://semver.org/): a major release identifies a
documented public API that users may rely on, not the completion of every
possible invariant for every generalized algebraic knot.

## Unreleased

### Packaging and releases

- Publish releases with a `Release` workflow. Pushing a tag `vX.Y.Z` on a
  commit of `master` checks that the tag matches the version in
  `pyproject.toml`, `gaknot.__version__`, the README citation and a
  changelog section, runs the tests, builds and checks the sdist and the
  wheel, publishes them to PyPI through trusted publishing, and creates a
  GitHub release with the changelog section as its notes. The checks are
  also available as `scripts/release_check.py`.

## 1.3.0 - 2026-12-23

### Twisted Alexander sliceness obstructions

- Test GA-knots for the twisted Alexander sliceness criterion of the
  [mathematical note](notes/ga-twisted-sliceness.tex) in any prime-power
  degree with `twisted_sliceness_obstruction`, the knot method of the same
  name, or `twisted_sliceness_obstructions` for several degrees. An
  obstruction shows that the knot is not 2-solvable, hence not slice. An
  inconclusive result is not evidence of sliceness.
- Decide each prime of `|H_1|` separately, by a nonsquare order or by a
  complete search for a deck-invariant subspace of order-`q` characters whose
  lines all pass the square test. A search that reaches its node limit is
  recorded as incomplete, never as an obstruction.
- Store the full twisted order certificate of every failing line of an
  obstructed prime. `TwistedSlicenessResult.verify` recomputes these orders and
  reruns the search without the component cache.
- Compute exact odd parts and square certificates of polynomials over
  cyclotomic fields, primary character spaces in structural coordinates, and
  the deck action on branched-cover homology. Group characters into deck and
  Galois orbits, so that each orbit costs one twisted computation, and
  evaluate a line only when the search reaches it.
- Bound candidate subspaces by `kappa`, and obstruct a prime outright when
  `H_1` has no deck-invariant subgroup of the order of a metabolizer. For
  example, `T(2,3) # T(2,3) # T(2,3)` is obstructed in degree three.
- With `exact_subgroups=True`, search primes of higher exponent for a
  deck-invariant subgroup of characters of order exactly `q^kappa`, testing
  characters of every order (`search_passing_subgroup`). Characters of too
  large an order are never evaluated. For example, the sum of the
  `(2,9)`-cable of the trefoil with `±T(4,9)` is obstructed in degree two by
  its order-nine characters, although an invariant line of order-three
  characters passes.
- Optionally filter candidates by a known linking form, given on the
  structural basis as a `StructuralLinkingForm` (`linking_form=`). A candidate
  character group must then annihilate an isotropic subgroup of order
  `q^kappa`, which the result reports as the surviving metabolizer. The form
  is checked to be well defined, symmetric, nonsingular and deck-invariant;
  obstructions that need it are reported as conditional on the form, and
  `verify()` reruns the search with it.
- Split each primary part `H_q` into the blocks `H_u` of the deck action, one
  for each irreducible factor of `t^n - 1` modulo `q`, with `primary_blocks`.
  Each block records its type as a module over the unramified local ring
  `O_u`, its dual block, and projectors on elements and characters. The
  block lengths agree with `v_u(Delta(theta_u))` from the Alexander
  polynomial (W. Politarczyk, arXiv:2612.12781, (5.4.12)).
- Obstruct a prime before any twisted computation when a self-dual block of
  the deck action has odd length, since an invariant metabolizer `L` gives
  `H/L` isomorphic to the dual of `L` (`odd_self_dual_blocks`). This is
  stronger than the earlier check for invariant subgroups of the right
  order: for example `T(2,9) # T(3,4)` is now obstructed in degree three.
  Records report whether an invariant metabolizer exists
  (`invariant_metabolizer_exists`, after W. Politarczyk, arXiv:2612.12781,
  Cor. 1.1.2); the singular block of an even degree is left undecided.
- By default (`rigid=True`), search every prime that the subspace search
  leaves open over sums of deck-invariant submodules of the blocks, testing
  characters of every order (`search_passing_block_subgroup`). A candidate
  must satisfy `type(Xi_u) = type(C_(-u) / Xi_(-u))` on every block, which
  holds for the annihilator of a metabolizer of any invariant linking form, so
  the obstructions stay unconditional. On elementary blocks this says
  `xi_u + xi_(-u) = d_u` for each dual pair, and in odd degree the rigidity of
  equivariant linking forms (W. Politarczyk, arXiv:2612.12781, Thm. 5.2.6)
  makes it the best filter possible without the form itself. The block search
  replaces the `exact_subgroups` search, so the cable sum above is now
  obstructed by default. It is skipped when the subspace witness already
  satisfies the filter; pass `rigid=False` for the earlier behaviour.
- Add the block lemma to the [mathematical note](notes/ga-twisted-sliceness.tex),
  with proof: the annihilator of a metabolizer of any invariant form satisfies
  the blockwise type condition, and on elementary blocks every subgroup that
  satisfies it annihilates a metabolizer of some invariant form. The parity
  test is stated as a corollary. In odd degree, rigidity makes the
  `linking_form=` option unnecessary for anything the module decides.
- Certify that the Hedden--Kirk--Livingston knot is not slice, with a ribbon
  control, in notebook 09.

### Documentation

- Revise and expand the tutorial notebooks. Every notebook now follows one
  layout (summary, prerequisites, worked sections, summary table, exercises
  with collapsed solutions, further reading), writes formulas in LaTeX, and
  checks each claim in its text with an `assert`. Most gain new examples:
  Litherland's cable formula checked exactly (01), the deck and Galois
  symmetries of twisted orders (02), the Casson--Gordon cabling formula (03),
  jump-by-jump satellite checks (04), the local theory of algebraic
  concordance with explicit numbers (08), and notebook 09 is rebuilt around
  Figure 1 of the sliceness note. Notebooks 06 and 07 pair each reproduced
  result with the paper and the note, and notebooks 06 and 08 each correct a
  statement of the old text. Two notebooks are new: 10 compares every obstruction on twelve knots,
  and 11 explains the character spaces, deck orbits, blocks and linking forms
  under the twisted sliceness test.
- Run the notebooks in CI and execute them during the documentation build,
  so the tutorial pages show fresh, cached outputs. `make prep_commit` also
  undoes the metadata changes Jupyter makes on every save. The guide and
  reference pages link to the executed tutorials on the site.
- Rewrite both mathematical notes for human readers: every section now opens
  with its purpose and the parts of `gaknot` that implement it, the
  literature on Reidemeister torsion and twisted Alexander polynomials is
  cited, and the sliceness note gains a flowchart of the procedure (Section
  6.5) and a table of where the block analysis is implemented (Section 6.6).
  The twisted sliceness guide, reference page and docstrings point to them.
- Shorten the README to an overview, installation, a first example,
  development commands, citation and authorship, and point it at the
  documentation site. The usage sections now live in the guide pages and the
  bibliography in `docs/references.rst`, so the site no longer reads the
  README when it is built. The authorship section now names ChatGPT, Codex
  and Claude as the AI assistants used to write the code.
- Publish the documentation at <https://wpolitarczyk.github.io/gaknot/>. A GitHub Actions workflow builds
  the site in the Sage container with warnings as errors, runs the docstring
  examples, and deploys from `master` to GitHub Pages; pull requests are
  built and checked but not deployed.
- Add a guide, the tutorials and the notes to the documentation site. The
  guide pages take their sections from the README at build time, so the
  README stays the only copy of the examples. The notebooks appear as pages
  without their outputs, the notes are built as PDFs when `latexmk` is
  installed, and the changelog is a page of its own. Building the site now
  needs `myst-nb`, listed in `environment.yml` and as the `docs` extra.
- Build an HTML API reference with Sphinx (`make docs`), with one page per
  topic. Each module on a page gets a table of its public classes and
  functions, computed from the module, and each object links to its `.sage`
  source. Sage's names, which the preparser imports into every module, are
  left out.
- Add an overview docstring to the package, grouping the exported names by
  topic, and docstrings to its subpackages.
- Run the `sage:` examples in docstrings with `make doctest`.
- Give every public method of `GeneralizedAlgebraicKnot` Google-style
  sections and a doctest example, and show constructor arguments in the
  reference.
- Document branched-cover homology, characters, companion transport, torus
  character orbits and primary character spaces the same way: every exported
  class and function has an example, records list their fields, and
  cross-references between modules now link.
- Document `SignatureFunction`, `SignaturePloter` and the Levine--Tristram
  functions: constructor arguments, the midpoint convention, plotting options,
  and examples for the trefoil and its `(2,5)`-cable.
- Document the twisted Alexander functions and the CKP records: name every
  argument, list the fields of `CKPTorusKnotData`, `CKPRootMultiplicity`,
  `CKPLevelTerm` and `CKPCableLevel`, and add examples, including the
  trivial character's poles and the `s`-levels of `T(3,2; 3,19) # -T(3,19)`.
- Document the metabelian signature modules: list the fields of the Yanagida,
  jump-profile and Theorem 4.19 records, name every argument, and add
  examples that follow the `(2,5)`-cable of the trefoil from Yanagida's
  local jumps through Theorem 4.19 to the averaged twisted signature.
- Document the Casson--Gordon and Gilmer genus modules: list the fields of
  their result records, give `PrimeDiagonalLinkingForm` its constructor
  arguments, and add examples, including a Gilmer witness for
  `T(2,3; 2,5) # -T(2,5)`, whose signature is zero.
- Document the algebraic concordance, cyclotomic discriminant and Yanagida
  Blanchfield modules: name every argument, list the fields of their records,
  and add examples that follow the README knot `J` from its cabling
  coordinates to the order-two obstruction at `(6, 5)`, the discriminant
  `720`, the level-30 slice lattice and Yanagida's comparison.
- Document the twisted sliceness module: list the fields of its search and
  result records, cite the note's numbered results instead of the
  implementation plan, and add examples, including the
  Hedden--Kirk--Livingston certificate at `q = 3`, the ribbon control and
  the odd self-dual block of `T(2,9) # T(3,4)` in degree three.
- Add a references page generated from the README bibliography, so the README
  stays the single source. Docstrings cite papers as `[BCP-II]_`, which links
  to the entry; a test checks that every citation has an entry and every entry
  is cited. Add Politarczyk, *Rigidity of linking forms of higher branched
  covers* (arXiv:2612.12781) to the bibliography.

## 1.2.0 - 2026-12-22

### Twisted Alexander polynomials

- Compute exterior and zero-surgery torsion for all signed sums of iterated
  torus knots in every cyclic degree of at least two. Characters still
  vanish on free Smith generators in the chosen basis.
- Return monic twisted first-homology orders with `twisted_alexander_h1_order`,
  including the correction factors for trivial characters.
- Restrict characters to signed summands with `restrict_to_component` and
  iterate over them in order with `iter_component_characters`.
- Extend the CKP matrices, Fox determinants and root multiplicities for
  positive torus knots `T(p,q)` to every degree `r >= 2` dividing `p`.
- Include a [mathematical note](notes/ga-torsion.tex) proving the cabling,
  mirror and connected-sum formulas, with worked examples in notebook 02.

### Compatibility, validation and packaging

- Restore saved torus character orbits from earlier releases with cover
  degree `p` and revalidate their Smith coordinates on load.
- Check sliceness verdicts against the complete primary evidence and verify
  local signature jumps against exact Hermitian inertia.
- Reject inconsistent homology decompositions, character orbits and ordered
  companion restrictions.
- Preparse Sage modules when building a wheel from a clean checkout.

## 1.1.1 - 2026-12-21

### Bug fixes and validation hardening

- Correct the nondivisible cabling formula for metabelian signature jumps.
  Transport now sums the full meridian cycles in `phase_arguments` and
  retains all single-sheet evaluations in `pattern_phase_orbit`.
- Harden input validation, exact rational/integer type checks (including
  warm-cache wrappers and `RR`/`RDF`/`bool` rejection), and dataclass
  cross-field invariants across core, homology, character, CKP, Casson--Gordon,
  genus-bounds, Yanagida Blanchfield/signature, metabelian satellite,
  cyclotomic discriminant, and algebraic concordance modules.
- Expand regression and negative-validation test coverage across the test suite.
- Exclude `src/gaknot/legacy/` from `make build` and wheel packaging, and update
  `benchmarks/benchmark_signature.py` to evaluate at exact `QQ` points.

## 1.1.0 - 2026-11-14

### Mathematical functionality

- Add collected formal cabling coordinates (`AlgebraicCablingCoordinates`,
  `CablingExpansionTerm`, `algebraic_cabling_coordinates`) and convenience
  methods `knot.algebraic_cabling_coordinates()`,
  `knot.algebraic_concordance_invariants()`, and
  `knot.is_algebraically_slice()`.
- Decide Levine algebraic concordance for arbitrary GA-knots and formal
  coordinate vectors (`algebraic_concordance_invariants`,
  `AlgebraicConcordanceResult`), returning order `1`, `2`, or `Infinity` with
  an inspectable certificate of signature jump witnesses, supported cyclotomic
  indices, candidate rational primes, and relative unramified inert-prime
  valuation parities.
- Add cyclotomic support enumeration, relative CM prime decomposition
  (`RelativePrimeDecomposition`, `relative_prime_decomposition`,
  `is_relative_inert_prime`), exact integer scalar valuations
  (`cyclotomic_scalar_valuation`), optional exact cyclotomic Hermitian scalars
  and discriminant representatives (`CyclotomicDiscriminantRepresentative`,
  `cyclotomic_discriminant_representative`), and direct Seifert-matrix
  eigencomponent checks (`seifert_matrix_primary_check`).
- Add Yanagida's cyclic ordinary torus-knot Blanchfield formula (Theorem 1.1
  and Remark 2.1 of arXiv:2602.07575v2) and cabled satellite blocks
  (`YanagidaOrdinaryTorusBlanchfield`, `CabledTorusBlanchfieldBlock`,
  `PrimaryBlanchfieldLocalization`, `yanagida_satellite_blanchfield_blocks`,
  `yanagida_reduced_witt_blocks`, `yanagida_discriminant_comparison`),
  including primary cofactor localization $(b Q_d^{-1} \bmod \pi_d)$ and the
  derived conversion identity to the manuscript's trace-transfer convention.
- Add saturated integer signature-kernel and algebraically slice sublattice
  computations (`algebraic_concordance_lattice`,
  `AlgebraicConcordanceLatticeResult`, `divisibility_level_generators`).

### Documentation and verification

- Add `tests/test_algebraic_concordance.py`,
  `tests/test_cyclotomic_discriminant.py`, and
  `tests/test_torus_blanchfield.py`, covering the level-30 relation `R30`, its
  double `2*R30`, the cabling dichotomy `psi_k(R30)` for `1 <= k <= 30`, the
  six-summand realization `J`, the five higher-level slice relations, 66 direct
  prime-ideal valuation checks, 8 direct Seifert-matrix eigencomponent checks,
  and cross-backend Blanchfield comparisons.
- Add the executable tutorial
  `notebooks/08_algebraic_sliceness_and_discriminants.ipynb`.
- Clarify that `tests/test_torsion_logic.py` tests torsion in cyclic
  branched-cover homology rather than Levine algebraic-concordance torsion.

## 1.0.0 - 2026-09-01

Version 1.0.0 is the first stable release of the substantially rebuilt
SageMath package. It retains the project's original generalized-algebraic-knot
calculations while exposing their data, hypotheses, intermediate results, and
failure boundaries through documented public interfaces.

### Mathematical functionality

- Represent signed connected sums of iterated positive torus knots with
  defensive structural descriptions.
- Compute normalized Alexander polynomials and exact Levine--Tristram
  signature functions.
- Compute first homology of cyclic branched covers, structural homology
  elements, exact `Q/Z`-valued characters, and character deck orbits.
- Compute Casson--Gordon signatures and nullities for the supported
  `(2,q)`-cable families.
- Search Gilmer four-genus obstructions using primary linking forms,
  projective isotropic lines, explicit witnesses, and optional exhaustive
  logs.
- Construct Conway--Kim--Politarczyk metabelian representation matrices, Fox
  determinants, exterior and zero-surgery twisted Alexander representatives,
  cyclotomic root multiplicities, and cable levels.
- Construct Yanagida's exact local twisted Blanchfield matrices and
  coverage-aware signature-jump profiles.
- Assemble the supported divisible and nondivisible branches of the
  metabelian satellite signature formula, reporting unresolved local
  contributions explicitly.

### Documentation and verification

- Provide ordered executable SageMath notebooks ranging from introductory API
  examples to reconstructions of the Marchwicka--Politarczyk and
  Conway--Kim--Politarczyk calculations.
- Support optional deterministic text logs for theorem-sized computations.
- Provide configurable test verbosity and selection of one test file through
  the Makefile.
- Remove generated notebook output as part of `make prep_commit`.
- Verify the mathematical and API contracts with more than 770 regression
  tests.

### Explicit scope boundaries

- Casson--Gordon and Gilmer obstruction APIs currently implement the
  documented `(2,q)`-cable families rather than arbitrary GA-knots.
- Twisted Alexander formulas for negative torus knots are not yet implemented.
- Full metabelian signature functions are available only where the implemented
  local-pairing formulas cover every required root; partial results retain
  explicit coverage gaps instead of substituting conjectural values.
- The Conway--Kim--Politarczyk reconstruction does not yet enumerate general
  `Z_p`-invariant metabolizers or implement the complete Witt-class proof of
  their linear-independence theorem.

For installation, usage, citation guidance, and the mathematical bibliography,
see [`README.md`](README.md).
