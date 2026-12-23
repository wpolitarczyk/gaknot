# Executable tutorials

This directory contains a guided introduction to the public `gaknot` API.
The notebooks are numbered because later examples build on conventions and
objects introduced earlier.

| Notebook | Main topics |
| --- | --- |
| [`00_getting_started.ipynb`](00_getting_started.ipynb) | Environment checks, the GA-knot data model, constructors, connected sums, and basic invariants |
| [`01_signatures.ipynb`](01_signatures.ipynb) | Sparse jump data, midpoint values, periodicity, signature-function algebra, and plotting |
| [`02_branched_covers_and_characters.ipynb`](02_branched_covers_and_characters.ipynb) | Branched-cover homology, structural coordinates, deck orbits, twisted Alexander torsion and first-homology orders for cables and signed sums |
| [`03_casson_gordon_and_genus_bounds.ipynb`](03_casson_gordon_and_genus_bounds.ipynb) | Casson--Gordon summands, nullity, linking forms, isotropic lines, and Gilmer genus obstructions |
| [`04_metabelian_twisted_signatures.ipynb`](04_metabelian_twisted_signatures.ipynb) | Yanagida local models, Theorem 4.19, normalized twisted signatures, and explicit coverage gaps |
| [`05_nondivisible_satellite_signatures.ipynb`](05_nondivisible_satellite_signatures.ipynb) | Induced companion characters, exact phase orbits, nondivisible Theorem 4.19 assembly, dimensional checks, and current pattern-profile limitations |
| [`06_marchwicka_politarczyk_computation.ipynb`](06_marchwicka_politarczyk_computation.ipynb) | Theorem 1.1 of Marchwicka--Politarczyk, its eight-summand knot, primary linking forms, metabolizer interpretation, exhaustive isotropic-line searches, and optional text logging |
| [`07_conway_kim_politarczyk_computation.ipynb`](07_conway_kim_politarczyk_computation.ipynb) | CKP `s`-levels, branched-cover character orbits, Proposition 3.2 representation matrices, Fox determinants, exterior and zero-surgery twisted Alexander representatives, cyclotomic root supports, and optional audit logging |
| [`08_algebraic_sliceness_and_discriminants.ipynb`](08_algebraic_sliceness_and_discriminants.ipynb) | Collected cabling coordinates, the three algebraic-concordance orders (`1`, `2`, `Infinity`), local unramified inert-prime valuation parities, the level-30 relation `R_30` and its cabling dichotomy, optional exact cyclotomic discriminants, Yanagida's ordinary Blanchfield backend, and saturated relation lattices |
| [`09_twisted_sliceness.ipynb`](09_twisted_sliceness.ipynb) | The twisted Alexander sliceness criterion in prime-power degrees, the certified obstruction for the Hedden--Kirk--Livingston knot, a ribbon control, deck invariance, several degrees, and optional logging |
| [`10_comparing_obstructions.ipynb`](10_comparing_obstructions.ipynb) | A survey that runs every obstruction in the package (signatures, algebraic concordance, Gilmer's Casson--Gordon bound, twisted Alexander sliceness) on one set of knots and compares what each one detects |
| [`11_characters_deck_action_and_blocks.ipynb`](11_characters_deck_action_and_blocks.ipynb) | The finite algebra under notebook 09: primary character spaces, the deck matrix, lines, cyclic subgroups and deck orbits, the blocks of the deck action, the parity test for invariant metabolizers, and user-supplied linking forms |

For the formulas behind notebooks 02 and 07, see the
[mathematical note](../notes/ga-torsion.tex); notebook 09 follows the
[note on twisted sliceness](../notes/ga-twisted-sliceness.tex). See also the
[guide to where the formulas are proved and tested](https://wpolitarczyk.github.io/gaknot/guide/characters-and-twisted-alexander.html#where-the-formulas-are-proved-and-tested).

## Starting Jupyter with SageMath

Create and activate the environment described by the repository, build the
Sage sources, and start Jupyter from the repository root:

```bash
conda env create --file environment.yml   # needed only once
conda activate sage_env
make build
sage -n jupyter notebooks/
```

If the environment already exists, update it with
`conda env update --file environment.yml` instead of recreating it. Each
notebook records the `SageMath 10.7` kernel. If Jupyter asks for a kernel,
select **SageMath** rather than a plain Python kernel: the examples import
exact rings, matrices, and roots of unity from Sage.

The repository does not have to be installed before opening the notebooks.
Their first code cell adds `src/` to `sys.path`, so they run directly from a
checkout after `make build`. An editable installation produced by
`make install` works as well.

## Reproducible execution

The committed notebooks intentionally contain no execution counts or saved
outputs. This keeps reviews focused on source changes and prevents stale
results from looking authoritative. `make prep_commit` removes outputs,
execution counts, and transient execution metadata from every notebook in the
repository. It also undoes the changes Jupyter makes on every save
(sources stored as lists of lines, the kernel language and the patch version
of Python), so saving a notebook without editing it leaves no diff. A test
checks that every committed notebook is already in this form. To execute every notebook in a fresh Sage kernel without modifying
the files, run:

```bash
make notebooks
```

To check one notebook while editing it, use:

```bash
make notebooks NOTEBOOK_FILE=notebooks/02_branched_covers_and_characters.ipynb
```

The `CI Tests` workflow runs `make notebooks` on every pull request, so a
broken example fails the check. The documentation build also executes every
notebook with the `sagemath` kernel, so the tutorial pages on the site show
fresh outputs; results are cached in `docs/_build/.jupyter_cache` and a
notebook is rerun only when its source changes. Notebook execution is a tutorial-level smoke
test. The pytest suite remains
the authoritative correctness and regression test suite; run it with
`make test`.

## Reading the mathematical output

All character values and arguments of signature functions are represented
exactly in `QQ` whenever possible. Arguments such as `1/5` represent the point
`exp(2*pi*i/5)` on the unit circle. The notebooks distinguish three kinds of
output carefully:

- a proved invariant value;
- a sufficient obstruction (whose failure is only inconclusive); and
- a coverage-aware partial result with explicitly unresolved roots.

That distinction is particularly important in the final two notebooks. The
package raises `NotImplementedError` when the available theorems do not
determine an exceptional local contribution; the tutorials show how to
inspect that limitation instead of concealing it.
