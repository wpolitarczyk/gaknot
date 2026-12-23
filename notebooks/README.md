# Executable tutorials

This directory contains a guided introduction to the public `gaknot` API.
The notebooks are numbered because later examples build on conventions and
objects introduced earlier. Each one opens with a summary, its prerequisites
and what you will learn; checks every claim in its text with an `assert`;
and ends with a summary table, exercises with collapsed solutions, and
further reading. Run times are for one notebook in a fresh kernel on a
laptop.

| Notebook | Main topics | Needs | Time |
| --- | --- | --- | --- |
| [`00_getting_started.ipynb`](00_getting_started.ipynb) | The GA-knot data model, constructors and their errors, structural equality, connected sums, basic invariants, and a tour of the series | — | 10 s |
| [`01_signatures.ipynb`](01_signatures.ipynb) | Levine–Tristram signature functions: midpoint values, signature-function algebra, a gallery of torus knots and cables, Litherland's cable formula checked exactly, and signatures as sliceness obstructions | 00 | 10 s |
| [`02_branched_covers_and_characters.ipynb`](02_branched_covers_and_characters.ipynb) | Branched-cover homology of torus knots, cables and sums, characters and their restrictions, the deck action, twisted Alexander torsion and orders, and the deck and Galois symmetries of twisted orders | 00 | 10 s |
| [`03_casson_gordon_and_genus_bounds.ipynb`](03_casson_gordon_and_genus_bounds.ipynb) | Casson–Gordon signatures of `(2,q)`-cables and their cabling formula, linking forms and isotropic lines, and Gilmer's genus bound with certified and inconclusive cases | 01, 02 | 10 s |
| [`04_metabelian_twisted_signatures.ipynb`](04_metabelian_twisted_signatures.ipynb) | Yanagida's local models, generic and exceptional roots, twisted signature jumps of torus patterns and cables (Theorem 4.19), normalization, and the exceptional gap of `T(3,4)` | 01, 02 | 10 s |
| [`05_nondivisible_satellite_signatures.ipynb`](05_nondivisible_satellite_signatures.ipynb) | The nondivisible case of Theorem 4.19: induced companion characters, phase orbits, jump profiles, and what the package still needs as input | 02, 04 | 10 s |
| [`06_marchwicka_politarczyk_computation.ipynb`](06_marchwicka_politarczyk_computation.ipynb) | Reproducing Theorem 1.1 of Marchwicka–Politarczyk: primary linking forms, why isotropic lines suffice, the exhaustive search with audited counts and witnesses, and genus two | 03 | 15 s |
| [`07_conway_kim_politarczyk_computation.ipynb`](07_conway_kim_politarczyk_computation.ipynb) | Reconstructing the Conway–Kim–Politarczyk calculations next to the torsion note: representation matrices, Fox determinants, torsions of torus knots and cables, signed sums, and cyclotomic root supports | 02 | 15 s |
| [`08_algebraic_sliceness_and_discriminants.ipynb`](08_algebraic_sliceness_and_discriminants.ipynb) | Levine's algebraic concordance group: cabling coordinates, algebraic orders of twelve knots, the local theory at an inert prime with explicit numbers, discriminants, Seifert matrices, and relation lattices | 01 | 10 s |
| [`09_twisted_sliceness.ipynb`](09_twisted_sliceness.ipynb) | The twisted Alexander sliceness criterion, following Figure 1 of the note: one knot leaving at each exit, certificates, verification, and the Hedden–Kirk–Livingston knot | 02, 07 | 20 s |
| [`10_comparing_obstructions.ipynb`](10_comparing_obstructions.ipynb) | Every obstruction in the package run on twelve knots and compared: which knots each one detects, and why inconclusive answers are not evidence of sliceness | 01, 03, 08, 09 | 25 s |
| [`11_characters_deck_action_and_blocks.ipynb`](11_characters_deck_action_and_blocks.ipynb) | The finite algebra under notebook 09: primary character spaces, the deck matrix, lines, cyclic subgroups and deck orbits, the blocks of the deck action, the parity test for invariant metabolizers, and user-supplied linking forms | 02, 09 | 15 s |

For the formulas behind notebooks 02 and 07, see the
[mathematical note](../notes/ga-torsion.tex); notebooks 09 and 11 follow the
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

That distinction is particularly important in notebooks 04 and 05. The
package raises `NotImplementedError` when the available theorems do not
determine an exceptional local contribution; the tutorials show how to
inspect that limitation instead of concealing it.
