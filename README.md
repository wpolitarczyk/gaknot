# Generalized Algebraic Knot Invariants

[![CI Tests](https://github.com/wpolitarczyk/gaknot/actions/workflows/test-package.yml/badge.svg)](https://github.com/wpolitarczyk/gaknot/actions/workflows/test-package.yml)
[![Documentation](https://github.com/wpolitarczyk/gaknot/actions/workflows/docs.yml/badge.svg)](https://github.com/wpolitarczyk/gaknot/actions/workflows/docs.yml)
[![pipeline status](https://gitlab.mimuw.edu.pl/wpolitarczyk/signature-function/badges/master/pipeline.svg)](https://gitlab.mimuw.edu.pl/wpolitarczyk/signature-function/-/commits/master)

`gaknot` is a SageMath package for calculations with generalized algebraic
knots (GA-knots): connected sums of positive iterated torus knots and their
concordance inverses.

The documentation is at <https://wpolitarczyk.github.io/gaknot/>.

The package currently provides:

- Levine--Tristram signature functions and plotting tools;
- normalized Alexander polynomials;
- first homology groups of cyclic branched covers, including elements in
  structural coordinates;
- characters on the torsion of branched-cover homology;
- Casson--Gordon signatures and nullities for supported `(2,q)`-cable sums;
- Gilmer four-genus obstruction searches with explicit witnesses;
- metabelian twisted Alexander polynomials and first homology orders for all GA-knots
  in every cyclic degree of at least two;
- coverage-aware metabelian twisted signature jumps for positive common-`p`
  iterated torus knots;
- Levine algebraic-sliceness decisions, cyclotomic discriminant norm-obstruction
  parities, exact discriminant representatives, and Yanagida's ordinary
  torus-knot Blanchfield pairings; and
- twisted Alexander sliceness obstructions in prime-power degrees, with
  certificates that can be rechecked independently.

The project originated as software supporting the proof of the main lemma in
**"On the slice genus of generalized algebraic knots"** by Maria Marchwicka
and Wojciech Politarczyk
([arXiv:2107.11299](https://arxiv.org/abs/2107.11299)). Since that initial
application, the package has been substantially rebuilt and extended. It is
now a broader computational framework for GA-knots, capable of calculations
well beyond the original proof, including branched-cover character
bookkeeping, Casson--Gordon signatures and nullities, automated four-genus
obstruction searches, and metabelian twisted invariants for the supported
families described in the documentation.

## Documentation

The documentation at <https://wpolitarczyk.github.io/gaknot/> contains:

- a [guide](https://wpolitarczyk.github.io/gaknot/guide/index.html) that walks through the package by topic,
  with worked examples, starting from
  [installation and first steps](https://wpolitarczyk.github.io/gaknot/guide/getting-started.html);
- the [tutorial notebooks](https://wpolitarczyk.github.io/gaknot/tutorials/index.html), also in
  [`notebooks/`](https://github.com/wpolitarczyk/gaknot/tree/master/notebooks);
- the [API reference](https://wpolitarczyk.github.io/gaknot/reference/index.html), generated from the
  docstrings;
- the [mathematical notes](https://wpolitarczyk.github.io/gaknot/notes.html) behind the twisted Alexander
  calculations and the sliceness obstructions, also in [`notes/`](https://github.com/wpolitarczyk/gaknot/tree/master/notes);
- the [references](https://wpolitarczyk.github.io/gaknot/references.html) and the
  [changelog](https://wpolitarczyk.github.io/gaknot/changelog.html).

## Installation

`gaknot` needs SageMath 10.7 or a compatible version. The supplied Conda
specification installs Sage and every other dependency:

```bash
conda env create --file environment.yml
conda activate sage_env
make install
```

`make install` preparses the `.sage` sources and installs the package in
editable mode; run `make build` again after editing a `.sage` file. See
[getting started](https://wpolitarczyk.github.io/gaknot/guide/getting-started.html) for the requirements, a
native Sage installation, and building a wheel.

## A first example

```python
from gaknot import GeneralizedAlgebraicKnot

# The positive trefoil T(2,3) and the (6,5)-cable of T(2,3).
trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)
iterated = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (6, 5)])

# Connected sum and concordance inverse.
knot_sum = trefoil + iterated
inverse = -trefoil

print(knot_sum.signature().is_zero_everywhere())
print(knot_sum.alexander_polynomial())
```

The tutorials run in Jupyter with the **SageMath** kernel:

```bash
jupyter notebook notebooks/
```

## Development

```bash
make test       # the pytest suite
make doctest    # the sage: examples in the docstrings
make docs       # the documentation, into docs/_build/html
make notebooks  # run every tutorial notebook in a fresh kernel
```

See the [development guide](https://wpolitarczyk.github.io/gaknot/guide/development.html)
for the project layout, test options, how the documentation is built and
deployed, and how releases are published to PyPI from version tags.

## Citing `gaknot`

If `gaknot` is used to obtain or verify calculations reported in a
mathematical paper, please cite the software itself. A suggested citation is:

> Wojciech Politarczyk and Maria Marchwicka, *gaknot: Generalized Algebraic
> Knot Invariants*, SageMath software package, version 1.3.0,
> [https://github.com/wpolitarczyk/gaknot](https://github.com/wpolitarczyk/gaknot),
> accessed DATE.

For BibTeX styles commonly used by mathematics journals, the corresponding
entry may be written as follows:

```bibtex
@misc{gaknot,
  author       = {Politarczyk, Wojciech and Marchwicka, Maria},
  title        = {{gaknot}: Generalized Algebraic Knot Invariants},
  howpublished = {SageMath software package},
  year         = {2026},
  note         = {Version 1.3.0; accessed DATE},
  url          = {https://github.com/wpolitarczyk/gaknot}
}
```

Replace `DATE` with the date on which the software was accessed. For
reproducibility, please also identify the exact release tag or Git commit used
when it differs from version 1.3.0. If an archival DOI is assigned in the
future, the DOI should be included in place of, or alongside, the repository
URL.

The software citation does not replace citations to the mathematical results
on which a calculation relies. Please also cite the relevant papers listed on
the [references page](https://wpolitarczyk.github.io/gaknot/references.html)--for
example [MP23] for the supported Casson--Gordon and genus-obstruction
calculations, [CKP23] for the explicit metabelian twisted Alexander
calculations, or [BCP-I--III] and [Y26] for twisted Blanchfield and
twisted-signature computations.

## Authors, contributions, and AI-assisted development

This project originated in the collaboration between **Wojciech Politarczyk**
and **Maria Marchwicka** surrounding their joint work on generalized algebraic
knots. Maria's role was a substantial software contribution, not merely an
academic acknowledgment. The Git history records her as the repository's
original committer and as the author of a large body of implementation,
refactoring, plotting, testing, notebook, and documentation work from 2019 to
2021. In particular, her work underlies significant portions of the signature
function and plotting implementation and most of the historical large-cable
calculation code retained in `src/gaknot/legacy/`.

Wojciech supplied the mathematical formulas used by the original programs and
has subsequently directed the reorganization of the code into the current
package, the implementation of the newer invariant modules and tests, and the
continued maintenance of the project.

Much of this recent reorganization and extension of the package--in
particular, the new invariant implementations, regression tests, and expanded
documentation--was produced with AI coding assistants: OpenAI's **ChatGPT**
and **Codex**, and Anthropic's **Claude** (through Claude Code). Claude was
used, among other things, for the twisted Alexander sliceness obstructions and
for the documentation site. These assistants generated and revised code,
tests, and documentation through an iterative process supervised by Wojciech.
Wojciech provided the mathematical formulas and requirements, determined the
scope and design of the work, checked the mathematical interpretations,
reviewed the proposed changes and test results, and decided which changes to
accept and commit. The recent work should therefore be understood as **AI-assisted
software development** carried out **under Wojciech's mathematical direction
and supervision**, rather than as code authored by him alone.

**Mateusz Kujawski** and **Weronika Obcowska** later contributed code for
signature calculations, convention alignment, and generation of algebraically
slice knot examples.
The current `src/gaknot/legacy/compute_signature.sage` retains part of that
work.

Mateusz Kujawski and Weronika Obcowska agree to distribute their contributions to gaknot under the terms of the GNU General Public License v3.0 or later.

## License

`gaknot` is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. See [LICENSE](LICENSE) for the full text.
Maria Marchwicka agrees to distribute her contributions to gaknot under the terms of the GNU General Public License v3.0 or later.
