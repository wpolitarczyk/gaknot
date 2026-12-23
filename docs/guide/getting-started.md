# Getting started

Install SageMath and `gaknot`, then build a few knots and compute their
basic invariants. The objects used here are documented in the
[knots](../reference/knots.rst) and [signatures](../reference/signatures.rst)
reference pages.

## Requirements

- SageMath 10.7 or a compatible version;
- Python 3.9 or newer, as supported by the Sage installation;
- GNU Make and standard Unix command-line tools; and
- Matplotlib at runtime, pytest for development, and nbclient/nbformat for
  reproducible tutorial execution.

The supplied Conda specification installs all of these dependencies. A native
SageMath installation can also be used, provided that the `sage` executable is
available on `PATH`.

## Installation

### Recommended Conda environment

Create the environment from the repository specification and activate it:

```bash
conda env create --file environment.yml
conda activate sage_env
```

The environment is named `sage_env`; its filesystem location is determined by
the `envs_dirs` setting in your Conda configuration. To update an existing
environment after the specification changes, run:

```bash
conda env update --file environment.yml
```

### Editable developer installation

With Sage available on `PATH`, install the project in editable mode:

```bash
make install
```

This preparses the active `.sage` files, excluding `src/gaknot/legacy/`, and
runs `sage -pip install -e ".[test,notebooks]"`. Run `make build` again after
editing Sage sources in an editable installation.

To build a wheel directly from a clean checkout, run
`sage -python -m pip wheel --no-deps .`. The wheel build runs `make build`
automatically. Both `make` and `sage` must be on `PATH`. Import the installed
package from a Python interpreter with access to Sage, such as `sage -python`.

## Generalized algebraic knots and basic invariants

The convenience constructors make the cabling order explicit:

```python
from gaknot import GeneralizedAlgebraicKnot

# The positive trefoil T(2,3).
trefoil = GeneralizedAlgebraicKnot.torus_knot(2, 3)

# The (6,5)-cable of T(2,3). The base knot is listed first.
iterated = GeneralizedAlgebraicKnot.iterated_torus_knot(
    [(2, 3), (6, 5)]
)

# Connected sum and concordance inverse.
knot_sum = trefoil + iterated
inverse = -trefoil

signature = knot_sum.signature()
alexander = knot_sum.alexander_polynomial()

print(signature.is_zero_everywhere())
print(alexander)
```

For a one-summand knot, another outer cabling layer can be added with
`trefoil.cable(p, q)`.

## Plotting signature functions

`SignatureFunction.plot()` displays a plot interactively when no path is
given, or writes a PNG file when `save_path` is supplied:

```python
signature.plot(
    title="Levine--Tristram signature",
    save_path="signature.png",
)
```

The public `SignaturePloter` class retains its historical spelling for
compatibility. It also supplies `plot_many`, `plot_sum_of_two`, and
`tikz_plot`; the latter writes a standalone `.tex` file.

## Tutorials

The executed notebooks on this topic:

- [00 - Getting started](../tutorials/00_getting_started.ipynb)
