# Data model

How `gaknot` describes a generalized algebraic knot, and what the
description keeps that a concordance class forgets.

## Mathematical data model

A generalized algebraic knot is represented by a signed list of cable
sequences:

```python
[
    (sign_1, [(p_11, q_11), (p_12, q_12), ...]),
    (sign_2, [(p_21, q_21), (p_22, q_22), ...]),
    ...,
]
```

- Each top-level entry is one connected-sum summand.
- A sign of `1` denotes the listed knot; `-1` denotes its concordance inverse.
- Within a summand, pairs are ordered from the innermost torus knot to the
  outermost cabling pattern.
- Every `p` and `q` must be an integer greater than one, and each pair must be
  coprime. Otherwise it describes a torus link rather than a knot.

This is a structural representation, not a canonical form in the concordance
group. For example, `K + (-K)` retains two visible summands instead of being
simplified away. That provenance is used by branched-cover and character
calculations.

## Tutorials

The executed notebooks on this topic:

- [00 - Getting started](../tutorials/00_getting_started.ipynb)
