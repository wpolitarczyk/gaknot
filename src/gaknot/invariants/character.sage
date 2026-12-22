"""Characters on the torsion subgroup of branched-cover homology.

For a generalized algebraic knot ``K`` and cover degree ``N``, this module
represents homomorphisms

    chi: Tor(H_1(Sigma_N(K); Z)) -> Q/Z.

The parent :class:`BranchedCoverHomology` supplies a structural decomposition
into connected-sum components, outer-to-inner satellite layers, repeated
copies of each layer, and cyclic generators.  ``Character`` accepts values in
that hierarchy and then stores them as one flat list in the same order as
``homology.all_invariant_factors``.

If a generator has modulus ``m > 1``, its image ``x`` is well-defined exactly
when ``m*x`` is integral, because integers represent zero in ``Q/Z``.  A zero
modulus denotes a free ``Z`` summand.  This class models only a character on
the torsion subgroup, so it requires the coordinate corresponding to every
free summand to be zero.  All accepted values are converted to exact Sage
rationals and normalized to their unique representatives in ``[0,1)``.

Constructor input has shape ``[component][layer][coordinate]``.  Coordinates
from repeated copies of one layer are concatenated in copy order.  The
``restrict_to_layer`` method reverses that last flattening step and returns
``[copy][coordinate]`` for the requested structural layer.
"""

from functools import cached_property

from sage.all import Integer, QQ

from gaknot.invariants.H1_branched_cover import (
    BranchedCoverHomology,
    BranchedCoverHomologyElement,
)
from gaknot.utils.utility import mod_one, validated_exact_rational


class Character:
    """A torsion-supported character with values in ``Q/Z``.

    The class stores the character as the images of the invariant-factor
    generators in structural order.  A positive invariant factor ``m``
    describes ``Z/mZ``, so the corresponding image ``x`` must satisfy
    ``m*x = 0`` in ``Q/Z``.  A zero factor describes a free ``Z`` summand and
    must receive the value zero.
    
    Input values follow the structural hierarchy of the knot::

        [
          [                       # connected-sum component 0
            [value, ...],         # layer 0 (outermost)
            [value, ...],         # layer 1
          ],
          [                       # connected-sum component 1
            ...
          ],
        ]

    A layer with multiplicity ``r`` and ``s`` base factors requires ``r*s``
    entries in its single value list.  Entries for the first copy come first,
    followed by entries for the second copy, and so on.
    """

    def __init__(self, homology, nested_values):
        """Validate and flatten a structurally nested character description.

        Args:
            homology: The :class:`BranchedCoverHomology` on which the character
                is defined.
            nested_values: Rational values nested as components, layers, then
                a flat coordinate list containing all copies of that layer.

        Raises:
            TypeError: If the parent has the wrong type, a value container is
                not a list/tuple, or a coordinate is not an exact rational
                number.
            ValueError: If the nested shape disagrees with the homology
                decomposition, a finite value is incompatible with its cyclic
                modulus, or a free coordinate is nonzero.
        """
        # A character derives all coordinate counts and moduli from its parent;
        # accepting an unrelated object would make later flattening ambiguous.
        if not isinstance(homology, BranchedCoverHomology):
            raise TypeError(f"Expected a BranchedCoverHomology object, got {type(homology)}.")
            
        self._homology = homology
        # Validated coordinates are appended in precisely the structural order
        # used by ``homology.all_invariant_factors``.
        self._values = []

        if not isinstance(nested_values, (list, tuple)):
            raise TypeError(f"nested_values must be a list or tuple. Got {type(nested_values)}.")

        decomposition = homology.decomposition
        # The outer list must retain even components whose homology happens to
        # be trivial; structural positions cannot be inferred from coordinates.
        if len(nested_values) != len(decomposition):
            raise ValueError(
                f"Input structure mismatch: Knot has {len(decomposition)} connected sum components, "
                f"but input list has {len(nested_values)} items."
            )

        # Descend in the same order used by the homology decomposition:
        # connected-sum components first, then outer-to-inner layers.
        for c_idx, (comp_data, comp_values) in enumerate(zip(decomposition, nested_values)):
            if not isinstance(comp_values, (list, tuple)):
                raise TypeError(f"Component {c_idx} values must be a list or tuple. Got {type(comp_values)}.")
            
            # A layer remains structurally present even if ``base_factors`` is
            # empty, so the caller must supply an explicit empty value list.
            layers = comp_data['layers']
            if len(comp_values) != len(layers):
                raise ValueError(
                    f"Structure mismatch in Component {c_idx}: Expected {len(layers)} layers, "
                    f"but got {len(comp_values)} value lists."
                )

            for l_idx, (layer, layer_values) in enumerate(zip(layers, comp_values)):
                if not isinstance(layer_values, (list, tuple)):
                    raise TypeError(
                        f"Layer values in Component {c_idx}, Layer {l_idx} must be a list or tuple. Got {type(layer_values)}."
                    )
                
                # One copy has one coordinate per base factor.  Satellite
                # recursion may produce several identical copies, all written
                # consecutively inside this layer's single input list.
                multiplicity = layer['multiplicity']
                base_factors = layer['base_factors']
                expected_count = multiplicity * len(base_factors)
                
                if len(layer_values) != expected_count:
                    raise ValueError(
                        f"Value mismatch in Component {c_idx}, Layer {l_idx}: "
                        f"Expected {expected_count} values ({multiplicity} copies x {len(base_factors)} factors), "
                        f"but received {len(layer_values)}."
                    )
                
                # Walk the flat layer input in copy-major order.  For two
                # copies with factors [m_1,m_2], the expected sequence is
                # [copy1_gen1, copy1_gen2, copy2_gen1, copy2_gen2].
                val_ptr = 0
                for _ in range(multiplicity):
                    for modulus in base_factors:
                        raw_val = layer_values[val_ptr]
                        
                        # Reject floats/booleans/strings and work in exact QQ.
                        try:
                            rational_val = validated_exact_rational(
                                raw_val, f"Comp {c_idx}, Layer {l_idx}"
                            )
                        except TypeError as error:
                            raise TypeError(
                                f"Invalid character value in Comp {c_idx}, Layer {l_idx}. "
                                f"Value must be rational (exact). Got {raw_val!r}."
                            ) from error

                        # The relation m*g = 0 in Z/mZ must remain true after
                        # applying chi.  Thus m*chi(g) must lie in Z, which is
                        # the zero class in Q/Z.
                        if modulus != 0:
                            if not (rational_val * modulus).is_integer():
                                raise ValueError(
                                    f"Invalid value in Comp {c_idx}, Layer {l_idx}. "
                                    f"Value {rational_val} is not compatible with Z/{modulus}Z."
                                )
                        else:
                            # A zero Smith factor denotes a free generator.  A
                            # general homomorphism Z -> Q/Z could be nonzero,
                            # but this class represents only the restriction to
                            # Tor(H_1), so the stored extension is forced to zero.
                            if rational_val != 0:
                                raise ValueError(
                                    f"Invalid value in Comp {c_idx}, Layer {l_idx}. "
                                    f"Characters must be zero on the torsion-free part (modulus 0). Got {rational_val}."
                                )

                        # Subtracting floor(x) does not change the class in Q/Z
                        # and chooses its unique representative in [0,1).  In
                        # particular, negative and greater-than-one inputs are
                        # normalized before becoming observable through values.
                        normalized_val = QQ(mod_one(rational_val))
                        self._values.append(normalized_val)
                        val_ptr += 1


    # ------------------------------------------------------------------
    # Structural restriction
    # ------------------------------------------------------------------

    @cached_property
    def _layer_offsets(self):
        """Index all layers in one pass over the immutable structural order."""
        offset = 0
        components = []
        for component in self._homology.decomposition:
            layers = []
            for layer in component["layers"]:
                copies = layer["multiplicity"]
                width = len(layer["base_factors"])
                # Keep the copy count even when every copy is empty.
                layers.append((offset, copies, width))
                offset += copies * width
            components.append(tuple(layers))
        return tuple(components)

    def iter_component_characters(self):
        """Yield one Character per signed summand in the original order.

        Each restriction keeps the cover degree and the transported Smith
        marking of restrict_to_component. A single pass indexes the parent
        layers, including empty ones, before extracting coordinate slices.
        """
        for index in range(len(self._homology)):
            yield self.restrict_to_component(index)

    def restrict_to_component(self, component_index):
        """Restrict to one signed summand in its original cover degree.

        Preserve empty layers and the copy order within each layer.
        Negative summands use the Smith generators transported by the
        meridian-preserving reflection to the orientation-reversed mirror.

        Args:
            component_index: Zero-based position in the signed knot description.

        Returns:
            A Character on a new one-summand BranchedCoverHomology.

        Raises:
            TypeError: The index is not an integer or is a boolean.
            IndexError: The index is negative or outside the sum.
        """
        if isinstance(component_index, bool) or not isinstance(component_index, (int, Integer)):
            raise TypeError("component_index must be an integer.")
        if not 0 <= component_index < len(self._homology):
            raise IndexError(f"Component index {component_index} out of range.")
        knot = self._homology.knot[component_index]
        cover = BranchedCoverHomology(knot, self._homology.cover_degree)
        values = [
            self._values[start : start + copies * width]
            for start, copies, width in self._layer_offsets[component_index]
        ]
        return Character(cover, [values])

    def restrict_to_layer(self, component_index, layer_index):
        """Return character values on one satellite layer, grouped by copy.

        Args:
            component_index: Index of the connected-sum component.
            layer_index: Outer-to-inner layer index within that component.

        Returns:
            A list ``[copy][coordinate]``.  Its outer length is the layer
            multiplicity and each inner length is the number of base factors.
            Consequently a copied layer with no generators returns one empty
            list for every copy rather than disappearing.

        Raises:
            TypeError: If either structural index is not an integer.
            IndexError: If either structural index is outside its valid range.
        """
        if isinstance(component_index, bool) or not isinstance(component_index, (int, Integer)):
            raise TypeError(f"component_index must be an integer. Got {type(component_index)}.")
        if isinstance(layer_index, bool) or not isinstance(layer_index, (int, Integer)):
            raise TypeError(f"layer_index must be an integer. Got {type(layer_index)}.")
        component_index = int(component_index)
        layer_index = int(layer_index)

        if not 0 <= component_index < len(self._homology):
            raise IndexError(f"Component index {component_index} out of range.")
        layers = self._layer_offsets[component_index]
        if not 0 <= layer_index < len(layers):
            raise IndexError(f"Layer index {layer_index} out of range for component {component_index}.")

        start, copies, width = layers[layer_index]
        return [
            self._values[start + i * width : start + (i + 1) * width]
            for i in range(copies)
        ]

    def induced_companion_characters(self, component_index=0):
        r"""Return the ``h`` characters in Theorem 4.19's nondivisible branch.

        For the selected component, let ``n`` be this character's cover
        degree, let ``w`` be its outer winding, and put ``h=gcd(n,w)``.  This
        method restricts the character to the ``h`` structurally recorded
        copies of ``H_1(Sigma_(n/h)(K))`` belonging to the inner companion.

        The returned diagnostic record is iterable and retains the exact
        cover, winding, companion, and deck-copy ordering.  The implementation
        is imported lazily to keep ordinary character evaluation independent
        of the satellite-transport machinery.
        """

        from gaknot.invariants.character_transport import (
            induced_companion_characters,
        )
        return induced_companion_characters(self, component_index)

    def outer_torus_pattern_phase_orbit(
        self,
        component_index=0,
        orbit_length=None,
    ):
        r"""Evaluate this character on an outer cable's distinguished orbit.

        For a standard ``(p,q)`` cable, the returned entries are the exact
        values on ``t_Q^j q_Q(mu_Q^(-p) eta)``.  The default gives all
        single-sheet values. For nondivisible winding use
        ``induced_companion_characters().phase_arguments`` to sum them
        around the closed lifts of the axis.
        """

        from gaknot.invariants.character_transport import (
            outer_torus_pattern_phase_orbit,
        )
        return outer_torus_pattern_phase_orbit(
            self,
            component_index,
            orbit_length,
        )


    # ------------------------------------------------------------------
    # Derived invariants and small structural helpers
    # ------------------------------------------------------------------

    def twisted_alexander_polynomial(self):
        """Return exterior torsion for the entire signed GA-knot.

        Equivalent to twisted_alexander_polynomial(self.homology.knot, self)
        at the original cyclic degree. The result is a rational function
        over a cyclotomic field. For a trivial character multiply by t-1
        to recover the first homology order up to units, even if the pole
        cancels. Use twisted_alexander_h1_order for a monic polynomial.
        """
        from gaknot.invariants.twisted_alexander import twisted_alexander_polynomial

        return twisted_alexander_polynomial(self._homology.knot, self)

    @property
    def homology(self):
        """Return the parent :class:`BranchedCoverHomology` object."""
        return self._homology

    @property
    def values(self):
        """Returns a copy of the flattened list of normalized values.

        Character values are validated when the character is constructed.  A
        defensive copy prevents callers from mutating the internal list later
        and thereby bypassing the rationality, normalization, and modulus
        checks above.  Coordinates are ordered exactly like
        ``homology.all_invariant_factors``.
        """
        return list(self._values)


    # ------------------------------------------------------------------
    # Evaluation on homology elements
    # ------------------------------------------------------------------

    def __call__(self, element):
        """Evaluate the character on a torsion homology element.

        If the stored character values are ``chi_i`` and the element has
        structural coordinates ``g_i``, evaluation is

        ``sum_i chi_i*g_i (mod Z)``.

        The result is returned as the unique rational representative in
        ``[0,1)``.  Evaluation on a non-torsion element is deliberately
        undefined because this object models only a map on ``Tor(H_1)``.

        Raises:
            TypeError: If ``element`` is not a homology element.
            ValueError: If it belongs to a different parent group or has
                infinite order.
        """
        # Coordinate values are meaningful only for homology elements, whose
        # constructor also guarantees the expected number of coordinates.
        if not isinstance(element, BranchedCoverHomologyElement):
            raise TypeError(f"Expected a BranchedCoverHomologyElement, got {type(element)}.")
            
        # Equal-looking coordinate lists from different covers must not be
        # paired with this character's invariant-factor decomposition.  The
        # parent also fixes the semantic meaning of every structural position.
        if element.homology != self._homology:
            raise ValueError("Character and element must belong to the same homology group.")
            
        # A nonzero free coordinate gives the element infinite order, placing
        # it outside the domain represented by this Character object.
        if not element.is_torsion:
            raise ValueError("Character evaluation is only defined for torsion elements.")

        # Coordinate orders agree by construction, so evaluation is the exact
        # dot product in QQ.  Initialize at QQ(0) so trivial homology (no
        # generators) still returns QQ(0) cleanly.
        res = QQ(0)
        for chi_i, g_i in zip(self._values, element.values):
            res += chi_i * g_i
            
        return QQ(mod_one(res))

    def __eq__(self, other):
        """Compare parent homology and normalized character values."""
        if not isinstance(other, Character):
            return NotImplemented
        return self._homology == other._homology and self._values == other._values

    def __hash__(self):
        """Return a hash consistent with ``__eq__``."""
        return hash((self._homology, tuple(self._values)))

    def __repr__(self):
        """Return a concise representation of the normalized flat values."""
        return f"Character(values={self._values})"


def character_from_flat_values(homology, values):
    """Construct a Character from values in structural flat order.

    This inverts the flattening done by ``Character``: ``values`` is ordered
    like ``homology.all_invariant_factors`` (components, layers, repeated
    copies of a layer, then factors within one copy) and is nested back by
    component and layer. Empty layers receive empty lists.

    Args:
        homology: The parent :class:`BranchedCoverHomology`.
        values: Exact rationals, one per structural coordinate.

    Returns:
        The :class:`Character` with these values, so that
        ``character_from_flat_values(chi.homology, chi.values) == chi``.

    Raises:
        TypeError: The parent or the value container has the wrong type,
            or a value is not an exact rational.
        ValueError: The number of values differs from the number of
            structural coordinates, or a value is incompatible with its
            modulus (as in ``Character``).
    """
    if not isinstance(homology, BranchedCoverHomology):
        raise TypeError(f"Expected a BranchedCoverHomology object, got {type(homology)}.")
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"values must be a list or tuple. Got {type(values)}.")
    expected = len(homology.all_invariant_factors)
    if len(values) != expected:
        raise ValueError(
            f"Expected {expected} structural values, but received {len(values)}."
        )
    nested, position = [], 0
    for component in homology.decomposition:
        layers = []
        for layer in component["layers"]:
            width = layer["multiplicity"] * len(layer["base_factors"])
            layers.append(list(values[position:position + width]))
            position += width
        nested.append(layers)
    return Character(homology, nested)
