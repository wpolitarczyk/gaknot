"""Transport characters to companion covers in Theorem 4.19.

Let ``P(K, eta)`` be a satellite with nonzero winding number ``w`` and let a
character ``chi`` be defined on the ``n``-fold branched cover.  Put

``h = gcd(n, w)``.

Equations (4.17)--(4.18) of [BCP-II]_ identify ``h``
deck-translated copies of ``H_1(Sigma_(n/h)(K))`` inside the satellite cover.
The characters used by the nondivisible branch of Theorem 4.19 are

``chi_i(v) = chi(t_Q^(i-1) iota_n(v)),  i=1,...,h``.

``BranchedCoverHomology`` already records the corresponding direct-sum
decomposition.  Its repeated layer copies use the following lexicographic
convention: the index introduced by an outer satellite stage varies slowest,
and indices introduced by deeper stages vary fastest.  Consequently, if one
companion layer has multiplicity ``r`` in the ``n/h``-fold cover, then its
``h*r`` copies in the satellite cover occur as ``h`` consecutive blocks of
length ``r``.  Restricting the source character to block ``i-1`` in every
inner layer produces ``chi_i`` in the same structural Smith bases.

For a standard ``(p,q)`` cable, the infection curve is the core ``eta`` of the
complementary solid torus and ``w=p``.  The phase in the same companion term is
the value on a closed lift of the axis. Write x=q_Q(mu_Q^(-p) eta).
The lift starting on sheet j closes after n/h traversals and has class

    sum_{k=0}^{n/h-1} t_Q^(j+kp) x.

The sheets visited are precisely those congruent to j modulo h. Keep
the full raw orbit for inspection and pair each cycle sum with the
companion character from the same starting sheet.
"""

from dataclasses import dataclass, field

from sage.all import Integer, QQ, gcd

from gaknot.core.gaknot import GeneralizedAlgebraicKnot
from gaknot.invariants.H1_branched_cover import BranchedCoverHomology
from gaknot.invariants.character import Character
from gaknot.utils.utility import mod_one
from gaknot.invariants.torus_character import (
    TorusPatternPhaseOrbit,
    torus_pattern_phase_orbit,
)


def _validated_component_index(character, component_index):
    """Return a valid structural component index for ``character``."""

    if isinstance(component_index, bool) or not isinstance(
        component_index,
        (int, Integer),
    ):
        raise TypeError("component_index must be an integer.")
    component_index = int(component_index)
    component_count = len(character.homology.decomposition)
    if component_index < 0 or component_index >= component_count:
        raise IndexError(
            f"component_index {component_index} is outside the range "
            f"0,...,{component_count - 1}."
        )
    return component_index


def outer_torus_pattern_phase_orbit(
    character,
    component_index=0,
    orbit_length=None,
):
    r"""Evaluate ``character`` on the selected outer cable's phase classes.

    This is the concrete GA-knot bridge to
    :func:`~gaknot.invariants.torus_character.torus_pattern_phase_orbit`.
    It selects the outermost ``(p,q)``
    pattern of one connected-sum component, extracts the character values on
    its unique homology copy, and checks that independently computed Smith
    factors agree with the structural homology layer.

    The default returns all single-sheet evaluations. A shorter orbit
    gives a prefix only. Companion substitutions need the full orbit
    summed over the cycles of the meridian.

    Args:
        character: A :class:`~gaknot.invariants.character.Character` on the
            branched-cover homology of a GA-knot.
        component_index: The connected-sum component whose outermost
            ``(p,q)`` pattern is evaluated.
        orbit_length: Number of deck translates ``t_Q^j x_0`` to evaluate;
            defaults to the cover degree.

    Returns:
        TorusPatternPhaseOrbit: The phase arguments and their Smith
        coordinates.

    Raises:
        TypeError: If ``character`` or ``component_index`` has the wrong type.
        IndexError: If ``component_index`` does not select a component.
        ValueError: If the component has no torus-pattern layer.
        ArithmeticError: If the recomputed Smith factors disagree with the
            structural homology layer.

    Examples:
        The ``(2,5)``-cable of the trefoil on its four-fold cover::

            sage: from gaknot import (BranchedCoverHomology, Character,
            ....:     GeneralizedAlgebraicKnot, outer_torus_pattern_phase_orbit)
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: chi = Character(BranchedCoverHomology(K, 4), [[[1/5], [1/3, 2/3]]])
            sage: orbit = outer_torus_pattern_phase_orbit(chi)
            sage: orbit.phase_arguments
            (4/5, 1/5, 4/5, 1/5)
            sage: outer_torus_pattern_phase_orbit(chi, orbit_length=2).phase_arguments
            (4/5, 1/5)
    """

    if not isinstance(character, Character):
        raise TypeError("character must be a Character object.")
    component_index = _validated_component_index(character, component_index)

    homology = character.homology
    component = homology.decomposition[component_index]
    cable_sequence = [tuple(pair) for pair in component["description"]]
    if not cable_sequence:
        raise ValueError(
            "The selected component has no torus-pattern layer."
        )

    cover_degree = Integer(homology.cover_degree)
    p, q = cable_sequence[-1]
    outer_layer = component["layers"][0]
    if (
        outer_layer["cable_index"] != len(cable_sequence) - 1
        or tuple(outer_layer["parameters"]) != (p, q)
        or outer_layer["effective_N"] != cover_degree
        or outer_layer["multiplicity"] != 1
    ):
        raise ArithmeticError(
            "The source homology does not have the expected unique outer "
            "torus-pattern layer."
        )

    outer_copies = character.restrict_to_layer(component_index, 0)
    if len(outer_copies) != 1:
        raise ArithmeticError(
            "The outer torus-pattern layer must contain exactly one copy."
        )
    phase_orbit = torus_pattern_phase_orbit(
        p,
        q,
        cover_degree,
        outer_copies[0],
        orbit_length=orbit_length,
    )
    if phase_orbit.smith_factors != tuple(outer_layer["base_factors"]):
        raise ArithmeticError(
            "The phase calculation and outer homology layer use different "
            "Smith-factor conventions."
        )
    return phase_orbit


@dataclass(frozen=True)
class InducedCompanionCharacters:
    r"""The ``h`` companion characters from [BCP-II]_, equation (4.18).

    ``characters[j]`` is the theorem's ``chi_(j+1)`` and therefore restricts
    the source character to the copy
    ``t_Q^j iota_n(H_1(Sigma_(n/h)(K)))``.  Every character has the shared
    parent ``companion_homology``.

    The object implements the sequence operations ``len``, iteration and
    indexing as conveniences, while retaining the cover and winding metadata
    needed to audit how the sequence was obtained.  Build it with
    :func:`induced_companion_characters`; the constructor only validates the
    fields.

    Attributes:
        source_character: The satellite character ``chi`` on the ``n``-fold
            cover.
        component_index: Index of the restricted connected-sum component.
        companion_knot: The inner companion ``K``, with the component's sign.
        companion_homology: ``H_1`` of the ``n/h``-fold cover of ``K``, the
            common parent of all :attr:`characters`.
        cover_degree: The satellite cover degree ``n``.
        winding: The outer winding number ``w``.
        h: ``gcd(n, w)``, the number of companion characters.
        lower_cover_degree: The companion cover degree ``n/h``.
        pattern_phase_orbit: The single-sheet phases of the outer pattern, as
            a :class:`~gaknot.invariants.torus_character.TorusPatternPhaseOrbit`.
        characters: The tuple ``(chi_1, ..., chi_h)``.

    Examples:
        ::

            sage: from gaknot import (BranchedCoverHomology, Character,
            ....:     GeneralizedAlgebraicKnot, induced_companion_characters)
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: chi = Character(BranchedCoverHomology(K, 4), [[[1/5], [1/3, 2/3]]])
            sage: transport = induced_companion_characters(chi)
            sage: transport
            InducedCompanionCharacters(component_index=0, companion_knot=GeneralizedAlgebraicKnot([(1, [(2, 3)])]), cover_degree=4, winding=2, h=2, lower_cover_degree=2)
            sage: len(transport), transport.theorem_indices, transport.deck_powers
            (2, (1, 2), (0, 1))
            sage: transport.phase_arguments
            (3/5, 2/5)
    """

    source_character: Character = field(repr=False)
    component_index: int
    companion_knot: GeneralizedAlgebraicKnot
    companion_homology: BranchedCoverHomology = field(repr=False)
    cover_degree: object
    winding: object
    h: object
    lower_cover_degree: object
    pattern_phase_orbit: TorusPatternPhaseOrbit = field(repr=False)
    characters: tuple = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.source_character, Character):
            raise TypeError("source_character must be a Character object.")
        if isinstance(self.component_index, bool) or not isinstance(
            self.component_index,
            (int, Integer),
        ):
            raise TypeError("component_index must be an integer.")
        component_index = int(self.component_index)
        source_homology = self.source_character.homology
        component_count = len(source_homology.decomposition)
        if component_index < 0 or component_index >= component_count:
            raise IndexError("component_index is outside the source homology.")

        if not isinstance(self.companion_knot, GeneralizedAlgebraicKnot):
            raise TypeError(
                "companion_knot must be a GeneralizedAlgebraicKnot object."
            )
        if not isinstance(self.companion_homology, BranchedCoverHomology):
            raise TypeError(
                "companion_homology must be a BranchedCoverHomology object."
            )

        for name in ("cover_degree", "winding", "h", "lower_cover_degree"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, Integer)):
                raise TypeError(f"{name} must be an integer.")
            object.__setattr__(self, name, Integer(value))

        if self.cover_degree <= 1:
            raise ValueError("cover_degree must be greater than one.")
        if self.cover_degree != source_homology.cover_degree:
            raise ValueError(
                "cover_degree must match source_character.homology.cover_degree."
            )
        source_sign, source_cable = source_homology.knot.description[component_index]
        if len(source_cable) < 2:
            raise ValueError(
                "Induced companion characters require at least two cabling layers."
            )
        if self.winding != source_cable[-1][0]:
            raise ValueError(
                "winding must equal the outermost cable's first parameter."
            )
        if self.companion_knot.description != [(source_sign, source_cable[:-1])]:
            raise ValueError(
                "companion_knot must match the source component with its "
                "outermost cable removed."
            )
        if self.winding <= 0:
            raise ValueError("winding must be positive for a GA-knot cable.")
        if self.h != gcd(self.cover_degree, self.winding):
            raise ValueError("h must equal gcd(cover_degree, winding).")
        if self.winding % self.cover_degree == 0:
            raise ValueError(
                "Induced metabelian companion characters belong to the "
                "nondivisible branch of Theorem 4.19."
            )
        if self.lower_cover_degree != self.cover_degree // self.h:
            raise ValueError("lower_cover_degree must equal cover_degree/h.")
        if self.lower_cover_degree <= 1:
            raise ValueError("The lower companion cover must be nontrivial.")

        if self.companion_homology.knot.description != self.companion_knot.description:
            raise ValueError(
                "companion_homology and companion_knot describe different knots."
            )
        if self.companion_homology.cover_degree != self.lower_cover_degree:
            raise ValueError(
                "companion_homology has the wrong lower cover degree."
            )

        if not isinstance(
            self.pattern_phase_orbit,
            TorusPatternPhaseOrbit,
        ):
            raise TypeError(
                "pattern_phase_orbit must be a TorusPatternPhaseOrbit object."
            )
        if (
            self.pattern_phase_orbit.cover_degree != self.cover_degree
            or self.pattern_phase_orbit.p != self.winding
            or self.pattern_phase_orbit.q != source_cable[-1][1]
            or self.pattern_phase_orbit.orbit_length != self.cover_degree
            or self.pattern_phase_orbit.generator_values
            != tuple(self.source_character.restrict_to_layer(component_index, 0)[0])
        ):
            raise ValueError(
                "pattern_phase_orbit has incompatible cover, winding, "
                "orbit-length, or generator-value metadata."
            )

        if not isinstance(self.characters, tuple):
            raise TypeError("characters must be a tuple.")
        if len(self.characters) != self.h:
            raise ValueError("There must be exactly h induced characters.")
        for character in self.characters:
            if not isinstance(character, Character):
                raise TypeError("characters must contain Character objects.")
            if character.homology != self.companion_homology:
                raise ValueError(
                    "Every induced character must use companion_homology "
                    "as its parent."
                )

        # Undo the split one layer at a time. Concatenation in companion
        # order must recover every source copy, including deeper cable layers.
        for layer in range(len(self.companion_homology[0]["layers"])):
            copies = [
                values
                for child in self.characters
                for values in child.restrict_to_layer(0, layer)
            ]
            if copies != self.source_character.restrict_to_layer(component_index, layer + 1):
                raise ValueError("Induced characters disagree with the ordered source copies.")

        object.__setattr__(self, "component_index", component_index)

    @property
    def theorem_indices(self):
        """Return the paper's one-based indices ``1,...,h``."""

        return tuple(Integer(index) for index in range(1, int(self.h) + 1))

    @property
    def deck_powers(self):
        """Return the corresponding exponents of ``t_Q``: ``0,...,h-1``."""

        return tuple(Integer(index) for index in range(int(self.h)))

    @property
    def phase_arguments(self):
        """Return the arguments of the closed-lift phases in companion order.

        Entry ``j`` is the fractional part of the sum of the single-sheet
        phases on the sheets congruent to ``j`` modulo ``h``, which is the
        value on the closed lift of the axis starting on sheet ``j``.  Phases
        correspond to the unsigned positive outer pattern ``(p, q)``
        regardless of the component sign.
        """
        phases = self.pattern_phase_orbit.phase_arguments
        h_int = int(self.h)
        return tuple(
            QQ(mod_one(sum(phases[j::h_int], QQ(0)))) for j in range(h_int)
        )

    def __len__(self):
        """Return the number ``h`` of induced characters."""

        return len(self.characters)

    def __iter__(self):
        """Iterate through ``chi_1,...,chi_h`` in theorem order."""

        return iter(self.characters)

    def __getitem__(self, index):
        """Return an induced character by its zero-based Python index."""

        return self.characters[index]


def induced_companion_characters(character, component_index=0):
    r"""Restrict a satellite character to its ``h`` companion-cover copies.

    Args:
        character: A :class:`~gaknot.invariants.character.Character` on the branched-cover homology of a
            GA-knot containing the selected iterated-torus component.
        component_index: The structural connected-sum component whose
            outermost cabling operation is being removed.

    Returns:
        InducedCompanionCharacters: An immutable record.  Entry ``j``
        is the character ``chi_(j+1)`` from [BCP-II]_, equation (4.18), on the
        ``n/h``-fold cover of the inner companion.

    Raises:
        TypeError: If the public inputs have the wrong types.
        IndexError: If ``component_index`` does not select a component.
        ValueError: If the component has no nontrivial companion or if its
            outer winding is in the divisible branch, where Theorem 4.19 uses
            ordinary rather than metabelian companion forms.
        ArithmeticError: If the source and independently reconstructed
            companion decompositions violate the satellite-copy convention.

    The function supports a selected component of a connected sum and
    preserves its sign in ``companion_knot``.  It performs no signature or
    orientation calculation; the sign is retained solely as structural
    provenance for later phases.

    Examples:
        Here ``n = 4`` and ``w = 2``, so ``h = 2`` and the companion cover
        has degree two::

            sage: from gaknot import (BranchedCoverHomology, Character,
            ....:     GeneralizedAlgebraicKnot, induced_companion_characters)
            sage: K = GeneralizedAlgebraicKnot.iterated_torus_knot([(2, 3), (2, 5)])
            sage: chi = Character(BranchedCoverHomology(K, 4), [[[1/5], [1/3, 2/3]]])
            sage: transport = induced_companion_characters(chi)
            sage: [psi.values for psi in transport]
            [[1/3], [2/3]]
            sage: print(transport.companion_homology)
            (Z/3Z)[T(2,3)]

        A torus knot has no companion::

            sage: H = BranchedCoverHomology(GeneralizedAlgebraicKnot.torus_knot(2, 3), 2)
            sage: induced_companion_characters(Character(H, [[[1/3]]]))
            Traceback (most recent call last):
            ...
            ValueError: ...
    """

    if not isinstance(character, Character):
        raise TypeError("character must be a Character object.")
    component_index = _validated_component_index(character, component_index)

    source_homology = character.homology
    component = source_homology.decomposition[component_index]
    cable_sequence = [tuple(pair) for pair in component["description"]]
    if len(cable_sequence) < 2:
        raise ValueError(
            "The selected component must have at least two cabling layers "
            "so that removing its outer pattern leaves a companion knot."
        )

    cover_degree = Integer(source_homology.cover_degree)
    winding = Integer(cable_sequence[-1][0])
    h = Integer(gcd(cover_degree, winding))
    if winding % cover_degree == 0:
        raise ValueError(
            "The outer winding is divisible by the cover degree. "
            "Theorem 4.19 uses ordinary companion signatures in this branch, "
            "not induced metabelian companion characters."
        )
    lower_cover_degree = cover_degree // h

    # The selected component is at the outer boundary of its own satellite
    # recursion, so its first homology layer must be the outer pattern with
    # the original cover degree and exactly one copy.
    source_layers = component["layers"]
    outer_layer = source_layers[0]
    expected_outer_index = len(cable_sequence) - 1
    if (
        outer_layer["cable_index"] != expected_outer_index
        or tuple(outer_layer["parameters"]) != cable_sequence[-1]
        or outer_layer["effective_N"] != cover_degree
        or outer_layer["multiplicity"] != 1
    ):
        raise ArithmeticError(
            "The source homology does not have the expected outer satellite "
            "layer."
        )

    companion_sequence = cable_sequence[:-1]
    companion_knot = GeneralizedAlgebraicKnot([
        (component["sign"], companion_sequence),
    ])
    companion_homology = BranchedCoverHomology(
        companion_knot,
        lower_cover_degree,
    )
    companion_layers = companion_homology.decomposition[0]["layers"]
    inner_source_layers = source_layers[1:]
    if len(inner_source_layers) != len(companion_layers):
        raise ArithmeticError(
            "Removing the outer pattern produced an unexpected number of "
            "companion layers."
        )

    # Build one nested Character input per theorem index.  Each entry starts
    # with one component and accumulates its layers in outer-to-inner order.
    induced_nested_values = [[] for _ in range(int(h))]

    for companion_layer_index, (source_layer, companion_layer) in enumerate(
        zip(inner_source_layers, companion_layers)
    ):
        # The same torus-pattern calculation is present on both sides.  The
        # source contains h deck-translated copies of every copy that already
        # occurs inside the lower-cover companion.
        if (
            source_layer["cable_index"] != companion_layer["cable_index"]
            or tuple(source_layer["parameters"])
            != tuple(companion_layer["parameters"])
            or source_layer["effective_N"]
            != companion_layer["effective_N"]
            or source_layer["base_factors"]
            != companion_layer["base_factors"]
            or source_layer["multiplicity"]
            != h * companion_layer["multiplicity"]
        ):
            raise ArithmeticError(
                "The source layer does not split into h copies of the "
                f"companion layer at index {companion_layer_index}."
            )

        source_copy_values = character.restrict_to_layer(
            component_index,
            companion_layer_index + 1,
        )
        copies_per_induced_character = int(companion_layer["multiplicity"])
        expected_source_copies = int(h) * copies_per_induced_character
        if len(source_copy_values) != expected_source_copies:
            raise ArithmeticError(
                "Character layer restriction returned the wrong number of "
                "source copies."
            )

        # Outer index i varies slowest.  Select the complete contiguous block
        # belonging to t_Q^i iota_n, then flatten its internal companion copies
        # back to Character's one-list-per-layer constructor spelling.
        for induced_index in range(int(h)):
            block_start = induced_index * copies_per_induced_character
            block_end = block_start + copies_per_induced_character
            selected_copies = source_copy_values[block_start:block_end]
            flattened_values = [
                value
                for copy_values in selected_copies
                for value in copy_values
            ]
            induced_nested_values[induced_index].append(flattened_values)

    characters = tuple(
        Character(companion_homology, [nested_values])
        for nested_values in induced_nested_values
    )
    pattern_phase_orbit = outer_torus_pattern_phase_orbit(
        character,
        component_index,
    )
    return InducedCompanionCharacters(
        source_character=character,
        component_index=component_index,
        companion_knot=companion_knot,
        companion_homology=companion_homology,
        cover_degree=cover_degree,
        winding=winding,
        h=h,
        lower_cover_degree=lower_cover_degree,
        pattern_phase_orbit=pattern_phase_orbit,
        characters=characters,
    )
