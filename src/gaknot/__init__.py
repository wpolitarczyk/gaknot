r"""Invariants of generalized algebraic knots.

``gaknot`` computes invariants of GA-knots: signed connected sums of iterated
positive torus knots. Build a knot with
:class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`; most invariants are
available as its methods or as functions of the knot.

The names used most often are exported from this package. By topic:

Knots
    :class:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot`.

Branched covers and characters
    :class:`~gaknot.invariants.H1_branched_cover.BranchedCoverHomology`,
    :class:`~gaknot.invariants.character.Character`,
    :func:`~gaknot.invariants.character_transport.induced_companion_characters`,
    and the finite character spaces of
    :mod:`gaknot.invariants.finite_characters`.

Levine--Tristram signatures
    :class:`~gaknot.invariants.signature.SignatureFunction` and
    :meth:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot.signature`.

Twisted Alexander polynomials
    :func:`~gaknot.invariants.twisted_alexander.twisted_alexander_polynomial`,
    :func:`~gaknot.invariants.twisted_alexander.zero_surgery_twisted_alexander`
    and :func:`~gaknot.invariants.twisted_alexander.twisted_alexander_h1_order`.

Metabelian twisted signatures
    :func:`~gaknot.invariants.iterated_torus_twisted_signature.iterated_torus_metabelian_signature_jumps`
    and :mod:`gaknot.invariants.metabelian_satellite`.

Casson--Gordon invariants and genus bounds
    :func:`~gaknot.invariants.casson_gordon.casson_gordon_invariant` and
    :func:`~gaknot.invariants.genus_bounds.gilmer_genus_obstruction`.

Algebraic concordance
    :func:`~gaknot.invariants.algebraic_concordance.algebraic_concordance_invariants`,
    :meth:`~gaknot.core.gaknot.GeneralizedAlgebraicKnot.is_algebraically_slice`
    and :mod:`gaknot.invariants.cyclotomic_discriminant`.

Twisted Alexander sliceness obstructions
    :func:`~gaknot.invariants.twisted_sliceness.twisted_sliceness_obstruction`.

Every module also has public functions that are not exported here; the API
reference documents all of them.

Examples:
    The trefoil, its double branched cover, and its sliceness::

        sage: from gaknot import GeneralizedAlgebraicKnot, BranchedCoverHomology
        sage: from gaknot import twisted_sliceness_obstruction
        sage: K = GeneralizedAlgebraicKnot.torus_knot(2, 3)
        sage: K
        GeneralizedAlgebraicKnot([(1, [(2, 3)])])
        sage: BranchedCoverHomology(K, 2)
        BranchedCoverHomology(knot='T(2,3)', N=2)
        sage: twisted_sliceness_obstruction(K, 2).verdict
        'obstructed'
"""

from .core.gaknot import GeneralizedAlgebraicKnot
from .invariants.H1_branched_cover import BranchedCoverHomology
from .invariants.character import Character, character_from_flat_values
from .invariants.finite_characters import (
    DeckAction,
    PrimaryBlock,
    PrimaryCharacterSpace,
    StructuralLinkingForm,
    canonical_generator,
    character_order,
    cyclic_subgroup_generators,
    deck_action,
    deck_orbit,
    deck_orbits,
    homology_order,
    invariant_metabolizer_exists,
    odd_self_dual_blocks,
    primary_blocks,
    primary_character_spaces,
    projective_points,
    subgroup_key,
)
from .invariants.character_transport import (
    InducedCompanionCharacters,
    induced_companion_characters,
    outer_torus_pattern_phase_orbit,
)
from .invariants.signature import SignatureFunction, SignaturePloter
from .invariants.casson_gordon import (
    CassonGordonInvariant,
    CassonGordonSummand,
    casson_gordon_invariant,
)
from .invariants.genus_bounds import (
    GenusObstructionResult,
    GilmerViolationWitness,
    PrimaryGenusCheck,
    PrimeDiagonalLinkingForm,
    gilmer_genus_obstruction,
)
from .invariants.torus_twisted_blanchfield import (
    YanagidaLocalModel,
    YanagidaLocalPairing,
    YanagidaTorusData,
    canonical_bezout_coefficients,
)
from .invariants.torus_character import (
    TorusCharacterOrbit,
    TorusPatternPhaseOrbit,
    torus_character_orbit,
    torus_pattern_phase_orbit,
)
from .invariants.torus_twisted_signature import (
    HermitianInertia,
    YanagidaExceptionalRoot,
    YanagidaSignatureJump,
    YanagidaSignatureProfile,
    exact_hermitian_inertia,
    yanagida_generic_signature_jumps,
    yanagida_local_signature_jump,
    yanagida_signature_profile,
)
from .invariants.metabelian_satellite import (
    AveragedTwistedSignatureFunction,
    SignatureJumpGap,
    Theorem419SignatureResult,
    TwistedSignatureJumpProfile,
    averaged_signature_from_representable_profile,
    classical_signature_jump_profile,
    theorem_4_19_signature_jumps,
    yanagida_twisted_signature_jump_profile,
)
from .invariants.iterated_torus_twisted_signature import (
    IteratedTorusMetabelianSignatureFunctionResult,
    IteratedTorusMetabelianSignatureResult,
    NondivisibleIteratedTorusMetabelianSignatureResult,
    iterated_torus_metabelian_signature_function,
    iterated_torus_metabelian_signature_jumps,
    iterated_torus_nondivisible_signature_jumps,
)
from .invariants.ckp import (
    CKPCableLevel,
    CKPLevelTerm,
    CKPRootMultiplicity,
    CKPTorusKnotData,
    ckp_cable_levels,
    ckp_torus_knot_data,
    zero_surgery_twisted_alexander_torus_knot,
)
from .invariants.cyclotomic_discriminant import (
    CyclotomicDiscriminantRepresentative,
    RelativePrimeDecomposition,
    SeifertMatrixPrimaryCheck,
    cabled_torus_seifert_matrix,
    cyclotomic_discriminant_representative,
    cyclotomic_hermitian_scalar,
    cyclotomic_prime_power_valuation_term,
    cyclotomic_scalar_valuation,
    cyclotomic_support,
    cyclotomic_valuation_parity,
    cyclotomic_valuation_sum,
    generator_prime_divisors,
    is_relative_inert_prime,
    is_totally_positive_in_real_subfield,
    normalize_cabling_generator,
    relative_prime_decomposition,
    seifert_matrix_primary_check,
)
from .invariants.algebraic_concordance import (
    ALGEBRAIC_CONCORDANCE_CRITERION_VERSION,
    AlgebraicCablingCoordinates,
    AlgebraicConcordanceLatticeResult,
    AlgebraicConcordanceResult,
    CablingExpansionTerm,
    PrimaryConcordanceComponent,
    SignatureJumpWitness,
    algebraic_cabling_coordinates,
    algebraic_concordance_invariants,
    algebraic_concordance_lattice,
    divisibility_level_generators,
    signature_from_cabling_coordinates,
)
from .invariants.torus_blanchfield import (
    CabledTorusBlanchfieldBlock,
    PrimaryBlanchfieldLocalization,
    SeifertBlanchfieldPrimaryCheck,
    YanagidaConcordanceComparison,
    YanagidaOrdinaryTorusBlanchfield,
    YanagidaPrimaryDiscriminantComparison,
    cabled_torus_blanchfield_block,
    laurent_involution,
    seifert_blanchfield_primary_check,
    uniformizer_conversion_factor,
    yanagida_discriminant_comparison,
    yanagida_reduced_witt_blocks,
    yanagida_satellite_blanchfield_blocks,
    yanagida_torus_blanchfield,
)

from .invariants.twisted_alexander import (
    twisted_alexander_h1_order,
    twisted_alexander_polynomial,
    zero_surgery_twisted_alexander,
    twisted_alexander_iterated_torus_knot,
    zero_surgery_twisted_alexander_iterated_torus_knot,
)
from .invariants.twisted_sliceness import (
    PrimeObstructionRecord,
    SquareCertificate,
    SubgroupSearchResult,
    SubspaceSearchResult,
    SurgeryOrderCache,
    TwistedSlicenessResult,
    VerdictTable,
    odd_part,
    odd_part_and_root,
    search_passing_block_subgroup,
    search_passing_subgroup,
    search_passing_subspace,
    square_certificate,
    twisted_sliceness_obstruction,
    twisted_sliceness_obstructions,
)

# Keep a lightweight public version string available even when the package is
# imported directly from ``src/`` rather than installed through packaging
# metadata.  ``tests/test_version.py`` verifies that this value stays aligned
# with the version declared in ``pyproject.toml``.
__version__ = '1.3.0'

__all__ = [
    '__version__',
    'GeneralizedAlgebraicKnot',
    'BranchedCoverHomology',
    'Character',
    'character_from_flat_values',
    'DeckAction',
    'PrimaryBlock',
    'PrimaryCharacterSpace',
    'StructuralLinkingForm',
    'canonical_generator',
    'character_order',
    'cyclic_subgroup_generators',
    'deck_action',
    'deck_orbit',
    'deck_orbits',
    'projective_points',
    'subgroup_key',
    'homology_order',
    'invariant_metabolizer_exists',
    'odd_self_dual_blocks',
    'primary_blocks',
    'primary_character_spaces',
    'InducedCompanionCharacters',
    'induced_companion_characters',
    'outer_torus_pattern_phase_orbit',
    'SignatureFunction',
    'SignaturePloter',
    'CassonGordonInvariant',
    'CassonGordonSummand',
    'casson_gordon_invariant',
    'GenusObstructionResult',
    'GilmerViolationWitness',
    'PrimaryGenusCheck',
    'PrimeDiagonalLinkingForm',
    'gilmer_genus_obstruction',
    'YanagidaTorusData',
    'YanagidaLocalModel',
    'YanagidaLocalPairing',
    'canonical_bezout_coefficients',
    'TorusCharacterOrbit',
    'TorusPatternPhaseOrbit',
    'torus_character_orbit',
    'torus_pattern_phase_orbit',
    'HermitianInertia',
    'YanagidaExceptionalRoot',
    'YanagidaSignatureJump',
    'YanagidaSignatureProfile',
    'exact_hermitian_inertia',
    'yanagida_local_signature_jump',
    'yanagida_generic_signature_jumps',
    'yanagida_signature_profile',
    'AveragedTwistedSignatureFunction',
    'SignatureJumpGap',
    'TwistedSignatureJumpProfile',
    'Theorem419SignatureResult',
    'averaged_signature_from_representable_profile',
    'classical_signature_jump_profile',
    'yanagida_twisted_signature_jump_profile',
    'theorem_4_19_signature_jumps',
    'IteratedTorusMetabelianSignatureFunctionResult',
    'IteratedTorusMetabelianSignatureResult',
    'NondivisibleIteratedTorusMetabelianSignatureResult',
    'iterated_torus_metabelian_signature_function',
    'iterated_torus_metabelian_signature_jumps',
    'iterated_torus_nondivisible_signature_jumps',
    'CKPCableLevel',
    'CKPLevelTerm',
    'CKPRootMultiplicity',
    'CKPTorusKnotData',
    'ckp_cable_levels',
    'ckp_torus_knot_data',
    'zero_surgery_twisted_alexander_torus_knot',
    'twisted_alexander_h1_order',
    'twisted_alexander_polynomial',
    'zero_surgery_twisted_alexander',
    'twisted_alexander_iterated_torus_knot',
    'zero_surgery_twisted_alexander_iterated_torus_knot',
    'PrimeObstructionRecord',
    'SquareCertificate',
    'SubgroupSearchResult',
    'SubspaceSearchResult',
    'SurgeryOrderCache',
    'TwistedSlicenessResult',
    'VerdictTable',
    'odd_part',
    'odd_part_and_root',
    'search_passing_block_subgroup',
    'search_passing_subgroup',
    'search_passing_subspace',
    'square_certificate',
    'twisted_sliceness_obstruction',
    'twisted_sliceness_obstructions',
    'CyclotomicDiscriminantRepresentative',
    'RelativePrimeDecomposition',
    'SeifertMatrixPrimaryCheck',
    'cabled_torus_seifert_matrix',
    'cyclotomic_discriminant_representative',
    'cyclotomic_hermitian_scalar',
    'cyclotomic_prime_power_valuation_term',
    'cyclotomic_scalar_valuation',
    'cyclotomic_support',
    'cyclotomic_valuation_parity',
    'cyclotomic_valuation_sum',
    'generator_prime_divisors',
    'is_relative_inert_prime',
    'is_totally_positive_in_real_subfield',
    'normalize_cabling_generator',
    'relative_prime_decomposition',
    'seifert_matrix_primary_check',
    'ALGEBRAIC_CONCORDANCE_CRITERION_VERSION',
    'AlgebraicCablingCoordinates',
    'AlgebraicConcordanceLatticeResult',
    'AlgebraicConcordanceResult',
    'CablingExpansionTerm',
    'PrimaryConcordanceComponent',
    'SignatureJumpWitness',
    'algebraic_cabling_coordinates',
    'algebraic_concordance_invariants',
    'algebraic_concordance_lattice',
    'divisibility_level_generators',
    'signature_from_cabling_coordinates',
    'CabledTorusBlanchfieldBlock',
    'PrimaryBlanchfieldLocalization',
    'SeifertBlanchfieldPrimaryCheck',
    'YanagidaConcordanceComparison',
    'YanagidaOrdinaryTorusBlanchfield',
    'YanagidaPrimaryDiscriminantComparison',
    'cabled_torus_blanchfield_block',
    'laurent_involution',
    'seifert_blanchfield_primary_check',
    'uniformizer_conversion_factor',
    'yanagida_discriminant_comparison',
    'yanagida_reduced_witt_blocks',
    'yanagida_satellite_blanchfield_blocks',
    'yanagida_torus_blanchfield',
]
