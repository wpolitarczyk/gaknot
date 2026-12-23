References
==========

The following papers are the primary mathematical references for the
calculations implemented in ``gaknot``. The notes after each entry record the
specific role of the paper in the package; this is not intended as an
exhaustive bibliography of Casson--Gordon theory or knot signatures.

.. [MP23] Maria Marchwicka and Wojciech Politarczyk, *On the slice genus of
   generalized algebraic knots*, Journal of Knot Theory and Its Ramifications
   **32** (2023), no. 12, article 2350085. `journal
   <https://doi.org/10.1142/S0218216523500852>`__ `arXiv:2107.11299
   <https://arxiv.org/abs/2107.11299>`__

   This is the source for the GA-knot family studied by the project, the
   supported Casson--Gordon cabling calculations, and the genus-obstruction
   search reproduced by the regression suite.

.. [BCP-I] Maciej Borodzik, Anthony Conway, and Wojciech Politarczyk, *Twisted
   Blanchfield pairings and twisted signatures I: Algebraic background*,
   Linear Algebra and its Applications **655** (2022), 236--290. `journal
   <https://doi.org/10.1016/j.laa.2022.09.011>`__ `arXiv:2111.10632
   <https://arxiv.org/abs/2111.10632>`__

   This paper supplies the algebraic classification of real and complex
   linking forms, their Hodge numbers, and the signature-jump formalism used
   by the coverage-aware twisted-signature profiles.

.. [BCP-II] Maciej Borodzik, Anthony Conway, and Wojciech Politarczyk,
   *Twisted Blanchfield pairings and twisted signatures II: Relation to
   Casson--Gordon invariants*, Journal of the Institute of Mathematics of
   Jussieu **24** (2025), 1139--1195. `journal
   <https://doi.org/10.1017/S1474748024000458>`__ `arXiv:1809.08791
   <https://arxiv.org/abs/1809.08791>`__

   This paper defines the twisted signature functions used here, relates the
   metabelian case to Casson--Gordon invariants, and provides the satellite
   decomposition implemented from Theorem 4.19.

.. [BCP-III] Maciej Borodzik, Anthony Conway, and Wojciech Politarczyk,
   *Twisted Blanchfield pairings and twisted signatures III: Applications*,
   Glasgow Mathematical Journal **66** (2024), no. 3, 501--540. `journal
   <https://doi.org/10.1017/S0017089524000077>`__ `arXiv:2111.10631
   <https://arxiv.org/abs/2111.10631>`__

   This paper supplies the algorithm that extracts twisted signature jumps
   from primary twisted Blanchfield pairings and gives the explicit torus-knot
   calculations and applications that guide the implementation.

.. [CKP23] Anthony Conway, Min Hoon Kim, and Wojciech Politarczyk, *Non-slice
   linear combinations of iterated torus knots*, Algebraic & Geometric
   Topology **23** (2023), 765--802. `journal
   <https://doi.org/10.2140/agt.2023.23.765>`__ `arXiv:1910.01368
   <https://arxiv.org/abs/1910.01368>`__

   This paper is the source for the concrete metabelian character orbits,
   Proposition 3.2 representation matrices, the fixed exterior and
   zero-surgery twisted Alexander representatives, the ``s``-level
   decomposition, and the cyclotomic root-separation calculations
   reconstructed by the CKP API and notebook.

.. [HKL12] Matthew Hedden, Paul Kirk, and Charles Livingston, *Non-slice
   linear combinations of algebraic knots*, Journal of the European
   Mathematical Society **14** (2012), 1181--1208. `journal
   <https://doi.org/10.4171/JEMS/330>`__

   This paper is the source of the knot ``C_13 # T(2,15) # -C_15 # -T(2,13)``
   whose twisted sliceness obstruction is certified in notebook 09.

.. [MP18] Allison N. Miller and Mark Powell, *Symmetric chain complexes,
   twisted Blanchfield pairings and knot concordance*, Algebraic & Geometric
   Topology **18** (2018), 3425--3476. `journal
   <https://doi.org/10.2140/agt.2018.18.3425>`__

   Theorem 6.10 of this paper is the sliceness criterion that the twisted
   sliceness obstruction applies to GA-knots.

.. [Pol26] Wojciech Politarczyk, *Rigidity of linking forms of higher branched
   covers*, preprint (2026). `arXiv:2612.12781
   <https://arxiv.org/abs/2612.12781>`__

   The block decomposition of branched-cover homology under the deck action,
   the existence criterion for invariant metabolizers (Corollary 1.1.2), and
   the rigidity theorem (Theorem 5.2.6) behind the block search of the twisted
   sliceness obstruction.

.. [Y26] Koki Yanagida, *Blanchfield pairings and twisted Blanchfield pairings
   of torus knots*, preprint (2026). `arXiv:2602.07575v2
   <https://arxiv.org/abs/2602.07575v2>`__

   Yanagida's Theorem 1.1 and Remark 2.1 provide the cyclic ordinary
   Blanchfield pairing for torus knots used by the independent ordinary
   Blanchfield backend, while Theorems 1.2 and 1.3 provide the explicit local
   presentation and pairing matrices used for the twisted torus-pattern
   contribution. The implementation also records exactly the trivial and
   exceptional roots not covered by those twisted formulas.
