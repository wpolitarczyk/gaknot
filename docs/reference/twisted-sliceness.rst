Twisted Alexander sliceness obstructions
========================================

The criterion of the note ``notes/ga-twisted-sliceness.tex``: in each
prime-power degree, a slice GA-knot has a deck-invariant metabolizer on which
every prime-power character gives a square twisted order. The driver searches
for such metabolizers and stores certificates that can be verified
independently. Notebook 09 certifies with it that the knot of
Hedden, Kirk and Livingston [HKL12]_ is not slice.

The note explains each step of the procedure exactly: Section 6.5 gives a
flowchart of how one degree is decided, with every step pointing to the result
it rests on, and Section 6.6 lists where the block analysis of Section 6.3 is
implemented. The PDF is on the :doc:`notes page </notes>`.

Tutorials: :doc:`Twisted Alexander sliceness obstructions </tutorials/09_twisted_sliceness>`, :doc:`Finite characters, the deck action and blocks </tutorials/11_characters_deck_action_and_blocks>`, :doc:`Comparing the obstructions </tutorials/10_comparing_obstructions>`.

``gaknot.invariants.twisted_sliceness``
---------------------------------------

.. gaknot-module:: gaknot.invariants.twisted_sliceness
