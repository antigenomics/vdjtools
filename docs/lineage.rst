B-cell lineage: hypermutation, targeting, selection, clonal families
====================================================================

:mod:`vdjtools.lineage` covers what happens to a B-cell receptor **after** rearrangement:
somatic hypermutation rewrites the V region, selection keeps some of those changes and discards
others, and the descendants of one rearrangement form a clonal family. Four table-in /
table-out entry points, in dependency order — each needs only what comes before it, and two of
the three analyses this exists for never build a tree.

.. contents::
   :local:
   :depth: 1


What the input has to be
------------------------

The SHM entry points read an **AIRR Rearrangement** table with ``sequence_alignment`` and
``germline_alignment`` present and **IMGT-gapped**: positions in the two strings have to
correspond, because every mutation is read off by comparing them position by position.
:func:`~vdjtools.lineage.clonal_families` needs much less — ``junction_nt``, ``v_call`` and
``j_call``.

.. warning::

   Do **not** feed these a table that went through :func:`vdjtools.io.read` with the default
   ``collapse=True``. Collapsing merges rows that share ``(v_call, j_call, junction)`` into one
   clonotype, which is right for repertoire statistics and destructive here: two sequences with
   the same junction and different V-region mutations are two independent observations of
   hypermutation, and collapsing them discards precisely the signal these functions measure.
   The CLI reads the table directly for this reason.

.. note::

   ``junction`` includes the conserved Cys104 and Phe118 anchors and IMGT ``cdr3`` does not, so
   ``junction_aa`` is two residues longer than ``cdr3_aa``. The family threshold is a *fraction*
   of the sequence's length, so feeding one where the other is meant shifts every call.


Mutation profiles
-----------------

:func:`~vdjtools.lineage.profile` returns two frames: one row per observed substitution, and one
row per **callable position**, which is the denominator.

.. code-block:: python

   import polars as pl
   from vdjtools.lineage import profile, profile_summary, IMGT_V_LENGTH

   df = pl.read_csv("airr.tsv", separator="\t", infer_schema_length=0)
   tables = profile(df, max_position=IMGT_V_LENGTH)
   profile_summary(tables)       # sequence_id, n_callable, n_mutations, mu_freq

Keeping the denominator as a table rather than a count is the point. A position is excluded for
exactly one reason, reported in ``mask_reason``: ``observed_ambiguous``, ``not_covered``,
``germline_ambiguous`` or ``germline_gap``. A short read and a run of ``N`` produce the same
missing mutations and mean different things, and a mutation frequency computed against sequence
length silently absorbs both.

Replacement and silent are decided **per mutation independently** — the germline codon with that
one position substituted — and ``codon_n_mutations`` carries how many changes the codon actually
holds, so a caller wanting a joint convention can regroup. A position whose germline codon is
not fully callable gets ``rs_class = null``: unclassified, not guessed.

Region boundaries use IMGT unique numbering, ``IMGT_V_REGIONS``, verified position for position
against an independently published region mask. **The V region ends at 312 and has no CDR3** —
an alignment running past it is in the junction, and labelling that ``cdr3`` inside a V mask puts
junctional nucleotides into a framework denominator. Past 312 the region is ``unknown``.


Targeting
---------

Hypermutation prefers particular 5-mer contexts. :func:`~vdjtools.lineage.fit_targeting` fits
the preference from **synonymous** mutations, the ones closest to invisible to selection:

.. code-block:: python

   from vdjtools.lineage import fit_targeting, motif_enrichment

   model = fit_targeting(tables)         # mutability + substitution per 5-mer
   motif_enrichment(tables)              # WRCY, RGYW, WA, TW, SYC, GRS

Each position enters the denominator weighted by ``n_synonymous / 3`` — the share of its three
possible substitutions that would be silent — rather than counting as one whole opportunity.
Whether a substitution *can* be synonymous is a property of the codon, and a position with no
synonymous alternative is a structural zero in the numerator; leaving it in the denominator
drags every context containing it toward zero for a reason that has nothing to do with AID.
``weight_denominator=False`` turns the weight off and reproduces the unweighted estimator; see
:func:`~vdjtools.lineage.fit_targeting` for what that change measures.

:func:`~vdjtools.lineage.motif_enrichment` compares observed mutations in each motif against a
**flat** positional expectation on purpose: that ratio is exactly the context preference a
targeting model encodes, so it is the right diagnostic for whether these data carry one.


Selection
---------

A raw R/S ratio is not selection. Codon structure and the hotspot landscape already make
replacements more likely in some regions than others before any cell is selected, so the
targeting expectation has to come out first:

.. code-block:: python

   from vdjtools.lineage import selection

   selection(tables, model=reference_model, by=("region",))

``sigma`` is the log odds ratio of observed replacements against what targeting alone predicts —
positive is enrichment over expectation, negative is purifying — with a Wilson interval from the
observed counts.

.. warning::

   **Fit the targeting model on a different panel from the one you test.** A model fitted on the
   same sequences has already absorbed the departure selection is meant to measure.
   :func:`~vdjtools.lineage.selection` refuses that case by comparing a fingerprint of the
   sequence identifiers, and ``allow_circular=True`` is the escape hatch for a demonstration.
   The check catches *identity*, not partial overlap — splitting a cohort into disjoint halves
   is still the caller's job.

Without a model the expectation is flat, and on real data that does not merely weaken the
signal: it **reverses the sign** of the CDR result. The measurement is recorded in
:mod:`vdjtools.lineage.selection`.


Clonal families
---------------

Sequences can only be clonally related if they share a V gene, a J gene and a junction length,
so :func:`~vdjtools.lineage.clonal_families` buckets on those and joins within a bucket when the
junctions differ by less than a fraction of their length — single linkage, the convention:

.. code-block:: python

   from vdjtools.lineage import clonal_families, distance_to_nearest

   distance_to_nearest(df)                        # choose the threshold from this
   clonal_families(df, threshold=0.15)            # adds clone_id, clone_size

**The threshold is not a constant and the default is not a recommendation.** It moves with
locus, depth and how closely related the donors are.
:func:`~vdjtools.lineage.distance_to_nearest` draws the distribution it is chosen from: bimodal
when the data support clonal inference at all, with related sequences in the near mode. A
*unimodal* result means the threshold cannot be chosen from these data, not that it belongs in
the middle. ``clonal_families`` reports the threshold it actually applied, in substitutions,
because a fraction becomes a different integer in every length bucket.

A row that cannot be compared — null junction, null gene call — becomes its own singleton rather
than joining a shared bucket. Uncomparable is not the same as compared-and-unrelated, and
pooling the two would merge every uncallable row into one enormous family that looks like a
result.

How it measures against published clonal-inference methods on a simulated benchmark, and the two
things that comparison does not license, are recorded in :mod:`vdjtools.lineage.families`.


Command line
------------

.. code-block:: bash

   vdjtools lineage profile    airr.tsv --max-position 312 -o shm.tsv
   vdjtools lineage motifs     airr.tsv -o motifs.tsv
   vdjtools lineage targeting  reference.tsv -o mutability.tsv
   vdjtools lineage selection  airr.tsv --targeting mutability.tsv -o selection.tsv
   vdjtools lineage families   airr.tsv --distances -o distances.tsv
   vdjtools lineage families   airr.tsv --threshold 0.12 -o families.tsv

``families`` writes a compact partition by default; ``--full`` keeps every input column.
Progress and warnings go to stderr, so the tables pipe cleanly.
