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


One germline per family
-----------------------

:func:`~vdjtools.lineage.family_trees` refuses a family whose rows disagree about the germline,
and it is right to: picking one of several germlines is a decision about the data rather than an
implementation detail. But the per-sequence germline an aligner writes is built from *that
sequence's* own V/D/J calls, and those vary within a real family -- an allele call flips on a few
heavily mutated reads and the clone ends up with two germlines differing at a handful of
positions. :func:`~vdjtools.lineage.clone_germline` is the step that resolves it, so that the
documented path does not refuse its own output:

.. code-block:: python

   from vdjtools.lineage import clonal_families, clone_germline, family_trees

   clones = clone_germline(clonal_families(df, threshold="auto"))
   trees = family_trees(clones, method="mst")

The germline carried by the most rows wins, ties going to the lexicographically smallest so the
result does not depend on row order. ``germline_variants`` records how many distinct germlines
the family carried and ``germline_resolved`` whether this changed anything, so a family that
needed resolving stays visible rather than being quietly normalised. Germlines of **different
lengths** are refused by name: the alignment columns are in register position by position, so
substituting one of another length would shift every mutation call in those rows.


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

.. _lineage-branch-counting:

Counting carriers, or counting events
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every rate above divides mutations carried by a sequence by opportunities in that sequence. On
a clonal family those carriers are not independent observations: a mutation that arose once,
early, is counted again in every descendant that inherited it. Measured on 34 published
families, the median site is carried by 4.0 sequences for each time it arose.

:func:`~vdjtools.lineage.branch_profile` returns the same two tables counted on the **branches**
of a tree — the child's alignment against its parent's — so each substitution is counted once,
where it happened. It feeds :func:`~vdjtools.lineage.selection` and
:func:`~vdjtools.lineage.profile_summary` unchanged, and ``--on branch`` reaches it from
``lineage profile`` and ``lineage selection``.

.. code-block:: python

   from vdjtools.lineage import branch_profile, family_trees, selection

   selection(branch_profile(family_trees(df)), model=targeting)

Three things change with it, and the third is the reason to use it. Classification is decided
from the **parent's** codon, which is the state the substitution acted on — on a twice-mutated
codon that is not the germline's codon. The 5-mer context likewise comes from the parent, so a
hotspot an earlier mutation created is a hotspot for the branches below it and not for the ones
above. And the opportunity denominator counts each ancestor once per child, which is how often
it was at risk.

**What that costs, measured.** 34 published families, 272 sequences, against a targeting model
fitted on an independent 1,999-record panel:

.. list-table::
   :header-rows: 1

   * - region
     - carrier sigma
     - carrier 95 % interval
     - branch sigma
     - branch 95 % interval
   * - cdr1
     - +0.4496
     - 0.3014 to 0.5979
     - -0.1173
     - -0.4142 to 0.1795
   * - cdr2
     - +0.4923
     - 0.3728 to 0.6118
     - +0.2956
     - -0.0083 to 0.5996
   * - fwr1
     - -0.4892
     - -0.6017 to -0.3767
     - -0.4226
     - -0.6367 to -0.2084
   * - fwr2
     - -0.1538
     - -0.2691 to -0.0385
     - -0.3580
     - -0.6103 to -0.1056
   * - fwr3
     - -0.0485
     - -0.1291 to 0.0322
     - -0.4035
     - -0.5962 to -0.2109

Counting events instead of carriers removes 80 % of the apparent observations — 7,260 down to
1,438, a factor of 5.05 — and the intervals widen by 1.90x to 2.54x. The region ordering is
unchanged (cdr2 above cdr1, both above every framework region, fwr1 lowest), so the conclusion
the figure is usually drawn for survives. What does not survive at this cohort size is the
precision: cdr1's interval moves from clear of zero to spanning it. That is not evidence
against selection in cdr1 — it is the estimator declining to claim a resolution that 149
independent events cannot support, where 814 correlated carriers appeared to.

.. note::

   The sign reversal recorded above for a **flat** expectation is a separate measurement, made
   per sequence on 1,999 records, and nothing here re-measures it. These two tables are both
   fitted against a targeting model; the only thing that changes between them is what counts
   as an observation.

Branch counting inherits the topology's assumptions — it is the parsimony answer on the tree it
is given, not a likelihood estimate of a substitution rate — and it needs clonal families, so
``--on branch`` refuses an input without a ``clone_id`` column rather than inventing one.


.. _lineage-omega:

Selection as omega, under a codon substitution model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``sigma`` above is a count. :func:`~vdjtools.lineage.codon_selection` answers the same question
through a **process**: a continuous-time Markov chain over the 61 sense codons, run along the
tree, with the branch lengths estimated by maximum likelihood and one ``omega`` — the ratio of
non-synonymous to synonymous substitution rate — per region.

.. code-block:: python

   from vdjtools.lineage import codon_selection, family_trees, load_targeting

   trees = family_trees(df, method="mst", min_size=2)
   codon_selection(list(trees.values()), partition="region",
                   model=load_targeting("panel.mutability.tsv"), n_jobs=0)

The no-selection point is **1**, not the 0 of ``sigma``. Everything is implemented here —
there is no external phylogenetics backend, nothing is shelled out to and nothing is vendored,
so a plain ``pip install vdjtools`` delivers it like every other advertised capability.

What the chain assumes, stated once rather than scattered through the code:

* **The germline is the root and its state is known.** No stationary distribution is imposed
  there: a clonal family is a few rounds of hypermutation away from a sequence we have, and
  running the chain to equilibrium at its root would claim more than the data supports.
* **An inferred node is integrated over, never conditioned on.** ``method="nj"`` adds
  unobserved ancestors; their reconstructed sequences are not read at all, because treating a
  parsimony reconstruction as data would put a parsimony answer inside a likelihood.
* **A targeting model scales each codon's rate.** That is one scalar per codon, so the three
  positions of a codon share it — the positional asymmetry a 5-mer model also carries is *not*
  modelled, and since synonymous changes concentrate at third positions this is the
  approximation most likely to move ``omega``.
* **A site is dropped for a family** when the germline codon cannot be read or when any
  observed node carries a stop codon, which the 61-state chain has no state for.
  ``n_sites_dropped`` reports how many; a codon merely containing an ambiguity is *missing at
  that node*, not dropped.

``--interval`` adds profile-likelihood bounds: the value at which twice the log-likelihood drop
from the maximum reaches the chi-square quantile on one degree of freedom, with kappa, the other
omegas and every branch length re-optimised at each trial value. A side that never drops far
enough returns ``null`` rather than the search limit — a bound that was not found is not a bound.

**What it costs, and why it is a knob rather than a default.** The fit is a nested optimisation:
every trial ``(kappa, omega…)`` re-estimates every branch length of every family. ``n_jobs`` is
**worker processes**, not kernel threads, and splits the families; the answer is identical at
every setting, only the wall time changes. There is no serial fallback — a pool that cannot
start raises, because one that quietly runs serially is indistinguishable from a slow one.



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

.. _lineage-likelihood-ratio:

Clonal families by likelihood ratio
-----------------------------------

A junction threshold asks how far apart two sequences are. :mod:`vdjtools.lineage.likelihood`
asks a different question: how surprising is their agreement under the model that generated
them? Two sequences sharing a junction the recombination model makes readily are weak evidence;
the same agreement on a junction it makes rarely is strong evidence. A distance cannot tell
those apart, and that is why a fixed threshold loses recall as hypermutation rises -- recorded
in :mod:`vdjtools.lineage.families` as a fall from recall 1.00 to 0.17 between simulated
mutation frequencies 0.01 and 0.30, with precision never dropping.

The statistic is a ratio of two marginal likelihoods over the ancestral junction ``a``, and
neither of them guesses what ``a`` was:

.. math::

    \Lambda(s_1, s_2) = \frac{\sum_a P_\mathrm{gen}(a)\,P(s_1 \mid a, t_1)\,P(s_2 \mid a, t_2)}
                              {\sum_a P_\mathrm{gen}(a)\,P(s_1 \mid a, t_1)\;
                               \sum_a P_\mathrm{gen}(a)\,P(s_2 \mid a, t_2)}

Every term is :func:`~vdjtools.model.pgen_weighted` and nothing else. The joint is that
function applied to the **elementwise product** of the two sequences' emission matrices,
because ``prod_q W_1[q, a_q] W_2[q, a_q]`` is exactly the weight one shared ancestor earns.

.. code-block:: python

   from vdjtools.lineage import lr_families, markov_threshold, sequence_distances
   from vdjtools.model import load_bundled

   model = load_bundled("IGH")
   lr_families(df, model)                    # clone_id, and the threshold it used
   markov_threshold(df.height)               # what a pair had to clear
   lr_families(df, model, alpha=1e-6)        # a tighter operating point

``alpha`` defaults to :data:`~vdjtools.lineage.DEFAULT_ALPHA`, **1e-3**, and that value is
measured rather than conventional -- see :ref:`lineage-impossible-edges` for the two-donor pool
it comes from. On the published benchmark the same change is pure cost, because that panel has
no false link to remove at either value: recall 0.9160 to 0.8230 at simulated mutation frequency
0.20 and 0.8628 to 0.7415 at 0.30, precision 1.0000 and zero false links throughout (2,500
families, 7,499 sequences). Pass ``alpha=0.05`` for the looser operating point.

**The threshold is not fitted.** Under the null a likelihood ratio has expectation 1, so over
the :math:`N(N-1)/2` pairs of a repertoire, admitting a pair at
:math:`\log \Lambda > \log\frac{N(N-1)}{2} + \log\frac{1}{\alpha}` bounds the *expected*
number of false links by :math:`\alpha` by Markov's inequality. Nothing is calibrated on a
benchmark and no prevalence is estimated, so the bound does not inherit a benchmark's cohort.
Contrast ``threshold="auto"``, whose offset is calibrated and says so.

Two things the function will not do. It refuses two junctions of different lengths rather than
aligning them, because one shared ancestor has one length and silently aligning two is an indel
model nobody asked for. And it refuses a sequence with no measured distance rather than
standing a cohort constant in for one: :func:`~vdjtools.lineage.sequence_distances` returns a
null where nothing was callable, and a null has no admissible default.

``screen`` is a declared admissible bound, not a decision rule. A pair differing in more than
that many junction positions is never scored, because the ratio for such a pair is far below
any threshold and scoring it would dominate the bill. The default ``"auto"`` derives the bound
per pair from the two sequences' own distances from germline
(:func:`~vdjtools.lineage.screen_limits`): two clone members differ at a junction position only
if one of them changed there, so their mismatch share is at most the sum of their distances,
and the limit is that binomial's upper tail. A lightly mutated pair is screened tightly and a
heavily mutated one is not, which a single fraction cannot do.

Three quantities the ratio needs, and none of them has a default standing in for a measurement:

``kappa``
    the transition/transversion **rate** ratio, measured from the frame by
    :func:`~vdjtools.lineage.estimate_kappa` when not supplied. Note it is the rate ratio and
    not the count ratio, which is one half when nothing is biased. Measured on the published
    benchmark it is **1.0040** at simulated mutation frequency 0.30 and **0.9996** at 0.20
    (2,500 true families, 7,499 sequences) -- that simulation is unbiased, so the value changes
    nothing there. Real repertoires are another matter: **1.953** on one donor and **1.912** on
    another of a published IGH panel (ArrayExpress E-MTAB-11193, 3,919 and 3,998 clonotypes
    sampled as whole V/J/length buckets), so the 1.0 that used to be assumed was wrong by
    roughly a factor of two on real somatic hypermutation and right on every simulation. The
    estimate carries a prior of one transition to two transversions -- the proportion an
    unbiased process gives -- weighted :data:`~vdjtools.lineage.likelihood.KAPPA_PSEUDOCOUNT`,
    so a thin cohort shrinks toward no bias instead of toward infinity.

``error_rate``
    the per-base error of a sequence as read, one number or a column of them. It is a **floor on
    the distance**, never evidence of a shared mutation: without it one misread base in the
    junction of an otherwise unmutated pair rules out their common ancestor outright. The shared
    branch is still bounded by the distances measured, because an error is private to its read.

    There is no default, and the right order of magnitude is known from two independent places.
    Sequencing error is Phred: at a typical Phred 30-40 a single read carries 10\ :sup:`-3` to
    10\ :sup:`-4` per base. Pre-amplification error is per base per cycle and survives
    consensus: 0.31 to 5.29 x 10\ :sup:`-5` across six polymerases, with the linear
    amplification that attaches a UMI costing 5 +/- 1 times a PCR cycle, so a 20-cycle first PCR
    leaves roughly 0.6 x 10\ :sup:`-4` to 10\ :sup:`-3` per base [Shagin2017]_. Measured
    directly against the constant region of a public UMI IGH panel, a molecule read once carries
    3.4 x 10\ :sup:`-3` and one read twenty times or more carries **2.15 x 10\ :sup:`-4`** --
    inside the band those polymerase rates predict, from a measurement that shares nothing with
    them.

.. [Shagin2017] Shagin DA, Shagina IA, Zaretsky AR, Barsova EV, Kelmanson IV, Lukyanov S,
   Chudakov DM, Shugay M. A high-throughput assay for quantitative measurement of PCR errors.
   *Sci Rep.* 2017;7(1):2718. doi:10.1038/s41598-017-02727-8

``condition_genes``
    scores a bucket given the V and J gene its members share, so that agreement becomes part of
    the evidence rather than only a bucketing device. On the same two slices it lifts recall
    from 0.8167 to 0.9160 at mutation frequency 0.20 and from 0.7187 to 0.8628 at 0.30, with
    precision 1.0000 throughout -- counted rather than rounded, 0 false links of 13,945 and
    13,136 predicted pairs.

.. _lineage-impossible-edges:

Choosing an operating point without a truth label
-------------------------------------------------

A simulation has a truth column and a repertoire does not, so precision has to come from events
that **cannot have happened**. Over the minimum spanning tree of each inferred family, four
kinds of edge are impossible or near enough: a class-switch running backwards along the isotype
order, a V or J allele changing inside a family, a change in the number of alignment indels, and
a mutation parsimony has to reverse. None of them is a null model or a permutation -- nothing is
shuffled, and each is counted on the inferred families themselves.

Measured on one donor of E-MTAB-11193, 3,919 clonotypes in 62 buckets, 505,509 candidate pairs,
measured kappa 1.953, mean V-region distance 0.0921:

.. list-table::
   :header-rows: 1

   * - decision
     - screen
     - pairs scored
     - links
     - families
     - largest
     - backwards switches
     - indel changes
     - reversions
   * - likelihood ratio
     - 0.05
     - 61,842
     - 61,832
     - 518
     - 178
     - 13 / 1,358
     - 29 / 1,619
     - 286 / 1,619
   * - likelihood ratio
     - 0.20
     - 75,092
     - 74,559
     - 526
     - 189
     - 21 / 1,693
     - 79 / 1,957
     - 582 / 1,957
   * - likelihood ratio
     - auto
     - 167,171
     - 75,295
     - 521
     - 189
     - 25 / 1,725
     - 87 / 1,990
     - 618 / 1,990
   * - screen alone
     - 0.20
     - 75,092
     - 75,092
     - 508
     - 189
     - 32 / 1,740
     - 83 / 2,006
     - 625 / 2,006
   * - screen alone
     - auto
     - 167,171
     - 167,171
     - 83
     - 789
     - 106 / 2,381
     - 159 / 2,623
     - 1,346 / 2,623

``alpha`` at the widest screen, same donor, same scores:

.. list-table::
   :header-rows: 1

   * - alpha
     - links
     - families
     - largest
     - backwards switches
     - indel changes
     - reversions
   * - 5e-2
     - 75,295
     - 521
     - 189
     - 25 / 1,725
     - 87 / 1,990
     - 618 / 1,990
   * - 1e-3
     - 74,479
     - 524
     - 189
     - 22 / 1,704
     - 83 / 1,968
     - 595 / 1,968
   * - 1e-6
     - 72,144
     - 523
     - 189
     - 21 / 1,648
     - 76 / 1,916
     - 550 / 1,916
   * - 1e-12
     - 65,816
     - 487
     - 189
     - 20 / 1,477
     - 53 / 1,741
     - 434 / 1,741

**Inside one donor alpha is a weak lever and that is the right reading, not a disappointment.**
Twelve orders of magnitude take the links down 13 % and the backwards-switch rate from 1.45 %
to 1.35 %; the largest family never breaks. What is left is edges inside families that really
are related, where a reversion is an ordinary parsimony artefact rather than a wrong link.

**Across donors it is a strong lever**, because there it removes bridges rather than family
interiors. Pooling two donors makes every link spanning them false by construction: over six
reproducible subsamples (1,145 to 2,189 clonotypes each, 503,655 linked pairs in all) there are
**198 cross-donor pairs**, all of them in one subsample, and on that subsample tightening alpha
from 5e-2 to 1e-3 to 1e-6 takes them from **198 to 72 to 6** while the links fall 37 %. At 1e-3
the single chained cross-donor family becomes two. That is where
:data:`~vdjtools.lineage.DEFAULT_ALPHA` comes from: 1e-3 costs 5 % of the links and removes
nearly two thirds of the demonstrably false ones.

**The within-donor false-link rate is not measurable and that is a property of the biology, not
a gap in this benchmark.** A false link between two sequences of one donor is invisible to the
cross-donor construction, so the rate above is a lower bound -- and no sorting design closes it.
Sorting purity alone puts naive cells into a plasma-cell gate and the reverse, so one percent
carry-over is a thousand clonotypes in the wrong compartment and can seat a plasma-cell clone at
the top of a naive one; cross-sample contamination does the same across libraries. A
compartment pair is therefore never a pair that cannot share a clone, and a design that
promised one would be measuring its own gate.

Two things to read off it. **The screen stops deciding anything past 0.20**: widening it from
0.20 to 0.50 takes the likelihood ratio's links from 74,559 to 75,295 and leaves the family
count and the largest family where they were, while the pairs scored grow sevenfold. So
``screen="auto"`` is a cost control and ``alpha`` is the decision -- auto reaches the same links
as the widest fixed screen having scored a third as many pairs.

**And the screen alone runs away where the ratio does not.** At the same admissible bound,
taking every screened pair as a link collapses 508 families into 83, puts 789 of 3,919
clonotypes into one component, and quadruples the backwards-switch rate (4.47 % against 1.48 %).
That is single-linkage chaining, and it is the failure the ratio exists to prevent.

The distance itself is the plain share of callable sites that differ, **not** corrected for
multiple hits. Measured: a K80 correction lowers recall from 0.7187 to 0.6997 at mutation
frequency 0.30 and changes nothing else, so it is not applied.


Reading the data, and the germline it was called against
--------------------------------------------------------

:func:`~vdjtools.lineage.read_lineage` reads an AIRR table **without collapsing anything**.
This matters enough to be a separate function: :func:`vdjtools.io.read` collapses duplicate
``(v_call, j_call, junction)`` rows into clonotypes, which is right for repertoire statistics
and wrong here — two sequences with the same junction and different mutations are two
observations of hypermutation, and collapsing them discards exactly the signal this subpackage
measures.

.. code-block:: python

   from vdjtools.lineage import read_lineage, alignment_report

   df = read_lineage("airr.tsv")
   df.lineage_dropped        # rows with no usable alignment
   alignment_report(df)      # lengths, gaps, clones -- before anything is computed

.. _lineage-genotype:

The genotype gate
-----------------

An SHM profile is a comparison against an assigned germline allele, so it is only as good as
that assignment. When a subject carries a V allele the reference does not have, every sequence
assigned to the nearest reference allele scores a mutation at every position where the two
differ. The result is a fully populated, entirely plausible mutation profile — of an allele
difference rather than of hypermutation. Nothing about the numbers says so.

The signature is **sharing**. Hypermutation is private to a lineage, so an independent sequence
rarely carries the same mutation as another; a germline difference is carried by every sequence
using that allele.

There are two halves to this, and they answer different questions. If the donor's genotype is
already known, say it; the search below is for what no genotype named.

A genotype you already have
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~vdjtools.lineage.restrict_genotype` narrows every call to the alleles the donor carries.
arda owns the measurement — :func:`arda.genotype.infer_genotype` infers one, and the restriction
itself is :func:`arda.genotype.restrict` — so nothing about which alleles exist is decided here.

:func:`~vdjtools.lineage.load_genotype` takes any of three routes, and they are interchangeable:
arda's mapping, a genotype TSV, or a plain list of allele names. **None of them requires arda to
have inferred anything**; an OGRDB-style set somebody typed is as good an input as one arda
measured, and it is checked against the reference so that a typo stops the run rather than
silently restricting nothing.

.. code-block:: python

   from vdjtools.lineage import genotype_digest, load_genotype, manifest, restrict_genotype

   donor = load_genotype("donor_genotype.tsv")          # or ["IGHV1-2*02", ...], or arda's dict
   df = restrict_genotype(df, donor)                    # adds v_call_genotyped, genotype_status
   prov = manifest(genotype_source="donor_genotype.tsv", genotype_digest=genotype_digest(donor))

``genotype_status`` keeps four outcomes apart, and the first two are the ones usually collapsed:

``not_genotyped``
   the genotype says nothing about this gene, so the call is untouched. A refusal to answer is
   not a contradiction.
``unchanged``
   the genotype names this gene and agrees with the call.
``narrowed``
   the usual case, and the point of the exercise.
``contradicted``
   every allele named belongs to a genotyped gene and none is carried. ``v_call_genotyped`` is
   **empty** — a value, not a dropped row, so a consumer answers it per row. Its per-gene rate is
   also the sharpest available check that the genotype itself is right: a genotype that lost a
   carried allele makes one gene's rate spike while its neighbours sit at the error floor.

Reading ``not_genotyped`` as ``unchanged`` is how a genotype that covered a third of a repertoire
comes to read as one that agreed with all of it.

A difference no genotype named
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from vdjtools.lineage import profile, genotype_candidates, apply_genotype_mask

   tables = profile(df)
   suspect = genotype_candidates(tables, calls=df, subject_column="subject_id",
                                 clone_column="clone_id")
   tables = apply_genotype_mask(tables, suspect, calls=df)

.. warning::

   **Pass** ``clone_column``. Clonally related sequences share mutations by *descent*, so one
   expanded clone contributes its private mutations once per member; at the default 50%
   threshold a single clone that is half the sequences using an allele makes every one of its
   mutations look like a germline difference. With ``clone_column`` each clone counts once.

   Without one the function still runs — a dataset may genuinely have no clonal structure — but
   it records ``counted="sequences"`` in the result, so the weaker basis travels with the
   numbers rather than being recoverable only from the call site.

``subject_column`` matters for the same kind of reason: a polymorphism belongs to a person, so
pooling subjects dilutes a real difference toward its population frequency and can hide it.

Masking moves the position out of the numerator **and** the denominator together. The
opportunity row stays, marked not callable with ``mask_reason="germline_genotype"``, so how much
was gated is still readable off the table afterwards.


.. _lineage-auto-threshold:

Choosing the junction threshold
-------------------------------

A fixed threshold is the single biggest thing wrong with bucket-and-threshold clustering, and it
fails in **one direction**: as hypermutation rises, members of one family diverge past the cutoff
and the family shatters. ``threshold="auto"`` measures the frame's own V-region mutation
frequency and uses ``mu + 0.06``:

.. code-block:: python

   from vdjtools.lineage import clonal_families, mutation_frequency, auto_threshold

   mutation_frequency(df)                      # pooled mutations / callable positions
   clonal_families(df, threshold="auto")

Measured on a published simulation benchmark -- 5 mutation frequencies x 3 seeds, ~30,000 IGH
sequences and 10,000 true families each, every method scored by the same code on identical
input. Mean pairwise F1 over the three seeds:

.. list-table::
   :header-rows: 1
   :widths: 14 16 14 16 20 20

   * - mutation freq
     - fixed t=0.15
     - ``auto``
     - best grid t
     - best published
     - which
   * - 0.01
     - 0.9731
     - **0.9969**
     - 0.9975
     - 0.9948
     - crude 0.12
   * - 0.05
     - 0.9839
     - 0.9886
     - 0.9895
     - **0.9906**
     - partis
   * - 0.10
     - 0.9544
     - 0.9654
     - 0.9745
     - **0.9838**
     - partis
   * - 0.20
     - 0.5307
     - 0.9101
     - 0.8984
     - **0.9441**
     - hilary full
   * - 0.30
     - 0.2905
     - 0.8268
     - 0.8241
     - **0.8600**
     - hilary full

The fixed threshold holds precision at 0.999 throughout while **recall falls from 1.00 to 0.17**
between mutation frequencies 0.01 and 0.30 — it never merges families wrongly, it just stops
joining them. ``auto`` keeps recall at 0.84 or better everywhere, and lands within 0.034 F1 of
the best published method at every level.

.. note::

   The 0.06 offset is **calibrated on this benchmark**, so the comparison against the per-frequency
   grid optimum is a calibration curve rather than an independent test of the constant. What it
   does show is that the *shape* of the rule carries the result and not the fit: ``auto`` matches
   or beats the best grid threshold at every frequency (-0.0009 to +0.0117), which the constant
   alone cannot explain. It is one simulation study at one repertoire size.

   ``auto`` **raises** when the frequency cannot be measured. An automatic threshold that quietly
   falls back to a fixed one is the worst of both: it reports a number it did not measure, under
   a name that says it did.


Lineage trees
-------------

A clonal family's natural shape is a tree rooted at the **germline** — the unmutated
rearrangement every member descends from. Having the germline makes the root known rather than
estimated, which is the one thing B-cell phylogenetics has that most phylogenetics does not.

.. code-block:: python

   from vdjtools.lineage import family_trees, ancestral, to_newick, switch_count

   trees = family_trees(df, method="mst")        # one per clone_id
   tree = trees["C1"]
   ancestral(tree)                               # per-node states
   to_newick(tree)

Two topologies answer different questions. ``method="mst"`` builds the minimum spanning tree over
the germline and the observed sequences and orients it away from the germline, so every node is
something actually sequenced and an observed sequence can be the ancestor of another — which in a
B-cell lineage is often true. For symmetric edge weights the MST oriented from a root *is* the
minimum spanning arborescence from that root, so this is exact rather than a heuristic.

``method="nj"`` builds a bifurcating tree by neighbour joining with the germline as outgroup. Its
internal nodes are **unobserved**, and that is the point: a plasma cell's antibody need not be in
the sampled repertoire, so an inferred intermediate is a legitimate candidate rather than an
artefact.

.. note::

   Ancestral reconstruction here is **maximum parsimony**, and that is a deliberate ceiling.
   Parsimony on a rooted tree is exact, cheap and deterministic, and it does not pretend to a
   substitution model it has not fitted. Maximum-likelihood ancestors under a codon model are a
   different claim and belong to a backend that fits one. Where parsimony cannot decide a
   position, the reconstructed sequence carries an IUPAC ambiguity code rather than a guess —
   a reconstructed ancestor that silently invents residues is a sequence somebody will search a
   mass spectrum against.

:func:`~vdjtools.lineage.from_newick` reads trees built elsewhere, so a topology from another
method can go through the same switch counting and export. ``root=`` re-roots an unrooted tree on
the germline tip, which is what turns a phylogeny into a lineage.


Compartment switching
---------------------

:func:`~vdjtools.lineage.switch_count` counts the fewest label changes a family's tree requires,
for any discrete per-node trait — tissue, timepoint, isotype:

.. code-block:: python

   switch_count(tree, {"seq1": "blood", "seq2": "tumour"})

A family confined to one compartment scores 0; one whose members alternate scores high. Nodes
with no label — inferred ancestors, or observations that could not be typed — are free to take
whatever label costs least, which is what makes the count a minimum.

.. warning::

   **This is a count, not a test.** It says what the tree requires, not whether that is more or
   fewer switches than chance would give; that needs a null model this does not build and should
   not choose for you. It is also not the published PS/SP switch statistics, which are a
   different quantity from a different method — do not report it as those.

How the trees and switch counts compare against published lineage trees is recorded in
:mod:`vdjtools.lineage.trees`.


.. _lineage-occupancy:

Compartment occupancy and persistence
-------------------------------------

The switch count says how often a lineage changed compartment. It does not say *which*
compartments it occupies, how much of it sits in each, or whether a compartment was even
sampled. :func:`~vdjtools.lineage.compartment_summary` answers those, one row per family and
compartment:

.. code-block:: python

   from vdjtools.lineage import compartment_summary, family_trees

   trees = family_trees(df, method="mst")
   compartment_summary(list(trees.values()), labels,
                       compartments=["blood", "tumour", "lymph"])

``labels`` maps a ``sequence_id`` to its compartment. The columns split into three groups:
how much (``n_observations``, ``n_nodes``, ``occupancy``), where in the tree (``min_depth``,
``max_depth``, ``mean_depth``, ``min_distance_from_root``, ``n_tip_nodes``,
``n_internal_nodes``) and how much is shared (``n_shared_nodes``).

**A node several observations collapsed onto belongs to every compartment they came from.** One
sequence seen in blood and in tumour is the tumour-blood observation, not a conflict to resolve
to a single label, so it is counted under both and ``n_shared_nodes`` says how many such nodes
there are. :func:`~vdjtools.lineage.node_labels`, which parsimony uses, makes the opposite
choice on purpose: a Fitch state must be single-valued.

.. important::

   **"Not found in a compartment we sampled" and "a compartment we never sampled" are different
   values in the ``status`` column**, not a difference the reader is expected to reconstruct
   from which rows happen to be absent.

   ========================  ==========================================================
   ``status``                meaning
   ========================  ==========================================================
   ``observed``              at least one observation of this family carries it
   ``not_detected``          it was sampled here and nothing came back
   ``not_sampled``           it was not sampled here
   ``availability_unknown``  no design was declared, so neither of the two above
   ========================  ==========================================================

   The counts and ``occupancy`` are **null** rather than ``0`` for the last two. A zero there
   is a measurement nobody made. Passing ``compartments=`` declares what the design sampled;
   ``sampled={clone_id: [...]}`` refines it per family for a cohort whose donors were not all
   sampled alike, and a family it does not mention is refused rather than assumed.

Persistence needs the sampling **order**, and it has no default:

.. code-block:: python

   from vdjtools.lineage import persistence

   persistence(list(trees.values()), timepoints, order=["d0", "d14", "d28"])

``span`` is the number of ordered samples from the first occupied to the last inclusive, and
``contiguous`` says whether every sample in between was occupied — a family absent from the
middle sample is a real pattern, and a span alone hides it. A label outside ``order`` raises
rather than being dropped, because dropping it would silently shorten a span. With fewer than
two timepoints the rows carry ``not_identifiable_from_design`` and the trajectory columns are
null.

.. warning::

   **Nothing here reports a direction, an elapsed time or a migration.** Depth in a tree is
   ancestry, not geography: a compartment near the trunk may simply be the one that was
   sampled more deeply, and a compartment that was never sampled leaves no node at all. Ordered
   samples establish that a family was present at two times; they do not say what happened in
   between, and read weight is not cell count on either date. These are refusals, not gaps — the
   API returns no such column and ``persistence`` cannot be called without an explicit order.


.. _lineage-spectrum:

The site frequency spectrum
---------------------------

A repertoire-wide mutation frequency says how much a sample hypermutated. It does not say
whether a family's mutations are **shared** — carried by most of its members, so they arose
early and every later cell inherited them — or **private** to single members. That shape is
what :func:`~vdjtools.lineage.site_spectrum` reports:

.. code-block:: python

   from vdjtools.lineage import site_spectrum, spectrum_bins, branch_events, family_trees

   sites = site_spectrum(df)                       # one row per distinct mutation per family
   spectrum_bins(sites, bins=20, by=("clone_id",))
   branch_events(family_trees(df))                 # how often each one arose

Three things the table keeps apart, because collapsing any of them loses a real distinction:

**A mutation is a position and a pair of bases.** ``(position, ancestral_base, derived_base)``
is the identity, so two members carrying different derived bases at one position are two
sites. Pooling them would report a frequency no substitution actually has. On 34 published
lineage families, 65 positions carry more than one derived base.

**The denominator is per site.** ``n_callable`` is how many of the family's members could be
read at that position and travels with every row, so a frequency of 1.0 over two covered
members is never mistaken for one over forty. ``n_family`` is beside it.

**A weight is not a count of sequences.** Any of ``duplicate_count``, ``umi_count`` and
``cell_count`` present in the input adds ``<weight>_carrying``, ``<weight>_callable`` and
``<weight>_frequency``; the unweighted columns are untouched, and nothing sums them together.

``rs_class`` is decided from the germline codon with that one position substituted, so it is a
property of the site rather than of a carrier, and it is null exactly when the germline codon
could not be read.

Carriers are not origins
~~~~~~~~~~~~~~~~~~~~~~~~

``n_sequences`` is **presence**: how many members carry the mutation. A mutation carried by
thirty members of one family may have arisen once and been inherited twenty-nine times.
:func:`~vdjtools.lineage.branch_events` counts the tree edges that change the base instead,
and joins the spectrum on the mutation identity. On the same 34 families the median site is
carried by **4 members per origin**, and the most-carried one is in **40 members from a single
origin** — so a spectrum read as a count of mutational events would be wrong by that factor.

A row that does not join has an event whose ancestral base is not the germline's: the site
mutated more than once along one lineage, which is information rather than a mismatch.

Choosing the root
~~~~~~~~~~~~~~~~~

``root="germline"`` counts every substitution the family ever accumulated, so a position fixed
throughout has frequency 1. ``root="mrca"`` counts from the family's most recent common
ancestor, so the fixed ones vanish and only within-family diversification is left. The root is
recorded in the output on every row, because it changes what a mutation is.

On an MST the MRCA is the lowest node whose subtree holds every member, which is either the
germline or a sequence somebody read — so it carries no reconstructed and no ambiguous bases.
A parsimony ancestor would, and an ambiguity in the root of a spectrum silently drops the
sites it covers.

.. note::

   Measured on 34 published lineage families (272 sequences, 1,348 distinct mutations):
   **51.1 % of sites are fixed** in their family and 27.2 % are singletons, a strongly
   U-shaped spectrum. Rooting on the MRCA leaves 628 sites, **none of them fixed** — which is
   the definition working, not a filter.

Replacement and silent rates per frequency bin
----------------------------------------------

A spectrum says how widely a family's mutations are shared. It does not say whether the shared
ones are the ones that changed the protein. :func:`~vdjtools.lineage.spectrum_selection` bins
the sites by frequency and divides each class's count by **its own opportunity**: every callable
position opens three substitutions, ``n_synonymous`` of which are silent, so the position
contributes ``n_synonymous / 3`` silent and the rest replacement opportunity. That is the
per-site form of the Nei-Gojobori convention
(`doi:10.1093/oxfordjournals.molbev.a040410 <https://doi.org/10.1093/oxfordjournals.molbev.a040410>`_),
counted from the same germline codon the ``rs_class`` of a mutation is decided from, so the
numerator and the denominator cannot disagree about what a replacement is.

.. code-block:: python

   from vdjtools.lineage import clone_opportunities, site_spectrum, spectrum_selection

   sites = site_spectrum(df)
   spectrum_selection(sites, clone_opportunities(df), bins=5)

The denominator is on the same basis as the numerator: a distinct mutation is counted once
however many members carry it, so a position is counted once however many members cover it, and
``clone_opportunities`` carries ``n_callable`` beside it. The opportunity does not depend on the
bin, which is what makes one bin's ratio comparable with another's.

Three conventions decide the number and all three travel in the output rather than in this
page: ``pseudocount`` (0 by default, where a bin with no silent mutation gets a **null** ratio
rather than an infinity -- a refusal, not a borrowed value), ``opportunity_convention`` and
``frequency_column``, beside the ``root`` the sites were counted from.

.. warning::

   This is **not** a reproduction of any published analysis and is not named after one. The
   opportunity convention is a published method and is cited above; the bin count, the
   pseudocount and the root are the caller's. A mode named after a paper and not checked
   against that paper's own code would be a borrowed constant wearing the paper's name, and no
   third-party code or data is vendored here, so that check cannot be performed and the mode is
   not offered. For selection against a targeting model see
   :func:`~vdjtools.lineage.selection`; for selection as omega see :ref:`lineage-omega`.


.. _lineage-export:

Exporting a tree without turning it into a new claim
----------------------------------------------------

A drawing is the last place a silent inference can enter an analysis: by the time a tree is a
picture, nobody can check it against the data. The export path keeps the picture and the
tables it came from as one object.

.. code-block:: python

   from vdjtools.lineage import (membership, node_table, edge_table, node_annotations,
                                 to_graphviz, render, family_trees)

   trees = family_trees(df)
   node_table(trees); edge_table(trees); membership(trees, df)
   node_annotations(trees, df, columns=["tissue", "c_call"])

   dot, legend = to_graphviz(trees["C1"], view="topology", annotation=labels)
   render(dot, "C1.svg")

:func:`~vdjtools.lineage.membership` is one row per (node, observation), so collapsing
identical sequences onto one node stays reversible and the read, UMI and cell counts sum back
to the input exactly. **An inferred node gets a null weight, never a zero** — it is not a cell,
not a molecule and not a read, and a 0 would add into a total as though somebody had counted
it.

:func:`~vdjtools.lineage.node_annotations` is long form — one row per (node, column, value) —
because a node several observations collapsed onto can carry two values and a wide table would
have to pick one. A call that was **missing in the input stays a row with a null value**, so
"we looked and it was not called" is visible rather than inferred from a row's absence.
Inferred and germline nodes produce no rows at all: an ancestor has no isotype, and the
drawing will not colour one either, even if asked to.

Two views, and each says which it is
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~vdjtools.lineage.to_graphviz` writes its own caption into the graph, so the
declaration survives the image being pasted into a slide:

===============  =====================================================================
``view``         what the geometry means
===============  =====================================================================
``topology``     Edge length carries no information; substitutions are on the labels.
``phylogram``    One rank step = one substitution. The other axis is still layout.
===============  =====================================================================

It returns ``(dot, legend)``, and the legend is a frame listing only the shapes and colours
the drawing actually uses — a figure key that exists only in prose is the first thing lost
when the picture moves. Colours are ColorBrewer Set2, with its grey reserved for *unknown*
rather than spent on a value, so an unannotated node is a visible category.

.. note::

   **Nodes are unlabelled by default, and that default came from looking at the output.** A
   node id is a sequencing read name and a collapsed node is all of them joined; Graphviz
   sizes a circle to its text, so labelled nodes become the largest objects in a real figure
   and the topology disappears behind them. ``node_label="id"`` restores them for a small
   tree. The ids are in the node and membership tables, where they can be read.

   A phylogram is as tall as the family is deep: one real family with a 55-substitution branch
   renders 1,051 x 4,586 pt. That is correct. Use ``topology`` for a slide — scaling the long
   branch down to fit is the one thing neither view will do.

Shrinking a big tree, out loud
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~vdjtools.lineage.to_graphviz` **refuses** a tree larger than ``max_nodes`` instead of
drawing part of one. Cropping and letting the frame imply the rest is how a long branch
disappears. :func:`~vdjtools.lineage.collapse_subtrees` is the declared alternative: it folds
maximal clades of at least ``min_size`` nodes that are uniform in the label being looked at —
never across that label — and returns the reduced tree **and** a provenance frame naming every
node it folded. The complete tree stays in the node, edge and membership tables either way.

:func:`~vdjtools.lineage.render` shells out to Graphviz for SVG or PDF. If Graphviz is not
installed it raises and names what to install; it never writes nothing and warns, which is how
a stale figure ends up in a manuscript.

For the compartment side of a figure — sampled input, retained counts, and "not detected in
sampled blood" against "blood was not sampled" — see :ref:`lineage-occupancy`, which already
carries those as data.


.. _lineage-candidates:

Candidates for a mass spectrum, and what could tell them apart
---------------------------------------------------------------

`vdjaqp <https://github.com/antigenomics/vdjaqp>`_ links LC-MS/MS antibody peptides to
repertoire candidates, competing shared peptide observations across them. Its candidates are
independent sequences, and two facts about B cells make that the wrong unit in two different
directions. :func:`~vdjtools.lineage.candidates` emits a candidate table from a lineage result
in that software's own contract; it changes nothing on the scoring side, and the dependency
stays one-way.

**A clonal family is an identifiability class.** Tryptic peptides cover part of V, so two
members differing only outside the covered peptides cannot be told apart by the evidence,
however good the search is. Competing them divides one observation between hypotheses the data
cannot separate. :func:`~vdjtools.lineage.discriminating_residues` says which residues *could*
separate them:

.. code-block:: python

   from vdjtools.lineage import candidates, discriminating_residues, family_trees, read_lineage

   df = read_lineage("clones.tsv")
   trees = family_trees(df, method="nj")
   frame = candidates(trees, df)
   separating = discriminating_residues(frame)

**It answers in amino acids, and that is the whole point.** A synonymous nucleotide difference
separates nothing a mass spectrometer can see, so the nucleotide answer
(:func:`~vdjtools.lineage.discriminating_positions`) overstates what the evidence can resolve.
``X`` and ``*`` are absence of a call rather than a twenty-first state, so a residue where one
candidate is uncalled and the rest agree separates nobody.

Measured on 182 published IGH lineage families (983 sequences, 628 distinct observed
candidates, 123 families with two or more of them): **1,193 nucleotide positions separate
family members, and 565 amino-acid residues do** -- a factor of 2.11. Ninety-nine families are
separable in nucleotide and **ninety** in protein, so nine families (21 candidates) differ
only synonymously and are one identity class for any mass spectrum, however good the search
is. None of the 565 lies in the junction, because a family shares its junction by
construction; they sit in fwr1 (162), fwr3 (117), fwr4 (137), cdr1 (47), fwr2 (51) and
cdr2 (51).

**The secreted antibody need not be in the repertoire.** A plasma cell may be absent from the
sampled compartment, so the sequence explaining a spectrum can be an unobserved member of an
observed lineage. Every row carries ``candidate_source``:

======================  ================================================================
``candidate_source``    what it is
======================  ================================================================
``observed``            a sequence that was read
``family_consensus``    the per-position consensus of the family's observed sequences
``inferred_ancestor``   a reconstructed internal node; only ``method="nj"`` produces any
======================  ================================================================

An inferred ancestor is a hypothesis. Emitting it as a candidate is legitimate; crediting
peptide evidence to it as though it were observed is not, which is why the two are never
blended into one status and why ``include=("observed",)`` builds a search database containing
no hypotheses at all.

What the emitter refuses
~~~~~~~~~~~~~~~~~~~~~~~~

**No abundance.** Reads, UMIs and cells are not protein abundance, and no count of any kind
crosses into the candidate table — not even the number of records that collapsed onto a node,
which reads like a weight the moment it sits beside a scored candidate.
:func:`~vdjtools.lineage.membership` is where weights live, joinable on ``node_id``.

**No germline fill.** A reconstructed state parsimony could not decide translates to ``X``,
which the scorer's alphabet skips rather than guesses, and never to the germline's residue.
Such a candidate reports no ``nt_seq`` either: there is no coding sequence to report and none
is invented.

**No constant stub and no isotype on a hypothesis.** A candidate runs V through J and stops, so
no residue is ever labelled ``constant``; ``c_name`` is null for every candidate that is not an
observation, following the rule that an ancestral node carries a reconstructed sequence and no
isotype, no count and no cell.

**No silent skip.** A family whose alignment cannot support residue coordinates is refused **by
name** — an out-of-frame junction, an insertion relative to germline, a junction that is not at
the IMGT position, or a numbering that is not codon-aligned. A candidate missing from a search
database is a true antibody that cannot be identified, with nothing anywhere saying why.

.. warning::

   ``clone_id`` means two different things on the two sides of this boundary. In the emitted
   table it is the **candidate** identity, which the contract requires to be unique over the
   whole table; everywhere else in :mod:`vdjtools.lineage` it is the **family**. The family
   travels as ``lineage_family_id`` so nothing downstream has to parse an id to recover it.

The contract is an IMGT-gapped-alignment contract, and the emitter checks that rather than
assuming it: every observed row must satisfy ``sequence_alignment[309:309 + junction_length] ==
junction``, which is what makes the junction's residue coordinates derivable at all. Region
labels inside the junction come from the family's **own germline alignment** — a real base
there is V- or J-templated, a placeholder is the non-templated core — rather than from a
recombination model.


.. _lineage-coverage:

What this covers, and what it does not
--------------------------------------

The methods here are implemented from the published literature rather than ported from any
existing package, so the mapping onto the tools a reader may already know is worth stating
plainly. Established side tools were used as sanity checks only.

================================================  ==========================================
Published capability                              Here
================================================  ==========================================
Read annotation, alignment and germline assembly  ``arda`` (a dependency, not reimplemented)
Clonal partitioning by junction similarity        :func:`~vdjtools.lineage.clonal_families`
Choosing the partition threshold from the data    :func:`~vdjtools.lineage.auto_threshold`
Distance to nearest neighbour                     :func:`~vdjtools.lineage.distance_to_nearest`
One germline per clone                            :func:`~vdjtools.lineage.clone_germline`
Observed mutation counts and opportunities        :func:`~vdjtools.lineage.profile`
Expected replacement frequency                    :func:`~vdjtools.lineage.expected_replacement`
5-mer hypermutation targeting model               :func:`~vdjtools.lineage.fit_targeting`
Selection as a log-odds ratio against targeting   :func:`~vdjtools.lineage.selection`
Selection as omega, codon substitution model      :func:`~vdjtools.lineage.fit_codon_model`
Lineage trees and ancestral reconstruction        :func:`~vdjtools.lineage.family_trees`
Restriction to a known donor genotype             :func:`~vdjtools.lineage.restrict_genotype`
Individual genotype from the data                 :func:`~vdjtools.lineage.genotype_candidates`
Mutation spectra over a family                    :func:`~vdjtools.lineage.site_spectrum`
Replacement/silent rate per frequency bin         :func:`~vdjtools.lineage.spectrum_selection`
Compartment occupancy and persistence             :func:`~vdjtools.lineage.compartment_summary`
================================================  ==========================================

Three things published elsewhere are **deliberately absent**, and each refusal is the same one:

* **No null model is chosen for you.** :func:`~vdjtools.lineage.switch_count` counts parsimony
  switches and stops there; it is explicitly not a test against a permuted or randomised null.
  Which null is appropriate depends on the question, and building one in would make that choice
  invisible. The same applies to date-randomisation tests of measurable evolution.
* **No novel-allele discovery.** :func:`~vdjtools.lineage.genotype_candidates` finds positions an
  individual carries that the reference lacks, which is what the mutation denominator needs.
  Proposing a new allele for a germline database is annotation work and belongs to ``arda``.
* **No hypermutation simulator.** A targeting model fitted here can be sampled from by a caller,
  but no simulator ships, because a simulated panel validated against the model that generated it
  measures nothing.

And one thing is absent because it is not ours: nothing wraps a GPL binary. The codon likelihood
in :ref:`lineage-omega` is implemented here for that reason, and the package carries no
third-party code.


Command line
------------

.. code-block:: bash

   vdjtools lineage profile    airr.tsv --max-position 312 -o shm.tsv
   vdjtools lineage motifs     airr.tsv -o motifs.tsv
   vdjtools lineage targeting  reference.tsv -o mutability.tsv
   vdjtools lineage selection  airr.tsv --targeting mutability.tsv -o selection.tsv
   vdjtools lineage families   airr.tsv --distances -o distances.tsv
   vdjtools lineage families   airr.tsv --threshold auto -o families.tsv
   vdjtools lineage trees      clones.tsv --method nj --newick trees.nwk -o edges.tsv
   vdjtools lineage switches   clones.tsv --label tissue -o switches.tsv
   vdjtools lineage compartment clones.tsv --label tissue \
       --compartments blood,tumour -o occupancy.tsv
   vdjtools lineage persistence clones.tsv --label timepoint \
       --order d0,d14,d28 -o persistence.tsv
   vdjtools lineage spectrum   clones.tsv --bins 20 --per-clone -o spectrum.tsv
   vdjtools lineage spectrum   clones.tsv --selection pi.tsv --selection-bins 5 \
       --pseudocount 0 -o sites.tsv
   vdjtools lineage export     clones.tsv -o fig/ --annotate c_call --image fig/tree.svg
   vdjtools lineage candidates clones.tsv -o cand/ --method nj --include observed
   vdjtools lineage genotype   airr.tsv --subject subject_id --clone clone_id -o suspect.tsv

``families`` writes a compact partition by default; ``--full`` keeps every input column.
Progress and warnings go to stderr, so the tables pipe cleanly.
