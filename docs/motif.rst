Paratope motifs and motif logos
===============================

A repertoire responding to an antigen does not produce one clonotype, it produces a **family** of
them: convergent recombination and clonal selection together yield many junctions that differ by a
residue or two, use the same V and J, and bind the same epitope. :mod:`vdjtools.motif` finds those
families and describes each one as a position weight matrix.

The description is the point. A plain sequence logo of such a family is dominated by germline --
``CASS`` at the V end, ``YEQYF`` at the J end -- and the antigen-driven residues in the middle are
invisible next to them. Reading the observed column distribution against a **V/J/length-matched
background** collapses the germline and leaves the motif.

.. code-block:: python

   import vdjtools.motif as M
   from vdjtools.io import read

   sample = read("donor_day15.airr.tsv.gz")
   members, summary = M.discover(sample, preset="indel")     # TCRnet -> graph -> communities

   frame = M.motif_frame(members)                            # embed into a common column frame
   pwm   = M.motif_pwm(frame, background="control", locus="TRB")
   logo  = M.motif_logo(pwm)                                 # heights, JSD, per-letter q-values
   fig, _ = M.plot_motif_gallery(logo, M.motif_scores(logo), summary=summary)

Or from the command line::

   vdjtools motif presets
   vdjtools motif discover donor_day15.airr.tsv.gz --preset indel -o day15
   vdjtools motif logo day15.members.tsv --background control --locus TRB -o day15.pdf

Discovery
---------

Three stages, wrapped by :func:`~vdjtools.motif.pipeline.discover`.

**1. The TCRnet prefilter.** :func:`vdjtools.overlap.tcrnet.tcrnet` asks, for each clonotype,
whether it has more close neighbours *in this sample* than a matched background would give. Without
this the similarity graph of a 1e5--1e6 clonotype repertoire is enormous and mostly noise: ordinary
convergent recombination makes near-neighbours common, and single-linkage then chains unrelated
families into one giant component.

.. note::

   ``tcrnet`` gained a ``grouping=`` argument in 3.8 and its default changed from ungrouped to
   ``"vj"``. ``E = (N/M)*n_control`` scales the control degree by the ratio of index sizes, so both
   sides must be restricted to the same clonotype group. Under a substitution-only scope the correct
   scale is ``N_L/M_L``, and that ratio moves 2.2-fold between junction length 11 and 18. Pass
   ``grouping="none"`` to reproduce pre-3.8 numbers.

**2. The graph.** :func:`vdjtools.motif.graph.edges` joins survivors that share V and J and lie
within the edit scope, delegating the search to ``vdjmatch``/``seqtree``. Measured over 149,224 real
Hamming-1 edges, neighbours are 23.5x enriched for sharing the same (V, J), so requiring the match
discards little and buys a lot.

**3. Communities.** :func:`vdjtools.motif.cluster.communities` labels the graph -- connected
components by default. Leiden and Louvain are available via ``pip install 'vdjtools[cluster]'`` and
matter only on a graph with a giant component, which the prefilter removes.

Presets
~~~~~~~

``grouping`` must describe the same neighbourhood the edges do, or the expected degree is calibrated
against a different ball than the one being clustered. The presets keep the two coupled:

.. list-table::
   :header-rows: 1

   * - preset
     - rank
     - scope
     - what it is for
   * - ``strict``
     - recommended
     - ``1,0,0,1``
     - Fixed V, J and length. Recovering a known public motif; comparing against VDJdb's own
       clusters, which are built this way.
   * - ``indel`` (default)
     - recommended
     - ``1,1,1,1``
     - Same V and J, lengths may differ by one. De-novo discovery in a real repertoire.
   * - ``wide``
     - specific
     - ``2,0,0,2``
     - Diverse families, or small epitope-specific sets where one substitution leaves singletons.
       Needs the ``[cluster]`` extra.
   * - ``legacy_vdjdb``
     - avoid
     - ``1,0,0,1``
     - The algorithm behind VDJdb's shipped ``motif_pwms.txt``, for comparison only: no V/J
       constraint and an uncorrected p-value.

The column frame
----------------

Members of one paratope motif need not share a length, and a position weight matrix needs a column
index. :func:`seqtree.embed_in_frame` supplies one: a single contiguous gap block opening at frame
column ``c``, so columns before ``c`` are left-anchored on the V side and the rest right-anchored on
the J side. This is biologically the right shape -- CDR3 length variation is V/J trimming plus
N-addition, one contiguous event, not scattered indels.

**Which** ``c`` is not a convention to fix once. :func:`vdjtools.motif.pwm.frame_scan` sweeps the
whole admissible range and returns the summed-column-entropy curve, and the minimum is used.
Measured on synthetic paratope motifs over lengths 12--16 with a two-residue motif that cannot arise
by chance:

.. list-table::
   :header-rows: 1

   * - motif placement
     - argmin ``c``
     - members with the motif in one column
   * - V-anchored at offset 5
     - 7
     - **100%** at ``c*``; only **20%** at a fixed ``c = 3`` or ``4``
   * - J-anchored, 6 from the end
     - 5
     - 100% at ``c*``; also 100% at ``c = 3`` or ``4``
   * - offset varies per member
     - 6
     - 30.7% at best -- no single-block frame aligns it

So "open the block after residue 3--4", "before the last 3--4" and "pad the middle" are each one
point of this curve, and fixing one in advance is what smears a V-anchored motif. Sweeping recovers
it, because the minimum lands *after* the motif -- the same statement as "the motif folds left".

.. warning::

   The third row is a genuine limit, not a tuning failure. A motif at a member-varying offset
   carries no column-frame information at all, and a better ``c`` cannot help.
   :func:`~vdjtools.motif.pwm.frame_depth` reports it (0.47 and 0.35 for the anchored cases against
   0.23 and 0.22 for the unalignable ones); when it is low, split the paratope motif by length.
   Representing such a family properly needs a profile HMM or a gapped-k-mer object, which belongs
   in ``seqtree``/``vdjmatch``, not here.

The background
--------------

``background=`` is **required and has no default**, because the three sources answer different
questions:

``"control"``
    A healthy repertoire matched on V, J and length. The general-purpose null.
``"model"``
    Sequences generated from the bundled recombination model -- an exact Pgen null. It over-flags,
    because real repertoires are pervasively convergent in ways recombination alone does not predict.
``"parent"``
    The donor's own repertoire. The differential null, and the one that makes a day-0 vs day-15 or
    a B27+ vs B27- contrast readable.

The background is a **mixture over the members' own (V, J, L) strata**, not a lookup on the
plurality V and J. This matters more than it sounds. VDJdb's own ``H.B.GILGFVFTL.1`` spans 16 J
calls with the plurality (TRBJ2-7) at only 30.4%; scoring it against a pure TRBJ2-7 background puts
**5.171 bits** of apparent selection on the J-templated columns -- a ``T`` at position 9, which is
simply the germline ``TQY`` of TRBJ2-3, the second-commonest J in the cluster. Mixing over the
members' own strata drops that to **0.142 bits**, a 36-fold reduction.

The same mixture makes gap columns exactly neutral: gap-ness depends only on length and the strata
partition the members, so ``q[j,gap] == f[j,gap]`` identically (measured 1.1e-16) and a gap column
can never come out enriched.

Sparse cells back off along a shrinkage ladder ``(V,J,L) -> (V,L)|(J,L) -> (L) -> interior
composition`` with strength ``kappa`` (default 1.0), rather than flipping a switch between the exact
cell and the marginal one. The ladder terminates in a composition that is never zero, which is what
bounds the enrichment height.

Heights, scores and significance
--------------------------------

.. code-block:: text

   IC[j]      = clip(log2(20) - H(f_res[j]) - e[j], 0, log2(20))     e = Miller-Madow, observed support
   h_ic[j,a]  = (1 - gap[j]) * f_res[j,a] * IC[j]
   f_hat[j,a] = (n_eff * f_res[j,a] + alpha * q_res[j,a]) / (n_eff + alpha)          alpha = 20
   h_sel[j,a] = (1 - gap[j]) * f_hat[j,a] * log2(f_hat[j,a] / q_res[j,a])            signed
   JSD[j]     = H(m) - (H(f_res) + H(q_res))/2,  m = (f_res + q_res)/2                in [0, 1]

Three choices worth stating:

- **Miller-Madow on the observed support, not Schneider.** Classic ``(K-1)/(2 ln2 n)`` with ``K=20``
  removes 2.741 of 4.322 bits from *every* column at ``n = 5`` -- including a perfectly conserved
  one -- which erases the panel at exactly the size VDJdb releases clusters. ``ic`` is null below
  ``n_eff = 5`` -- VDJdb's own release threshold -- because the observed-support form
  under-corrects there and one member must not draw a full-height column.
- **The foreground is shrunk toward the background before the log-ratio.** At ``n_eff = 9`` a single
  observed residue against ``q = 0.002`` falls from 0.644 bits to 0.149. Without this, and with the
  ``1e-6`` background floor the reference implementation used, one sequence could draw 19.93 bits --
  4.6x the entire information scale.
- **JSD is computed on the raw frequencies**, never the shrunk ones: ``f_hat`` shrinks toward ``q``
  by ``alpha/(n_eff+alpha)``, so large clusters shrink less and would score higher for that reason
  alone.

.. warning::

   Members of a paratope motif are edit-scope connected **by construction**, so they are not
   independent draws. Both the entropy correction and the per-letter binomial are therefore
   anti-conservative. ``q_value`` sets glyph emphasis; it is **not** an inferential claim about the
   motif. The inferential test at the paratope motif level is :func:`~vdjtools.overlap.tcrnet.tcrnet`
   or :func:`~vdjtools.overlap.alice.alice`.

Reading a panel
---------------

Top to bottom: the information-content logo on a fixed ``(0, log2 20)`` axis; the germline-source
lane (V-templated / N or D / J-templated); the column JSD on an absolute 0--1 scale; and the signed
selection logo, with depleted residues drawn **inverted below the axis**.

The lanes are what make a flat selection column readable. Without them, "nothing here" and
"germline, correctly cancelled" look identical. Masking complements background subtraction rather
than replacing it: subtraction removes germline quantitatively, while the lane explains *why* a
column is flat and marks the columns where a conserved residue cannot be templated at all.

Galleries share one symmetric selection axis across every card. This is not cosmetic -- autoscaled
panels make a 0.1-bit motif and a 3-bit motif look identical.

Seeing the graph
----------------

:func:`~vdjtools.motif.plot.plot_graph` draws the similarity graph the motifs were cut out of, with
every community **outlined**. The outline is the whole point: node colour alone cannot show where
one family stops and the next begins when two sit next to each other, and a legend with forty
entries is not readable, so each community gets a padded, splined hull labelled in place.

.. code-block:: python

   from vdjtools.motif import communities, edges, plot_graph

   e = edges(cores, scope="1,1,1,1", match_v=True, match_j=True)
   labels = communities(e, cores.height, method="components")
   fig, pos = plot_graph(e, labels, names=consensus_by_label,
                         highlight=cores["junction_aa"].is_in(reference).to_numpy())

Layout is Fruchterman-Reingold **per connected component**, then shelf-packed by size. Laying the
whole graph out at once is the obvious thing and it is wrong here -- a paratope-motif graph is
thousands of small components, and global repulsion with nothing to pull them back blows them to
the edges of the canvas and squashes every component to a dot. Component-wise layout also keeps
shape legible: a star, a chain and a clique are three different biological stories.

``highlight`` rings named clonotypes -- tetramer-sorted TCRs, VDJdb records -- inside their family,
which is how you check that a reference sequence landed where you think it did. ``pos`` is returned
so the same layout can be redrawn coloured a second way (by donor, by timepoint, by q-value).

Nothing here is tied to the edit-scope graph: :func:`~vdjtools.motif.plot.plot_graph` and
:func:`~vdjtools.motif.cluster.communities` take any frame of ``a_idx``/``b_idx`` pairs, so a
Smith-Waterman graph thresholded on alignment score works the same way -- ``edges`` already carries
``score`` from ``vdjmatch``, and ``seqtree.pairwise`` will give you a full matrix if you want to
threshold it yourself.

The tree of motifs
------------------

:func:`~vdjtools.motif.plot.plot_motif_tree` puts a dendrogram of motifs on the left and each
motif's logo on its own leaf. Related motifs sit together and the logo says what makes each
different from its neighbour.

.. code-block:: python

   fig, order = plot_motif_tree(logo, scores, summary=summary, labels="v_len")

Leaves can be labelled by ``"v_len"``, ``"v"``, ``"vj"``, ``"motif_id"`` or ``"consensus"``.
The distance (:func:`~vdjtools.motif.plot.motif_distance`) is consensus edit distance plus a
penalty for a V or J disagreement -- not a column-wise PWM comparison, because motifs have
different frames and different widths and there is no shared coordinate to compare columns in.

That choice has a consequence worth stating: **a length difference costs distance.** For many
epitopes the junction length *is* part of the motif, and two families that differ only in length
must not be drawn as the same thing. Sibling leaves of different width are exactly that case.

Different lengths in one logo
-----------------------------

Within a single motif, unequal-length members share one frame with a contiguous gap block, and
every letter height in a partially-occupied column is already scaled by the fraction of members
that reach it. The renderer shades those columns with opacity set by the gap fraction, so a
variable-length motif reads as what it is: a conserved core with a variable middle.

The ankylosing-spondylitis TRBV9 family is the reference case -- the canonical
``CASSVGLYSTDTQYF`` sits with length-14 relatives in one motif, and the shaded column marks where
they differ. Turn it off with ``plot_logo(..., gap_shading=False)``.

Is the annotation enriched?
---------------------------

Counting matches to VDJdb is not a result. Public, high-generation-probability junctions match
VDJdb whatever the donor, and the epitopes with the most records collect the most matches for that
reason alone. :mod:`vdjtools.motif.enrich` supplies the test that has to come before any claim.

.. code-block:: python

   from vdjtools.motif import annotate, epitope_enrichment, hla_enrichment, load_control
   import vdjmatch.db as vdb

   db  = vdb.load(asset="slim", species="HomoSapiens", gene="TRB")
   ctl = load_control(species="human", locus="TRB")

   hits    = annotate(members, db, scope="0,0,0,0")     # the discovered motifs' members
   control = annotate(ctl, db, scope="0,0,0,0")         # the SAME database, scope and filters
   epitope_enrichment(hits, control, db=db)

Or ``vdjtools motif annotate sample.tsv --hla 'A*02:01,B*07:02' -o enrichment.tsv``.

**The null is a control repertoire, not the database composition.** The obvious null --
``expected = (records for this epitope / all records) * matches`` -- is wrong, and ``vdjdb-web``
rejected it deliberately: reachability and record count are different things. ``YLEPGPVTA`` holds
11 records and is reached by far more of a random repertoire than ``EPLPQGQLTAY`` with 39, because
its motif sits where V(D)J recombination puts mass. So the null is measured: run the identical
search against a control repertoire and compare compositions **among matched clonotypes** on both
sides, which makes the comparison free of sequencing depth.

The test is the Beta-Binomial upper tail with the control's own counts as the prior (Jeffreys
pseudocount 0.5)::

    alpha = control_hit + 0.5
    beta  = max(0, control_matched - control_hit) + 0.5
    p     = P(X >= n_hit),   X ~ BetaBinomial(n_matched, alpha, beta)

Beta-Binomial rather than Binomial because the control proportion is itself estimated from a finite
control: an epitope the control hit twice must not certify a sample that hit it three times. As the
control grows the two coincide, and ``test="binomial"`` gives that limit for comparison. The effect
size is a Haldane-corrected log2 odds ratio with a Woolf interval; ``q_value`` is Benjamini-Hochberg
over the tested epitopes.

Two refinements, both of which matter:

**Restrict VDJdb to its own motif clusters.** Pass
:func:`~vdjtools.motif.vdjdb.load_cluster_members` as the database (``--motifs-only`` on the CLI)
and both sides are compared over sequences VDJdb itself considers part of a motif, rather than over
every one-off record. Measured on yellow-fever day-15 motifs: against all records LLWNGPMAV scores
10/38 vs 479/10,743 in the control, ``log2 OR = +2.98``, ``q = 8.0e-5``, first of 12 epitopes tested
and the only significant one. Against the motif clusters it is 10/11 vs 192/2,740,
``log2 OR = +6.53``, ``q = 7.3e-11``, with 2 epitopes left to test. Filtering to motifs sharpens the
signal and removes the noise.

**Count families, not clonotypes.** Members of a convergent family are neighbours *by
construction*, so they are not independent draws and any count built on them is anti-conservative.
:func:`~vdjtools.motif.enrich.collapse_families` adds a ``family_id``; apply it to **both** hit
lists with identical settings and pass ``unit="family_id"``. On the same yellow-fever data that is
the conservative read -- 2 of 3 matched families, ``q = 0.030`` -- and it is still positive.

HLA restriction
~~~~~~~~~~~~~~~

``annotate(..., hla="A*02:01,B*07:02")`` restricts the database to epitopes the donor could
present, matching on two-field prefixes in either direction and OR-ing across ``mhc_a`` and
``mhc_b`` (a class-I ``mhc_b`` of ``B2M`` never matches, so it cannot fake agreement). Pass the
identical value when annotating the control -- a null measured under different restrictions is
silently wrong.

:func:`~vdjtools.motif.enrich.hla_enrichment` gives the single 2x2 read-out: of the units that
matched anything, what fraction landed on donor-presentable epitopes, sample versus control.

Before running it, check that the database can answer the question. VDJdb holds **zero TBEV
records**, so no amount of statistics will name a tick-borne-encephalitis vaccine response through
it -- and a donor whose HLA is unrepresented is the same problem one level down. The influenza
cohort's single donor is typed A\*03:02 / A\*31:01 / B\*18:01, and **none** of its matched
clonotypes land on an epitope it could present (against 0.1% for the control repertoire). What the
test does say about that donor is the right thing: ``GILGFVFTL``, VDJdb's best-covered influenza
epitope and HLA-A\*02:01-restricted, comes out **depleted**, log2 OR -0.90 at day 5 and -1.23 at
day 12. Where the database is blind, the deliverable is the motifs themselves -- discovery,
depth-matched against the donor's own day 0, with a day0-versus-day0 replicate as the negative
control (TBE donors IZ and NF: 12 families against 1 and 10 against 2).

The test discriminates, which is the property that makes it worth running. On yellow-fever day-15
paratope motifs the LLWNGPMAV response comes out at ``q = 7.3e-11``. On the same donors' baseline
-- ten TBE-cohort day-0 repertoires, no expansion to find -- it returns nothing: median
sample-versus-control log2 odds ratio +0.003 over whole repertoires and -0.42 over their day-0
motifs, with 0 of 10 donors significant.

.. warning::

   The raw HLA agreement **rate** is not a result and never was. It is set by VDJdb's own
   composition -- HLA-A\*02 epitopes dominate it -- so a high rate says nothing on its own, and a
   VDJdb hit on a public junction is evidence the sequence is public, not that this donor responds
   to that epitope. Always read the rate against the control, and prefer to ask the question of an
   enriched, expanded set rather than of a whole resting repertoire.

VDJdb interoperability
----------------------

:mod:`vdjtools.motif.vdjdb` reads VDJdb's shipped ``motif_pwms.txt`` and ``cluster_members.txt`` and
writes the five columns ``vdjdb-web`` renders, so a motif computed here can be compared against the
published one.

.. note::

   VDJdb's ``I.norm`` is a **cross-entropy**, not a divergence: ``H(f,q) = H(f) + D_KL(f||q)`` and
   the observed-entropy term is never subtracted, so it scores high whenever the observed letters
   are merely *rare* in the background, even for a flat foreground. The divergence is recoverable
   exactly as ``D_KL [bits] = log2(20)*(2*I.norm + I - 1)``, and
   :func:`~vdjtools.motif.vdjdb.to_vdjdb_pwm` inverts it, so shipping the corrected quantity costs
   no interop.

   Two loader traps: ``freq`` does **not** sum to 1 per column (the generator inner-joins onto its
   background pool, dropping zero-background cells from 9.68% of columns -- do not renormalise, they
   are the maximally enriched letters), and ``v.end``/``j.start`` are **amino-acid** positions in
   ``cluster_members.txt`` but **nucleotide** in the control repertoires.

Notebooks
---------

``marimo edit examples/motif_gallery.py``
    The similarity graph with communities outlined, the motif tree with a logo on every leaf, and
    how junctions of different lengths share one column frame. Start here.
``marimo edit examples/motif_atlas.py``
    The VDJdb motif atlas: build motifs from VDJdb's own clusters, validate against the shipped
    ``motif_pwms.txt``, and browse the gallery.
``marimo edit examples/motif_vaccination.py``
    Day 0 vs day 7/15 in yellow fever, TBE and influenza vaccinees, with the resulting
    paratope motifs matched to VDJdb under each donor's own HLA.
``marimo edit examples/ankspond_motif.py``
    The ankylosing-spondylitis TRBV9 motif, in the only interpretable (B27-matched) contrast.

API
---

.. automodule:: vdjtools.motif
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.graph
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.cluster
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.presets
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.pipeline
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.pwm
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.vdjdb
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.enrich
   :members:
   :undoc-members:

.. automodule:: vdjtools.motif.plot
   :members:
   :undoc-members:
