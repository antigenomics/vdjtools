Metaclonotypes and motif logos
==============================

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

Members of one metaclonotype need not share a length, and a position weight matrix needs a column
index. :func:`seqtree.embed_in_frame` supplies one: a single contiguous gap block opening at frame
column ``c``, so columns before ``c`` are left-anchored on the V side and the rest right-anchored on
the J side. This is biologically the right shape -- CDR3 length variation is V/J trimming plus
N-addition, one contiguous event, not scattered indels.

**Which** ``c`` is not a convention to fix once. :func:`vdjtools.motif.pwm.frame_scan` sweeps the
whole admissible range and returns the summed-column-entropy curve, and the minimum is used.
Measured on synthetic metaclonotypes over lengths 12--16 with a two-residue motif that cannot arise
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
   0.23 and 0.22 for the unalignable ones); when it is low, split the metaclonotype by length.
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

   Members of a metaclonotype are edit-scope connected **by construction**, so they are not
   independent draws. Both the entropy correction and the per-letter binomial are therefore
   anti-conservative. ``q_value`` sets glyph emphasis; it is **not** an inferential claim about the
   motif. The inferential test at the metaclonotype level is :func:`~vdjtools.overlap.tcrnet.tcrnet`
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

``marimo edit examples/motif_atlas.py``
    The VDJdb motif atlas: build motifs from VDJdb's own clusters, validate against the shipped
    ``motif_pwms.txt``, and browse the gallery.
``marimo edit examples/motif_vaccination.py``
    Day 0 vs day 7/15 in yellow fever, TBE and influenza vaccinees, with the resulting
    metaclonotypes matched to VDJdb under each donor's own HLA.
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

.. automodule:: vdjtools.motif.plot
   :members:
   :undoc-members:
