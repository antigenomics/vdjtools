API reference
=============

Every public subpackage is documented below: the native model engine (``vdjtools.model``),
raw features/table PCA and corpus signatures (``vdjtools.signature``),
IO/schema (``vdjtools.io``), statistics (``vdjtools.stats``), junction features
(``vdjtools.features``), overlap/TCRnet (``vdjtools.overlap``), preprocessing
(``vdjtools.preprocess``), biomarker association (``vdjtools.biomarker``), repertoire dynamics (``vdjtools.dynamics``), single-cell interop
(``vdjtools.sc``), and the command-line interface (``vdjtools.cli``).

CPU budgets
-----------

.. autofunction:: vdjtools.cores.numerical_threads

Raw features and corpus signatures
----------------------------------

:doc:`features` covers unrotated feature tables and optional ``TablePCA``.
:doc:`signature` owns the complete ``vdjtools.signature`` API, including
``corpus``, ``layout`` and feature extraction; each symbol is documented once there.

vdjtools
--------

.. automodule:: vdjtools
   :members:
   :undoc-members:
   :show-inheritance:

Model engine (``vdjtools.model``)
---------------------------------

The native V(D)J recombination engine: a model is a directory of tidy ``polars`` marginal
tables plus a ``manifest.json`` declaring the recombination Bayes net. It supersedes OLGA
(generation probability, sampling) and IGoR (EM inference), adds tandem-D (D-D) support, and
exposes information-theoretic diagnostics.

Model container, schema and events
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vdjtools.model.model
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.schema
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.events
   :members:
   :undoc-members:
   :show-inheritance:

Import, germline reference and stitching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vdjtools.model.io
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.bundled
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.collapse
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.reference
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.stitch
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.viterbi
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.boundary
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.weighted
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.data
   :members:
   :undoc-members:
   :show-inheritance:

Generation probability, sampling and inference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vdjtools.model.pgen
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.native
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.generate
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.infer
   :members:
   :undoc-members:
   :show-inheritance:

Tandem-D (D-D) extension
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vdjtools.model.dd
   :members:
   :undoc-members:
   :show-inheritance:

Model diagnostics, checking and scoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Entropy, mutual information and model-vs-model comparison live in ``analyze``; the consistency
audit in ``check``; and everything that needs *sequences* — likelihood, BIC, Pgen distributions and
diversity estimates — in ``score``. See :doc:`model` for the workflow these fit into.

.. automodule:: vdjtools.model.analyze
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.check
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.model.score
   :members:
   :undoc-members:
   :show-inheritance:


Input/output and schema (``vdjtools.io``)
-----------------------------------------

The canonical clonotype frame (AIRR Rearrangement column names + polars dtypes) and every reader that emits it: native vdjtools tables, AIRR Rearrangement TSV, and Parquet, plus format auto-detection, metadata-driven batch loading, and hive-partitioned cohort scans.

``vdjtools.io.schema``
~~~~~~~~~~~~~~~~~~~~~~

Canonical clonotype schema and coercion helpers.

.. automodule:: vdjtools.io.schema
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.io.read``
~~~~~~~~~~~~~~~~~~~~

Single-file readers (native vdjtools, AIRR, Parquet).

.. automodule:: vdjtools.io.read
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.io.batch``
~~~~~~~~~~~~~~~~~~~~~

Format sniffing and metadata-driven batch / streaming reads.

.. automodule:: vdjtools.io.batch
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.io.cohort``
~~~~~~~~~~~~~~~~~~~~~~

Hive-partitioned Parquet cohort writer / lazy scanner.

.. automodule:: vdjtools.io.cohort
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.io.convert``
~~~~~~~~~~~~~~~~~~~~~~~~~

Converters for third-party repertoire formats (MiXcr, MiGec, Adaptive immunoSEQ,
IMGT/HighV-QUEST, Vidjil, RTCR) to the canonical clonotype frame.

.. automodule:: vdjtools.io.convert
   :members:
   :undoc-members:
   :show-inheritance:

Repertoire statistics (``vdjtools.stats``)
------------------------------------------

Diversity estimators (observed, Chao1/ChaoE, Shannon/Simpson, d50, Efron-Thisted), iNEXT Hill-number rarefaction/extrapolation, similarity-aware (functional) diversity, spectratype, and V/J/VJ segment usage.

``vdjtools.stats.diversity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Point-estimate diversity indices.

.. automodule:: vdjtools.stats.diversity
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.stats.functional``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Leinster-Cobbold similarity-aware diversity profile + Rao's quadratic entropy.

.. automodule:: vdjtools.stats.functional
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.stats.rarefaction``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rarefaction / extrapolation curves. ``subset_rarefaction_batch`` measures expected
matched-subset richness at whole-library integer read depths using the native
iNEXT engine. Population totals include unmatched reads; source clonotype rows
remain separate. It supports interpolation only and returns ``sample``, ``m``
and ``qD`` without uncertainty or subset-coverage estimates.

.. automodule:: vdjtools.stats.rarefaction
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.stats.inext``
~~~~~~~~~~~~~~~~~~~~~~~~

iNEXT-style Hill-number rarefaction and extrapolation.

.. automodule:: vdjtools.stats.inext
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.stats.spectratype``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Junction-length spectratype (nt / aa, weighted / unweighted).

.. automodule:: vdjtools.stats.spectratype
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.stats.usage``
~~~~~~~~~~~~~~~~~~~~~~~~

V / D / J / C / VJ segment-usage vectors and matrices.

.. automodule:: vdjtools.stats.usage
   :members:
   :undoc-members:
   :show-inheritance:

Junction features (``vdjtools.features``)
-----------------------------------------

Per-clonotype and sample-level junction sequence features: amino-acid physicochemical region profiles and k-mer summaries. These are the primitives; the signature's own feature groups are in :doc:`signature`.

.. note::

   Two conventions worth knowing before reading any signature column. **The ``mask``
   channels are a feature block, not diagnostics** -- which loci a donor resolved is
   biology, and dropping those columns before modelling loses real signal; ``qc`` is the
   block that describes the row rather than the donor. And **the blocks the rotation is
   fitted on are reachable in their own right** through ``named=`` on
   :func:`~vdjtools.signature.vsig`, carrying their declared transform rather than a
   natural scale. :func:`~vdjtools.signature.layout.channel_table` lists every feature
   with its ``kind`` and its transform; :doc:`channels` explains both conventions.

``vdjtools.features.physchem``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Physicochemical junction-region profiles (Kidera factors, charge, hydropathy, ...).

.. automodule:: vdjtools.features.physchem
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.features.kmer``
~~~~~~~~~~~~~~~~~~~~~~~~~~

k-mer and V+k-mer occurrence summaries.

.. automodule:: vdjtools.features.kmer
   :members:
   :undoc-members:
   :show-inheritance:

Repertoire overlap and TCRnet (``vdjtools.overlap``)
----------------------------------------------------

Sample overlap and TCRnet built on seqtree, including sequence-similarity-aware (TINA / Leinster-Cobbold) overlap, pairwise-distance matrices, clustering / MDS, and tracking.

``vdjtools.overlap.metrics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exact-match overlap metrics (F, D, Jaccard, Morisita-Horn, ...).

.. automodule:: vdjtools.overlap.metrics
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.similarity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sequence-similarity-weighted (TINA / Leinster-Cobbold) overlap.

.. automodule:: vdjtools.overlap.similarity
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.fuzzy``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Fuzzy (mismatch-tolerant) overlap via seqtree.

.. automodule:: vdjtools.overlap.fuzzy
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.tcrnet``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

TCRnet neighbourhood-enrichment degree statistics.

.. automodule:: vdjtools.overlap.tcrnet
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.alice``
~~~~~~~~~~~~~~~~~~~~~~~~~~

The same neighbourhood-enrichment test against a V(D)J *generation model* (Pgen null) rather than a control repertoire — the complement of ``tcrnet``.

.. automodule:: vdjtools.overlap.alice
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.cluster``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pairwise-distance matrices, clustering and MDS.

.. automodule:: vdjtools.overlap.cluster
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.overlap.track``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Clonotype tracking across a sample series.

.. automodule:: vdjtools.overlap.track
   :members:
   :undoc-members:
   :show-inheritance:

Preprocessing (``vdjtools.preprocess``)
---------------------------------------

Sample preprocessing and operations: downsampling, frequency error-correction, decontamination, segment/frequency/functional filters, VJ-usage batch-effect correction, and pooling / joining.

``vdjtools.preprocess.downsample``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read / unique / frequency downsampling (numpy multinomial).

.. automodule:: vdjtools.preprocess.downsample
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.filter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Segment, frequency and functional (coding) filters.

.. automodule:: vdjtools.preprocess.filter
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.correct``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Frequency-based sequencing-error correction.

.. automodule:: vdjtools.preprocess.correct
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.decontaminate``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cross-sample contamination removal.

.. automodule:: vdjtools.preprocess.decontaminate
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.pool``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pool samples into a joint clonotype table.

.. automodule:: vdjtools.preprocess.pool
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.join``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Join samples on shared clonotypes.

.. automodule:: vdjtools.preprocess.join
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.preprocess.batch``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

VJ-usage batch-effect correction.

.. automodule:: vdjtools.preprocess.batch
   :members:
   :undoc-members:
   :show-inheritance:

Repertoire dynamics (``vdjtools.dynamics``)
-------------------------------------------

Longitudinal **within-donor** clonotype testing across timepoints. Three complementary tools: a per-clonotype paired test (`Ayestaran Basagoitia, PhD thesis, 2024 <https://doi.org/10.17863/CAM.118268>`_) with per-pair effective sample size, deterministic downscale, two-tailed Fisher, and a five-way classification (emergent / expanded / persistent / contracted / vanishing); the same test on 1-Hamming / 1-Levenshtein CDR3 metaclonotype groups; and the VDJtrack size-bucket recapture model with an edgeR NB-exact caller (Pavlova, Zvyagin & Shugay 2024). The sibling of ``vdjtools.biomarker`` — that tests incidence across *subjects*, this tests frequency across *timepoints*.

``vdjtools.dynamics.paired``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-pair ``N_eff`` estimation and the paired clonotype test.

.. automodule:: vdjtools.dynamics.paired
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.dynamics.groups``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Metaclonotype (1-Hamming / 1-Levenshtein CDR3 ball) grouping before the paired test.

.. automodule:: vdjtools.dynamics.groups
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.dynamics.capture``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The VDJtrack recapture model: size buckets, Poisson capture, Beta credible intervals, log-linear group test.

.. automodule:: vdjtools.dynamics.capture
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.dynamics.expansion``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The edgeR-style negative-binomial exact expansion caller (TMM + qCML + beta-binomial exact test).

.. automodule:: vdjtools.dynamics.expansion
   :members:
   :undoc-members:
   :show-inheritance:

Biomarker association (``vdjtools.biomarker``)
----------------------------------------------

Incidence-based clonotype-association testing across a cohort of repertoires (Emerson 2017, Howie 2015, De Witt 2018, Vlasova 2026): feature-vs-condition association (Fisher / χ² / Bayesian / permutation; binary, category, or Cochran–Mantel–Haenszel stratified conditions) and feature-vs-feature co-occurrence (α-β pairing, same-chain co-specificity), with exact or 1-mismatch matching and metaclonotype grouping.

``vdjtools.biomarker.association``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

General incidence association and candidate selection.

.. automodule:: vdjtools.biomarker.association
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.biomarker.cooccurrence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Feature-vs-feature co-occurrence (in-silico α-β pairing, same-chain co-specificity).

.. automodule:: vdjtools.biomarker.cooccurrence
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.biomarker.condition``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Phenotype-design builders (binary, categorical, HLA alleles, zygosity, CMH strata).

.. automodule:: vdjtools.biomarker.condition
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.biomarker.stats``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vectorised 2×2 test kernels (Fisher, χ², Bayesian, CMH, permutation, FDR).

.. automodule:: vdjtools.biomarker.stats
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.biomarker.fisher``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fisher-exact incidence association (V/J-match, exact / 1mm) — the Emerson-2017 shortcut.

.. automodule:: vdjtools.biomarker.fisher
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.biomarker.metaclonotype``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Metaclonotype grouping (fuzzy CDR3 + V/J).

.. automodule:: vdjtools.biomarker.metaclonotype
   :members:
   :undoc-members:
   :show-inheritance:

Single-cell interop (``vdjtools.sc``)
-------------------------------------

Single-cell AIRR Cell / 10x paired-chain interop: contig ingestion, chain resolution and pairing, doublet / mispairing QC, cluster evaluation, and bridges to scirpy, dandelion and scRepertoire. See :doc:`singlecell` for the narrative guide.

``vdjtools.lineage.mutations``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-position SHM profile: mutations, callable opportunities, R/S classification, 5-mer context.

.. automodule:: vdjtools.lineage.mutations
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.targeting``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

5-mer mutability and substitution models, and hotspot/coldspot motif enrichment.

.. automodule:: vdjtools.lineage.targeting
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.selection``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Selection strength as log odds of replacement against the targeting expectation.

.. automodule:: vdjtools.lineage.selection
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.families``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Clonal family inference by bucket-and-threshold single linkage.

.. automodule:: vdjtools.lineage.families
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: vdjtools.lineage.likelihood
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.read``
~~~~~~~~~~~~~~~~~~~~~~~~~

Lossless ingest and the germline-genotype gate.

.. automodule:: vdjtools.lineage.read
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.trees``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Germline-rooted trees, parsimony ancestral reconstruction, switch counting, Newick and DOT.

.. automodule:: vdjtools.lineage.trees
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.export``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Membership, node and edge tables, declared clade collapse, Graphviz DOT and vector rendering.

.. automodule:: vdjtools.lineage.export
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.aqp``
~~~~~~~~~~~~~~~~~~~~~~~~

Antibody candidates for proteomic identification, and the residues that separate them.

.. automodule:: vdjtools.lineage.aqp
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.codon``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Selection as omega (dN/dS) under a maximum-likelihood codon substitution model.

.. automodule:: vdjtools.lineage.codon
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.spectrum``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Family-resolved site frequency spectra, branch-event counts and frequency binning.

.. automodule:: vdjtools.lineage.spectrum
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.compartment``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compartment occupancy with explicit sampling availability, position in the tree, and
persistence across ordered samples.

.. automodule:: vdjtools.lineage.compartment
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.lineage.schema``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Column contract, status and mask vocabularies, and the run manifest.

.. automodule:: vdjtools.lineage.schema
   :members:
   :undoc-members:
   :show-inheritance:


``vdjtools.sc.read``
~~~~~~~~~~~~~~~~~~~~

10x / AIRR-Cell / arda ingestion and AIRR Data File export.

.. automodule:: vdjtools.sc.read
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.airr``
~~~~~~~~~~~~~~~~~~~~

The AIRR Rearrangement interchange layer every downstream bridge is built on, plus the scRepertoire export.

.. automodule:: vdjtools.sc.airr
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.dandelion``
~~~~~~~~~~~~~~~~~~~~~~~~~

dandelion bridge, including a dandelion-free ``.h5ddl`` reader.

.. automodule:: vdjtools.sc.dandelion
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.pair``
~~~~~~~~~~~~~~~~~~~~

Chain resolution, alpha/beta pairing and mispairing flags.

.. automodule:: vdjtools.sc.pair
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.pgen``
~~~~~~~~~~~~~~~~~~~~~

Paired-chain generation probability (``Pgen(α)·Pgen(β)``) via the native model.

.. automodule:: vdjtools.sc.pgen
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.cluster_eval``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Clustering-quality evaluation against antigen labels.

.. automodule:: vdjtools.sc.cluster_eval
   :members:
   :undoc-members:
   :show-inheritance:

``vdjtools.sc.anndata``
~~~~~~~~~~~~~~~~~~~~~~~

scverse bridge: the scirpy-native ``obsm["airr"]`` round-trip, the flat paired-receptor AnnData, and ``push_obs`` for augmenting an existing container.

.. automodule:: vdjtools.sc.anndata
   :members:
   :undoc-members:
   :show-inheritance:

Command-line interface (``vdjtools.cli``)
-----------------------------------------

The unified ``vdjtools`` typer CLI (pgen, generate, diversity, spectratype, segment-usage, overlap, models).

``vdjtools.cli``
~~~~~~~~~~~~~~~~

The ``vdjtools`` command-line application.

.. automodule:: vdjtools.cli
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: signature, corpus

.. note::

   ``signature`` and ``corpus`` are excluded above on purpose. Their help text is written for the
   terminal — worked examples in indented blocks, which are not valid reStructuredText — and it is
   the primary documentation for those two commands. Read it with ``vdjtools signature --help`` /
   ``vdjtools corpus --help``, or see :doc:`cli` and :doc:`signature`.


Kept AIRR identifier columns
----------------------------

``io.read(..., keep=("sequence_id", "clonotype_id"))`` preserves identifier strings,
including leading zeros. When AIRR rows collapse into a clonotype, identifiers take
the first non-null representative value; numeric measurements such as ``v_identity``
continue to use their established mean aggregation.
