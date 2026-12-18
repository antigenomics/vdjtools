vdjtools
========

.. rst-class:: lead

   Immune-repertoire analysis for T- and B-cell receptor sequencing: read any format, measure
   diversity and overlap, correct batch effects, score generation probability against a native
   V(D)J model, and reduce a whole repertoire to one comparable feature vector.

vdjtools is a Python library and a command-line tool. It reads the output of every common
repertoire pipeline into one canonical `AIRR <https://docs.airr-community.org/>`_ table, and
every analysis takes that table and returns another, so results feed into the next step
without a format converter.

.. grid:: 1 2 2 2
   :gutter: 3
   :margin: 4 4 0 0

   .. grid-item-card:: Get started
      :link: getting-started
      :link-type: doc

      Install, load a real sample, and get your first diversity and overlap numbers. Start here if
      you have not used vdjtools before.

   .. grid-item-card:: Guides
      :link: usage
      :link-type: doc

      Guides by task: loading data, pre-processing, diversity, overlap, dynamics, biomarkers,
      single cell, and the recombination model workshop.

   .. grid-item-card:: Raw features and PCA
      :link: features
      :link-type: doc

      Export diversity, isotype and usage features, then fit or reuse a sample rotation.

   .. grid-item-card:: Command reference
      :link: cli
      :link-type: doc

      Every command and every flag, with the defaults. No Python needed.

   .. grid-item-card:: Python API
      :link: api
      :link-type: doc

      Every module, class and function, with signatures and types.

   .. grid-item-card:: Worked examples
      :link: notebooks
      :link-type: doc

      Fifteen runnable notebooks, several reproducing a published result --- repertoire ageing,
      CMV and HLA association, vaccination time courses, single-cell pairing.

   .. grid-item-card:: Glossary
      :link: glossary
      :link-type: doc

      Every term this documentation uses, and which convention vdjtools follows where the field
      disagrees --- junction against CDR3, productive against functional.

Install
-------

.. code-block:: bash

   pip install vdjtools

That is the whole installation. Wheels are prebuilt for CPython 3.10-3.13 on Linux, macOS
(Apple Silicon) and Windows, with the native C++ extension included; a source install compiles it.

Core repertoire analytics and the model engine work from that one command.
Single-cell bridges and interactive examples use the extras below. The two engines vdjtools
delegates to are base dependencies, imported lazily so that ``import vdjtools`` stays light:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Engine
     - Powers
   * - `arda <https://github.com/antigenomics/arda>`_
     - the germline reference (V/D/J segments and CDR3 anchors), the model engine, annotation
   * - `seqtree <https://github.com/antigenomics/seqtree>`_
     - fuzzy search and e-values: error correction, similarity overlap, TCRnet

Sample overlap, TCRnet and metaclonotypes are computed here, over polars and seqtree.
`vdjmatch <https://github.com/antigenomics/vdjmatch>`_ is a **downstream** tool that queries
VDJdb for receptor specificity; it is neither imported nor required by vdjtools, and an earlier
version of this table wrongly listed it as an engine.

Extras for optional workflows:

.. code-block:: bash

   pip install "vdjtools[overlap]"   # scikit-learn, for cluster_samples(method="mds")
   pip install "vdjtools[sc]"        # single-cell bridges: anndata, awkward, mudata, pyyaml
   pip install "vdjtools[examples]"  # interactive marimo notebooks

MMseqs2 is needed only for arda's alignment and annotation path, never for germline lookup, Pgen,
generation or the analytics.

Your first result
-----------------

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from vdjtools import io as vio, stats, overlap

         sample = vio.read("clones.tsv")          # MiXcr, immunoSEQ, AIRR, Parquet -- detected
         stats.diversity_stats(sample)            # richness, Chao1, Shannon, Simpson, d50
         stats.segment_usage(sample, "v")         # V-gene usage

         cohort = vio.read_samples(vio.read_metadata("metadata.txt"), base_dir="samples/")
         overlap.overlap_matrix(cohort)           # pairwise repertoire overlap

   .. tab-item:: Command line

      .. code-block:: bash

         vdjtools diversity     sampleA.tsv sampleB.tsv -o diversity.tsv
         vdjtools segment-usage *.tsv --segment v -o usage.tsv
         vdjtools overlap       *.tsv -o overlap.tsv

Every command writes to ``-o`` -- TSV, or Parquet when the path ends in ``.parquet`` or ``.pq`` --
or to stdout, so commands pipe. :doc:`getting-started` walks through this with a synthetic repertoire.

Choose your path
----------------

.. list-table::
   :header-rows: 1
   :widths: 52 48

   * - You want to
     - Go to
   * - Get a first result from a file you already have
     - :doc:`getting-started`
   * - Clean, filter, downsample or batch-correct a cohort
     - :doc:`preprocessing`
   * - Measure diversity, overlap, gene usage or spectratype
     - :doc:`usage`
   * - Score generation probability, or fit a model to your own reads
     - :doc:`model`
   * - Export raw statistical features and fit or reuse PCA
     - :doc:`features`
   * - Reduce each sample to one fixed feature vector for a classifier
     - :doc:`signature`
   * - Work with 10x or single-cell data, or hand off to scirpy or dandelion
     - :doc:`singlecell`
   * - Look up a command, a flag or a function
     - :doc:`cli` | :doc:`api`
   * - Understand a term used in these pages
     - :doc:`glossary`

Performance
-----------

Pgen, generation, EM and batched rarefaction have native engines, selected with ``engine=``;
every other analysis is pure Python. Engine comparisons use identical
probability tables and raw germlines, with a strict relative tolerance and zero absolute
tolerance. Imported germline repairs and an OLGA insertion-workspace boundary can change
comparisons with unmodified OLGA; see :ref:`olga-caveats`.

Earlier single-thread measurements, Apple M3, bundled human TRB model. The generation
rows below use the reference sampler; ``--engine native`` selects the newer native sampler:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Operation
     - Throughput
     - Relative to OLGA
   * - Nucleotide Pgen, single-D VDJ
     - 0.5 ms per sequence
     - **9x**
   * - Amino-acid Pgen
     - 0.6-0.9 ms per sequence
     - **8.6x**
   * - Amino-acid Pgen over the Hamming-1 ball
     - 15 ms per sequence
     - **8.7x**
   * - Sequence generation, raw draws
     - 32,100 per second
     - not applicable
   * - Sequence generation, ``productive_only=True``
     - 8,960 per second
     - not applicable

The productive filter costs 3.6x on TRB and 5.1x on IGH (19,900 raw draws per second against 3,930
productive), because out-of-frame and stop-codon draws are discarded and redrawn rather than
repaired. Quote whichever of the two your pipeline uses.

Earlier batched Pgen measurements over many junctions showed sequence parallelism
(:func:`~vdjtools.model.native.pgen_aa_batch`, 11x on 16 cores, and identical to the serial result to the last bit);
the EM E-step parallelises over reads (6.7x on 8 threads). Memory stays modest: 63 MB resident for
``import vdjtools`` plus one model, 123 MB with all seven bundled models loaded.

Release 5.3.0 comparisons on a 16-core Apple Silicon host also include OLGA's warmed
``FastPgen`` path. Across seven loci, three-repeat single-core medians favored native
scoring in all 56 tested conditions: short and long amino-acid junctions with exact or
Hamming-1 scoring, and short and long nucleotide junctions with marginal or V/J-conditioned
scoring. Short amino-acid batches contained 64 queries per locus (1.71–21.69x faster);
short nucleotide batches contained 16 queries per locus (1.23–167.11x faster). These are
batch timing ratios on the tested inputs, not a guarantee for every query or machine.
Each workload drew 192 productive junctions per locus from unchanged OLGA model parameters
and selected short or long queries; timings exclude JIT warmup.

On fresh streams of 2,048 junctions per locus, native amino-acid scoring at 16 threads
was 6.47–10.35x faster than one thread for exact scoring and 9.46–10.82x for Hamming-1
scoring, with bit-identical outputs at every tested budget (1, 2, 4, 8 and 16).
File-backed cohort operations also depend on I/O and process startup; see :doc:`usage`
for choosing the sample-map backend and keeping inner kernels serial.

Citing
------

For the v2 rewrite, cite this repository. For the original tool, cite
`Shugay et al., PLoS Computational Biology 2015 <https://doi.org/10.1371/journal.pcbi.1004503>`_.
The VDJtrack recapture model in :mod:`vdjtools.dynamics` is Pavlova, Zvyagin and Shugay (2024).

Licensed ISALGO LAB Academic and Non-Commercial Research License. The legacy Groovy/Java v1.x tool lives on the
`legacy-1.x <https://github.com/antigenomics/vdjtools/tree/legacy-1.x>`_ branch, with its releases
under the repository tags ``v0.0.1`` through ``1.2.1``.

Choose a documentation path
---------------------------

* **Learn by doing:** :doc:`getting-started` walks through a first analysis;
  :doc:`notebooks` provides interactive worked examples.
* **Complete a task:** :doc:`usage`, :doc:`preprocessing`, :doc:`features`,
  :doc:`signature`, :doc:`model` and :doc:`singlecell` describe analysis workflows.
* **Understand the method:** :doc:`signature-methods` explains the statistical
  representation, fitting choices and measured behavior; :doc:`overlap-methods`
  derives exact cohort distances and their numerical and memory behavior.
* **Look up an interface:** :doc:`cli`, :doc:`api`, :doc:`channels` and
  :doc:`glossary` define commands, functions, output fields and terminology.

.. image:: ../assets/analysis-atlas-light.svg
   :alt: vdjtools workflow overview: inputs, processing and outputs.
   :width: 100%
   :class: only-light

.. image:: ../assets/analysis-atlas-dark.svg
   :alt: vdjtools workflow overview: inputs, processing and outputs.
   :width: 100%
   :class: only-dark

.. toctree::
   :hidden:
   :caption: Getting started
   :maxdepth: 2

   self
   getting-started

.. toctree::
   :hidden:
   :caption: How-to guides
   :maxdepth: 2

   usage
   preprocessing
   features
   signature
   model
   lineage
   singlecell

.. toctree::
   :hidden:
   :caption: Reference
   :maxdepth: 2

   cli
   api
   channels
   glossary

.. toctree::
   :hidden:
   :caption: Explanation
   :maxdepth: 2

   signature-methods
   overlap-methods

.. toctree::
   :hidden:
   :caption: Worked examples
   :maxdepth: 2

   notebooks
