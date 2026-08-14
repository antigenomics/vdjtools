# Paratope motifs and logos — what changed, and what to port into mirpy v3

Handoff document, 2026-08-14. Target: `~/vcs/code/mirpy/skills/mirpy/references/paratope motif-logos-v3.md`.

This is a **delta**. mirpy branch `legacy-v2` already carries `mir/biomarkers/motif_logo.py`
(1,490 lines) and `skills/mirpy/references/motif-logos.md`, and the vdjtools implementation started
from them. Everything below is what *changed* and why; nothing restates what those two already say.
Every number is measured, and the measurement is named so it can be re-run or disputed.

The vdjtools implementation is `python/vdjtools/motif/` (branch `feature/motif-graph`), the prose is
`docs/motif.rst`, and the oracle is `tests/python/test_motif_vdjdb.py`.

---

## 0. The one-paragraph version

Five things were wrong or missing in the reference implementations, and all five are fixable without
new machinery. The background must be a **mixture over the members' own (V, J, L) strata** rather
than a lookup on the plurality V/J — measured worth a **36-fold** reduction in spurious selection.
The `bg_floor = 1e-6` must go, replaced by a shrinkage ladder terminating in a never-zero
composition. The foreground must be **shrunk toward the background** before the log-ratio. The
information content needs a small-sample correction that does not erase a 5-member cluster. And
VDJdb's `I.norm`, which both implementations interoperate with, is a **cross-entropy, not a
divergence**. Separately, the frame column must be **swept**, not fixed — the fixed "gap after
residue 3-4" rule smears a V-anchored motif across five columns where the swept one puts it in one.

---

## 1. Scope: what ports unchanged

`compute_pwm`, `compute_logo`, `_draw_letter` (matplotlib `TextPath` + `Affine2D`, negative heights
drawn inverted), the two-panel Pogorelyy 2019 Fig 2e layout, and the **no-logomaker rule** all carry
over as they are. logomaker would drag pandas into a polars codebase to draw glyphs that ~60 lines
of `TextPath` already draw, and the inverted-glyph behaviour it does not offer is the whole point of
a signed selection logo.

Keep the five-category biochemistry colouring but pin it to a **named published palette**. vdjtools
uses Okabe-Ito (nonpolar `#000000`, polar `#E69F00`, aromatic `#CC79A7`, acidic `#0072B2`, basic
`#D55E00`), which is colour-blind-safe and already the house palette elsewhere.

## 2. What upstream now supplies

`mir.density.denoise_and_cluster` replaces the "build connected components per (V, J, length)" step
that `motif-logos.md` prescribes. The logo layer should consume cluster labels and **must no longer
construct the graph itself**. In vdjtools the equivalent split is `motif/graph.py` +
`motif/cluster.py` (discovery) against `motif/pwm.py` (statistics), and keeping them apart is what
lets the PWM code be tested against VDJdb's clusters without running discovery at all.

## 3. Input contract: `(embedded_sequence, weight)`

`compute_pwm(sequences, ..., length=None)` becomes a frame carrying an explicit **weight** column
and **pre-embedded** strings, with `frame_c` / `frame_width` passed in by the caller. The alignment
stops being re-derived inside the PWM.

Two consequences worth stating:

- `length=` and "filter to the modal CDR3 length" both disappear. A paratope motif spanning lengths
  is the normal case, not an error case.
- The weight column is where extension-recruited members enter at reduced weight, and where
  clone-size weighting would enter if you want it. **Default to uniform** (one vote per unique
  clonotype): the control pools are sampled over unique clonotypes so foreground and background must
  share a measure, VDJdb's `csz` counts distinct junctions so interop requires it, and size
  weighting collapses a profile onto its largest clone — one clone at 50% of reads plus 20 sharing
  the rest gives Kish `n_eff = 3.8` against `n = 21`.

## 4. The frame: sweep `c`, do not fix it

`build_terminal_anchored_pwm(n_term=15, c_term=15)` is superseded. A single contiguous gap block at
a fixed frame column `c` — `seqtree.embed_in_frame(seq, width, c)` — is the right object (CDR3
length variation is V/J trimming plus N-addition, one contiguous event), but **which** `c` must be
chosen from the members.

Measured on synthetic paratope motifs over lengths 12-16, 300 members, with a two-residue motif that
cannot arise by chance in the filler alphabet:

| motif placement | argmin `c` | members with the motif in ONE column |
|---|---|---|
| V-anchored at offset 5 | 7 | **100%** at `c*`; **20%** at a fixed `c = 3` or `4` |
| J-anchored, 6 from the end | 5 | 100% at `c*`; also 100% at `c = 3` or `4` |
| offset varies per member | 6 | 30.7% at best — no single-block frame aligns it |

So the three rules one might fix in advance — *open the block after residue 3-4*, *before the last
3-4*, *pad the middle* — are each **one point of this curve**. Fixing one is what breaks a
V-anchored motif: the block has to open **after** the motif for the motif to stay left-anchored,
which is the same statement as "the motif folds to the left". Sweeping summed column entropy over
the whole admissible range finds it.

Port `frame_scan(seqs) -> (c, entropy, best)` and `frame_depth(scan) = 1 - H_min/H_max`. The depth
is the diagnostic: **0.470** (V-anchored), **0.351** (J-anchored), **0.232** (offset varies),
**0.215** (no motif at all).

**The third row is a real limit, not a tuning failure.** A motif at a member-varying offset carries
no column-frame information at all, and `frame_depth` cannot separate it from "no motif" — under a
column frame those are the same thing. Representing such a family needs a different object (a
profile HMM with a real insert state, or a gapped-k-mer representation), which belongs in
seqtree/vdjmatch. See `~/vcs/code/vdjmatch/INTEROP-vdjtools.md`.

## 5. Background: one shrinkage ladder, not a three-way switch

Replace the `get_vj_background` / `aggregate_vj_background` / `get_vj_background_from_control`
dispatch — and its `min_seqs=100` / `min_seqs=20` gates, and VDJdb's `need.impute` boolean — with a
single continuous backoff:

```
level 0: pooled INTERIOR aa composition of the control (positions 1..L-2; anchors excluded)
level 1: (species, locus, L)
level 2: (species, locus, V, L) if p < c ; (species, locus, J, L) if p >= c
level 3: (species, locus, V, J, L)

q_l[p,a] = (N_l[p,a] + kappa * q_{l-1}[p,a]) / (N_l[p] + kappa)          kappa = 1.0
```

Level 2 splits at the frame column because columns left of the gap block are V-anchored and columns
right of it J-anchored — the half that matters is already chosen by the frame.

- **No Laplace `+1` anywhere.** Level 0 is a proper composition; adding uniform mass on top of it is
  exactly the wrong prior.
- `kappa = 1.0`: the empirical-Bayes optimum measured on VDJdb's own 32,234 background cells with
  `N >= 30` is **0.70**, biased upward (the parent cell contains the child, and the inner-joined
  table hides zero-count cells). At `kappa = 1` the exact cell still carries 0.99 of the weight at
  `N = 100` and 0.91 at `N = 10`, so backoff engages only where the cell is genuinely uninformative.
- Report `bg_lambda = N3/(N3 + kappa)` per cell. It replaces `need.impute` with something continuous
  and auditable. (For scale: `need.impute` fires for **7 of 40,062** shipped rows, 0.017%, while
  half of all cells sit below `N = 527`.)

`need.impute` is the `kappa -> 0` and `kappa -> infinity` limits of this ladder, chosen by a coin flip.

## 6. Background: mix over the FOREGROUND's own (V, J, L) weights

This is the single largest correction, and it is easy to miss because the reference implementation
looks reasonable.

Matching the background to the paratope motif's **plurality** V and J is wrong whenever the members
are not all that V and J — and they usually are not. VDJdb's own `H.B.GILGFVFTL.1` (influenza M1
GILGFVFTL, HLA-A\*02:01, 1,054 members, representative TRBV19\*01/TRBJ2-7\*01) spans **16 J calls**,
the plurality at only **30.4%**: J2-7 .304, J2-3 .233, J2-1 .188, J2-2 .088, J2-5 .081, then a tail.

Measured, same control repertoire both ways, maximum `h_sel` over the J-templated columns 9-12:

| background | max h_sel | tallest letters |
|---|---|---|
| plurality TRBJ2-7 label | **5.171 bits** | `T`@9 = 5.17, `F`@11 = 2.47, `L`@10 = 1.34 |
| members' own (V,J,L) mixture | **0.142 bits** | `D`@9 = 0.14, `C`@11 = 0.07 |

A **36-fold** reduction. The 5.17-bit `T` is the germline `TQY` of TRBJ2-3 — the second-commonest J
in the cluster — being scored against a background that contains none of it. An independent
germline-source lane confirms columns 9-12 are 91-98% J-templated in these members.

Formally: with strata `S = distinct (v, j, L)` and **foreground** weights `u_s`,

```
q[j,a] = sum_s u_s * embed(Q_s, width, c, L_s)[j,a]
```

**And it is also what makes gap columns neutral.** Gap-ness depends only on `L`, and the strata
partition the members, so

```
q[j,gap] = sum_{s : column j is gap for L_s} u_s = f[j,gap]      exactly
```

hence `h_sel[j,gap] = 0` by construction rather than by a floor or a special case (measured
1.1e-16). Mixing with **any** other weights — the control's own length spectrum, a plurality V/J —
breaks this identity and a gap column starts reporting selection that is an artefact of the frame.
`aggregate_vj_background` must not use the control's own spectrum for this reason.

## 7. `bg_floor = 1e-6` is deleted

Under it, one observed residue at `f = 1.0` against a floored background draws
`log2(1/1e-6) = 19.93` bits — **4.6x the entire information scale** of a 20-letter alphabet. It
exists only because the background can be zero, and with the ladder above it never is.

The real bound is then `|h_sel| <= log2(1/bg_qmin)` where `bg_qmin = min_a q0[a]` is the level-0
floor. Report `bg_qmin`; do not assume it. (For human TRB interior composition it is around 0.004,
i.e. tryptophan, giving about 8 bits.)

## 8. `h_sel` gains shrinkage; `h_IC` gains a correction and a gate

```
f_hat[j,a] = (n_eff_col * f_res[j,a] + alpha * q_res[j,a]) / (n_eff_col + alpha)     alpha = 20
h_sel[j,a] = (1 - f_gap[j]) * f_hat[j,a] * log2(f_hat[j,a] / q_res[j,a])
```

`alpha = 20 = K` is a unit-information prior: under a flat `q` it is exactly Laplace add-one per
letter, but centred on the **background**, so a column with no evidence gets an enrichment of
exactly 0 rather than a large spurious height. Worked at `n_eff = 9` with one observed residue
(`f = 1/9`) where `q = 0.002`:

| estimator | f_hat | log2 ratio | h_sel |
|---|---|---|---|
| raw (the reference implementation today) | 0.11111 | 5.796 | **0.6440 bits** |
| alpha = 5 | 0.07214 | 5.173 | 0.3732 |
| **alpha = 20** | 0.03586 | 4.164 | **0.1493** |

A 0.644-bit glyph — 15% of a full column — off a **single** sequence, cut 4.3-fold.

For information content, use **Miller-Madow on the observed support**, not Schneider:

```
e[j]  = (K_obs[j] - 1) / (2 ln2 * n_eff_col[j])          K_obs = number of residues actually seen
IC[j] = clip(log2(20) - H(f_res[j]) - e[j], 0, log2(20))
```

Classic Schneider with `K = 20` removes `(20-1)/(2 ln2 * 5) = 2.741` of 4.322 bits from **every**
column at `n = 5` — including a perfectly conserved one — and drives any column with `H > 1.581`
bits negative. At `csz = 5`, which is VDJdb's own release threshold, the panel is erased. With
`K_obs`, a conserved column at `n = 5` has `K_obs = 1` so `e = 0`; a 3-letter column gets 0.289.

The price is that `K_obs` under-corrects at very small `n` (at `n = 1` every column has `K_obs = 1`,
so one sequence would draw a full 4.32 bits). Gate it: emit `ic` as **null** below
`n_eff_col = 5`. Not 20 — that was the first cut here and it silently blanked the information panel
of a real 19-member family.

**Occupancy is applied once.** `h_ic[j,a] = (1 - f_gap[j]) * f_res[j,a] * IC[j]` where `f_res` sums
to 1 over residues, so a column's total drawn height is exactly `(1 - f_gap[j]) * IC[j]`. Applying
`(1 - f_gap)` inside `IC` as well draws a half-gapped column at a quarter height, and the bug is
invisible unless you assert the identity.

## 9. New: per-column Jensen-Shannon as the ranking statistic

```
JSD[j] = H(m) - (H(f_res) + H(q_res))/2,   m = (f_res + q_res)/2      in [0, 1] with log base 2
d_js_mean = sum_j (1-f_gap[j]) JSD[j] / sum_j (1-f_gap[j])
```

Bounded and symmetric, so it is comparable across paratope motifs of different widths — which KL and
VDJdb's `I.norm` are not. Use it for the gallery sort key and the per-column heat strip; never for
glyph heights (no sign, no per-letter decomposition).

Two traps:

- Compute it on the **raw** `f_res`, never on `f_hat`. `f_hat` is shrunk toward `q` by
  `alpha/(n_eff+alpha)`, so large clusters shrink less and would score higher for that reason alone.
- **`scipy.spatial.distance.jensenshannon` returns the square ROOT** (the JS *distance*).

## 10. New: per-letter significance, family fixed a priori

```
N[j]    = max(1, round(n_eff_col[j]))
k[j,a]  = clip(round(N[j] * f_res[j,a]), 0, N[j])                     integer, always
p[j,a]  = min(1, 2 * min(binom.cdf(k,N,q_res), binom.sf(k-1,N,q_res)))
family  = {(j,a) : a != gap AND N[j]*q_res[j,a] >= 1}                 A PRIORI, never on k
q_value = fdr_bh(p over the family) within ONE paratope motif
```

Sets glyph opacity. Four details that are each a bug if missed: `k` must be an integer and `<= N`
(`scipy.stats.binomtest` raises otherwise, and `weight="count"` makes `n_eff` non-integer); at a
gapped column both sides must use the **residue-renormalised** quantities or the null is deflated
and everything is significant; the family must be defined by expected count, because conditioning it
on `k >= 1` drops the least significant tests and makes BH **anti-conservative**; and it must be
vectorised (~465k cells over all of VDJdb).

**Standing caveat, and it belongs in the docstring.** Members of a paratope motif are edit-scope
connected *by construction*, so they are not independent draws. Both this test and the entropy
correction are anti-conservative. `q_value` sets emphasis; the inferential test at the paratope motif
level is TCRnet/ALICE.

Two-sided, so a **depleted** letter can be supported. That matters: the advantage over tcr-dist's
column squashing (`clip(min_relent/max, 0, 1)`, which can only shrink a column toward zero) is
precisely that depletion is visible, and a one-sided test would grey out exactly those letters.

## 11. `load_motif_pwms` / `pwm_from_motif_pwms`: three loader fixes

1. **Never renormalise the truncated `freq` support.** VDJdb's R pipeline inner-joins the foreground
   onto its background pool, so `(pos, aa)` cells absent from the pool are silently dropped:
   **9.68%** of `(cid, pos)` columns have `sum(freq) < 0.999`, the worst losing 2.33%. The dropped
   cells are precisely the zero-background, maximally enriched letters, so renormalising biases every
   imported motif **toward** its background. Emit a `coverage` column and let the caller decide.
   (A visible consequence: recovered `D_KL` can be slightly negative — −0.00756 nats at position 1
   of `H.B.GILGFVFTL.1`. That is the artefact, not an algebra error.)
2. **Parse `v.end` / `j.start` properly.** They are sometimes comma-separated and use `-1` for
   unknown — 57 of the 1,054 records in the reference cluster. And they are **amino-acid** positions
   in `cluster_members.txt` but **nucleotide** (`VEnd`/`JStart`) in the control repertoires. Same
   concept, same release, different units.
3. **Never hardcode `csz`.** It is release-dependent: 1,054 in `2026-06-11-ZENODO`, 662 in the 2023
   archive.

Also: `cluster_members.txt` ships **only** inside the release ZIP at
`<release-dir>/cluster_members.txt`; it is not in the HuggingFace mirror.

## 12. New: the `I` / `I.norm` round trip, and the diagnosis

VDJdb defines, in nats, `I = 1 - H(f)/ln20` (normalised information content in [0,1], **not bits**)
and `I.norm = -sum_a f(a) ln q(a) / ln20 / 2`.

The second is `H(f,q)/(2 ln20)`, and `H(f,q) = H(f) + D_KL(f||q)`. **The observed-entropy term is
never subtracted**, so `I.norm` is large whenever the observed letters are merely *rare* in the
background — even when the observed distribution is itself flat and carries no motif. That is the
defect. The divergence is recoverable exactly:

```
D_KL(f||q) [bits] = log2(20) * (2*I.norm + I - 1)
```

verified against the shipped file on all 13 columns of `H.B.GILGFVFTL.1` (position 3: 0.330779;
position 9: 1.642745; position 11: 1.001410 nats). The inverse is four lines, so `vdjdb-web`
interoperability survives shipping the corrected quantity:

```
I      = IC_bits / log2(20)
I.norm = (H_bits(f) + D_KL_bits(f||q)) / (2 * log2(20))
height.I = freq * I ;  height.I.norm = freq * I.norm
```

## 13. New: the germline-source lane

Per frame column, the fraction of members for which it is V-templated / non-templated (N or D) /
J-templated, from amino-acid `v_end` / `j_start`, on **one denominator** with `frac_unknown`
carrying unresolved members so the fractions sum to 1. Classes: `V`, `J`, `ND` (or `N` for a locus
with no D — D and N are not separable at amino-acid resolution), `VJ` for overlapping markup (1.6%
of `vdjdb.slim` rows), `unknown`.

nt to aa by the majority rule, because a boundary codon is usually split:

```
v_end_aa   = (VEnd + 1 - 2) // 3
j_start_aa = L_aa - 1 - (L_nt - JStart - 2) // 3
```

**It complements background subtraction; it does not replace it.** Subtraction removes germline
quantitatively (measured JSD 0.0000 at the C/A/F anchor columns). The lane adds two things
subtraction cannot: it *explains* a flat column — otherwise "germline, correctly cancelled" and "the
background is bad here" are indistinguishable — and it marks columns where a conserved residue
**cannot** be templated, which is the strongest claim a motif figure can make. Subtraction does what
the lane cannot: a V-templated column can genuinely be selected when the family uses a non-modal
allele or an unusual trim. **Annotate, never hide.**

## 14. Rendering deltas

- **Stack order is WebLogo**: tallest outermost, so the top edge of the column spells the consensus.
  `vdjdb-web` stacks the other way (tallest at the axis); we round-trip its data but not its
  rendering, and the deviation is worth one line in the docstring.
- **Fixed `(0, log2 20)` information axis.**
- **One shared symmetric selection limit** across every panel of a gallery, computed as
  `max_j(max(sum h_sel+, |sum h_sel-|))` over **all** paratope motifs — never a percentile of the
  *signed* column sum, which cancels a +2.0/−2.0 column to zero and then clips it everywhere.
  Autoscaled panels make a 0.1-bit motif and a 3-bit motif look identical; this is the single
  highest-value rendering decision in the whole thing.
- Two one-row lanes between the panels (germline source, JSD on an absolute 0-1 scale).
- **Monospace glyphs.** A sans-serif `I` is a bare vertical bar; stretched to the column pitch it
  renders as a solid black rectangle indistinguishable from a filled block. Pass
  `FontProperties(family="monospace", weight="bold")` to `TextPath`.
- **Shade the partially-occupied columns**, opacity `min(0.16, 0.20 * gap_frac)`. This is the entire
  visual answer to "how are different junction lengths handled", and it costs six lines.

## 14b. New: the similarity graph and the motif tree

Two views mirpy does not have, both cheap and both load-bearing for reading a motif set.

**`plot_graph(edges, labels, *, pos=None, names=, highlight=, min_outline=3, label_top=12,
legend=False) -> (fig, pos)`.** Nodes coloured by community, edges as a `LineCollection`, and every
community above `min_outline` wrapped in a **padded, splined convex hull**. The outline is the
point: node colour cannot show where one family stops and the next begins when two sit adjacent,
and a forty-entry legend is unreadable.

- **Layout is per connected component, then shelf-packed by size** (`graph_layout`). This is the
  non-obvious part. A paratope-motif graph is thousands of small components; a single global
  Fruchterman-Reingold relaxation has nothing to counter inter-component repulsion, so components
  fly to the canvas edges and each one collapses to a dot. Relax each component alone (O(n^2)
  repulsion is fine at component scale), then pack bounding circles onto shelves largest-first. A
  uniform grid instead of shelves gives a singleton the same cell as a 200-node family and leaves
  the figure 90% white space.
- `pos` is returned and accepted, so the same layout can be redrawn coloured a second way. Colouring
  by community and by known epitope on **one** layout is the clearest demonstration that community
  detection recovered specificity blind.
- Non-spatial groupings (epitope, donor) must use `legend=True, min_outline=inf`: their members are
  scattered across the packed layout and a hull would span the whole canvas.
- `highlight` rings named reference clonotypes inside their family.
- Palette: ColorBrewer 12-class qualitative "Paired", cycled. Community colour carries no meaning
  beyond identity, which is worth saying in the caption.

**`plot_motif_tree(logo, scores, *, summary=, labels="v_len", extra_label=None, height_col="h_sel",
max_motifs=20) -> (fig, motif_ids)`.** A dendrogram with each motif's logo on its own leaf.

- **Place the logo axes by the scipy leaf coordinate, not by a gridspec row.** `scipy` puts leaf `i`
  (bottom-to-top) at data `y = 5 + 10i` within `ylim (0, 10n)`; a gridspec row's inter-row gaps are
  not part of that coordinate system, so rows drift out of line with their leaves as `n` grows. Use
  `fig.add_axes([x, bottom + height*(5+10*leaf)/(10*n) - row_h/2, w, row_h])`.
- **Distance is consensus Levenshtein plus a V/J penalty** (`motif_distance`), not a column-wise PWM
  comparison — motifs have different frames and different widths and there is no shared coordinate
  to compare columns in. The consequence is deliberate: **a length difference costs distance**,
  because for many epitopes the junction length *is* part of the motif and two families that differ
  only in width must not be drawn as the same thing.
- One shared selection axis across leaves, same argument as the gallery.

## 14c. New: `motif/enrich.py` — testing what a VDJdb match means

Counting matches to VDJdb is not a result, and this is the module mirpy is missing most. Public,
high-Pgen junctions match VDJdb whatever the donor, and the epitopes with the most records collect
the most matches for that reason alone.

**The null is a control repertoire annotated identically, not database composition.** The obvious
null — `expected = (records for epitope e / all records) * matches` — is wrong, and `vdjdb-web`
rejected it deliberately (`ControlRepertoires.scala:40-46`): reachability and record count are
different things. `YLEPGPVTA` holds 11 records and is reached by far more of a random repertoire
than `EPLPQGQLTAY` with 39, because its motif sits where V(D)J recombination puts mass.

```
alpha = control_hit + 0.5                                   # Jeffreys
beta  = max(0, control_matched - control_hit) + 0.5
p     = P(X >= n_hit),   X ~ BetaBinomial(n_matched, alpha, beta)
log2 OR = log2( ((k+0.5)/(n-k+0.5)) * (beta/alpha) )        # Haldane-Anscombe
se      = sqrt(1/(k+.5) + 1/(n-k+.5) + 1/alpha + 1/beta) / ln2      # Woolf
```

Both sides are conditioned on **having matched**, so sequencing depth and the overall annotation
rate cancel and only composition is compared. Beta-Binomial rather than Binomial because the control
proportion is itself estimated from a finite control: an epitope the control hit twice must not
certify a sample that hit it three times. `scipy.stats.betabinom.sf(k-1, n, a, b)` is vectorised.

Three things to port with it:

1. **Restrict VDJdb to its own motif clusters** (`cluster_members.txt`) as the database side.
   Measured on yellow-fever day-15 paratope motifs: against all records LLWNGPMAV is 10/38 vs
   479/10,743 control, `log2 OR = +2.98`, `q = 8.0e-5`, rank 1 of 12 tested and the only hit;
   against the motif clusters it is 10/11 vs 192/2,740, `log2 OR = +6.53`, `q = 7.3e-11`, 2 epitopes
   left to test. Filtering to motifs sharpens the signal and drops the noise.
2. **Count families, not clonotypes** (`collapse_families` -> `unit="family_id"`, applied with
   identical settings to **both** sides). Members of a convergent family are neighbours by
   construction, so a per-clonotype count is anti-conservative. On the same data the family-level
   read is 2 of 3 matched families, `q = 0.030` — weaker, and still positive.
3. **HLA matching semantics** (`parse_hla` / `hla_matches` / `hla_expr`), ported from
   `vdjdb-web`'s `HlaAllele.scala`: resolution truncated to two fields, prefix compatibility in
   **both** directions (`HLA-A*02` in the database matches an `A*02:01` donor), free-text split on
   `[,;\s]+`, optional `HLA-` prefix, an **OR across `mhc.a` and `mhc.b`** (no single-column filter
   can express it, and class-II restrictions are split over the two), and non-HLA cells (`B2M`,
   `H-2Db`) never matching — otherwise every class-I hit is "HLA-matched" via `B2M`. Restrict the
   control identically or the null is silently wrong.

**And the guard that matters.** `vdjmatch.db.load(species="human")` returns **zero rows** — it wants
`"HomoSapiens"` — after which every count downstream is a well-formed zero and the whole analysis
reads as a clean null. `annotate` raises on an empty database, and `epitope_enrichment` raises when
either side matched nothing. Port both.

**What the test says when there is nothing there**, recorded so it is not re-derived: over the ten
TBE-cohort donors' day-0 baseline the HLA read-out has median `log2 OR` +0.003 across whole
repertoires and -0.42 across their day-0 motifs, with 0/10 donors significant. That is the correct
answer for a resting repertoire, and it is what makes the yellow-fever `q = 7.3e-11` worth
believing. A raw HLA *agreement rate* is never a result on its own: it is set by VDJdb's own
composition, which HLA-A\*02 epitopes dominate.

## 15. What was measured and rejected

- **tcr-dist's column squashing** (`scale[i] = clip(min(KL_fwd, KL_rev)/max, 0, 1)`, applied to the
  whole column). Cannot show depletion at all. The per-letter signed formulation is strictly more
  informative.
- **`K = 21` entropy including the gap.** The gap is a column state for the *background identity*,
  but folding it into the entropy makes a half-gapped column look informative for being half-gapped.
  Renormalise over residues and carry occupancy as a separate multiplier.
- **Schneider `K = 20` at `csz = 5`** — erases the panel (§8).
- **A germline-constrained frame column** (pin `c` from median `v.end`). Rejected: the evidence for
  it was circular, and the entropy sweep already finds the right answer in both anchored cases (§4).
- **Gapblock as a graph builder.** No enrichment scope corresponds to a gapblock penalty, so a
  gapblock preset would calibrate a different neighbourhood than it clusters.
- **Database composition as the enrichment null** (`expected = epitope share x matches`). Rejected
  for the reachability reason in §14c; it is what a binomial-against-VDJdb-size test does, and it
  systematically over-calls epitopes whose motifs sit in low-Pgen space.
- **Symmetric family collapse on both sides as the default unit.** Correct in principle and it
  destroys power at realistic n: on the yellow-fever set it took the sample side from 38 matched
  clonotypes to 3 matched families. Ship it as the conservative option (`unit="family_id"`), not as
  the default.
- **A donor->HLA permutation null for the agreement rate.** It answers a question nobody should ask;
  the control-repertoire comparison answers the right one and needs no permutation.

## 16. Provenance the mirpy side will need

- **`isalgo/airr_control` → `vdjdb-web-control/{HomoSapiens,MusMusculus}.{TRA,TRB}.txt.gz`** — 1e6
  uniform random productive clonotypes per species/chain carrying `v`, `j`, `VEnd`, `JStart`, seed
  20260722, built by the committed `build_control.py`. This is the motif background.
  `seqtree.control.load_control` returns a **sequence-only** `Index` and cannot serve it. Only TRA
  and TRB exist — any other locus needs a model-generated background.
- **VDJdb release pin** `2026-06-11-ZENODO`; `motif_pwms.txt` and `vdjdb.slim.txt` are in
  `isalgo/airr_benchmark` under `vdjdb/`, `cluster_members.txt` only in the release ZIP.
- Standing note, already in mirpy's CLAUDE.md and confirmed here: **a Pgen background over-flags**,
  because real repertoires are pervasively convergent in ways recombination alone does not predict.
  Make the background source **explicit with no default** — `control`, `model` and `parent` answer
  different questions and the caller should have to say which.
- **New, and the most important operational finding**: a within-donor differential (`parent`)
  background is **depth-sensitive**. Measured in influenza donor YB, the raw day-5 contrast gives 43
  paratope motifs against 7 in a replicate negative control, and matched to day-0 read depth it
  becomes **10 against 11** — no excess at all. Always depth-match, and always run a
  replicate-vs-replicate negative control. TBE donor IZ survives both (day 15: 2, day 60: 4,
  replicate control: 0, with the control the *deeper* library).

## 17. Porting checklist

| `legacy-v2` function | action | vdjtools equivalent |
|---|---|---|
| `compute_pwm` | change signature: take embedded strings + weights | `motif_pwm` (foreground half) |
| `compute_logo` | change: add shrinkage, JSD, binomial; drop `bg_floor` | `motif_logo` |
| `_draw_letter` | keep | `plot._draw_letter` |
| `plot_logo` | keep; add `dim_unsupported`, fixed `ylim` | `plot.plot_logo` |
| `plot_motif_logos` | keep; add the two lanes | `plot.plot_motif_panel` |
| `get_vj_background` | **delete** | `_Background.stratum` (the ladder) |
| `aggregate_vj_background` | **delete** | the (V,J,L) mixture |
| `get_vj_background_from_control` | **delete** | `background="control"` |
| `build_terminal_anchored_pwm` | **delete** | `frame_scan` + `embed_in_frame` |
| `build_terminal_anchored_logo` | **delete** | `motif_frame` + `motif_pwm` |
| `compute_cluster_profiles` | keep if used; it answers a different question | — |
| `load_motif_pwms` | keep; three fixes (§11) | `vdjdb.load_motif_pwms` |
| `pwm_from_motif_pwms` | change: emit bits, add `coverage`, add `d_kl` | `vdjdb.from_vdjdb_pwm` |
| — | **new** | `vdjdb.to_vdjdb_pwm`, `frame_scan`, `frame_depth`, `motif_columns`, `motif_scores`, `germline_source` |
| `paratope_motif_cluster.py` (6 backends) | rewrite onto `mir.density.denoise_and_cluster` | `motif/graph.py` + `motif/cluster.py` |
| — | **new** | `plot.graph_layout`, `plot.plot_graph`, `plot.motif_distance`, `plot.plot_motif_tree` |
| — | **new** | `enrich.annotate`, `enrich.epitope_enrichment`, `enrich.collapse_families`, `enrich.hla_enrichment`, `enrich.parse_hla` |

**One open decision, deliberately not made here.** Whether extension-recruited members (those pulled
into a family by proximity but individually failing the enrichment test) enter the PWM. vdjtools
defaults them to weight 0 on the argument that they were selected *because* they resemble the core,
so counting them sharpens the profile toward its own consensus. But in the ankylosing-spondylitis
family the most abundant, most canonical member — `CASSVGLYSTDTQYF` itself, 4,526 reads — comes back
as **extended**, not core, so at weight 0 it is excluded from its own motif. Both behaviours are
defensible; pick one deliberately and record which.
