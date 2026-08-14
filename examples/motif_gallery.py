# vdjtools — the paratope motif gallery: similarity graph, motif tree, and logos.
# Reactive marimo app. Builds a V/J-partitioned similarity graph over epitope-specific TCRs from
# VDJdb's own motif clusters, outlines the communities it finds, arranges the resulting paratope
# motifs on a dendrogram with a logo at every leaf, and shows how junctions of different lengths
# share one column frame. The last section runs the enrichment test that has to come before any
# claim about what a match to VDJdb means.
# Run with:
#     marimo edit examples/motif_gallery.py
import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _(mo):
    mo.md(
        r"""
        # The paratope motif gallery

        A **paratope motif** is a family of junctions that differ by a residue or two, use the same
        V and J, and bind the same epitope. This notebook shows the three views that make a set of
        them readable:

        1. **the similarity graph**, with every community outlined — where one family stops and the
           next begins;
        2. **the motif tree**, a dendrogram with each motif's logo drawn on its own leaf — what you
           have, and what makes each one different from its neighbour;
        3. **the logo itself**, read against a V/J/length-matched background so germline `CASS…YEQYF`
           collapses and only what the antigen selected is left.

        Along the way, two things that are easy to get wrong:

        * **Different junction lengths share one frame.** Members that differ in length are embedded
          with a single contiguous gap block, and every letter height in a partly-occupied column is
          scaled by the fraction of members that reach it. Those columns are shaded.
        * **For some epitopes the length _is_ the motif.** The tree charges edit distance for a
          length difference precisely so two families that differ only in width are not drawn as the
          same thing.
        """
    )
    return


@app.cell
def _():
    # --- imports & configuration (single cell so every name is defined once) ---
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    import vdjtools.motif as M
    from vdjtools.motif.pipeline import load_control
    from vdjtools.motif.vdjdb import load_cluster_members

    #: Four HLA-A*02/A*03 class-I responses with enough VDJdb depth to carry a PWM, chosen to span
    #: the interesting cases: a rigid length-13 public response (GILGFVFTL), two that spread over
    #: several lengths (NLVPMVATV, KLGGALQAK), and the yellow-fever response this repo validates
    #: discovery against (LLWNGPMAV).
    EPITOPES = ["GILGFVFTL", "NLVPMVATV", "KLGGALQAK", "LLWNGPMAV"]

    #: The published ankylosing-spondylitis TRBV9/TRBJ2-3 motif (Komech 2018 Rheumatology 57:1097;
    #: `CASSVGTYSTDTQYF` added by Yang 2022 Nature). Note the length-14 members: this family is the
    #: reference case for variable-length handling.
    AS_MOTIF = ["CASSVGLYSTDTQYF", "CASSVATYSTDTQYF", "CASSVGVYSTDTQYF", "CASSLGLFSTDTQYF",
                "CASSAGLFSTDTQYF", "CASSPGLFSTDTQYF", "CASSVGLFSTDTQYF", "CASSAGLYSTDTQYF",
                "CASSVGTYSTDTQYF", "CASSVGGFGDTQYF", "CASSVGLYGDTQYF"]
    return (AS_MOTIF, EPITOPES, M, load_cluster_members, load_control, mo, np, pl, plt)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. The database side, filtered to motifs

        `load_cluster_members()` reads VDJdb's `cluster_members.txt` — VDJdb **already restricted to
        its own motif clusters**. That is the right database side for anything motif-shaped: it
        drops the one-off records that no convergent family supports, and it is what makes the
        enrichment test in section 6 sharp rather than noisy.
        """
    )
    return


@app.cell
def _(EPITOPES, load_cluster_members, pl):
    db_motifs = (load_cluster_members()
                 .filter((pl.col("species") == "HomoSapiens") & (pl.col("gene") == "TRB")))
    sel = (db_motifs.filter(pl.col("epitope").is_in(EPITOPES))
           .select("junction_aa", "v_call", "j_call", "epitope", "mhc_a", "cid")
           .unique(subset=["junction_aa", "v_call", "j_call", "epitope"]))
    per_epitope = (sel.group_by("epitope")
                   .agg(pl.len().alias("n_tcr"),
                        pl.col("junction_aa").str.len_chars().min().alias("len_min"),
                        pl.col("junction_aa").str.len_chars().max().alias("len_max"),
                        pl.col("v_call").n_unique().alias("n_v"),
                        pl.col("mhc_a").first())
                   .sort("n_tcr", descending=True))
    per_epitope
    return db_motifs, per_epitope, sel


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. The similarity graph

        Edges join junctions within one edit (substitution, insertion or deletion) that also share V
        and J. Communities are connected components — after a V/J constraint the graph has no giant
        component to split, so Leiden buys nothing here (it is available as
        `communities(..., method="leiden")` with `pip install 'vdjtools[cluster]'`).

        The **left** panel outlines what the graph found, captioning the largest families with a
        member junction. The **right** panel redraws the *same* layout coloured by the true epitope.
        Read them together: every outlined family is monochrome on the right, which is community
        detection recovering the specificity blind — and there are many families per epitope, which
        is why "one PWM per epitope" is the wrong model.
        """
    )
    return


@app.cell
def _(M, np, pl, sel):
    edges_all = M.edges(sel, scope="1,1,1,1", match_v=True, match_j=True)
    labels_all = M.communities(edges_all, sel.height, method="components")

    nodes = sel.with_columns(pl.Series("motif_id", labels_all.astype("int64")))
    # Draw only the families with something to see. Singletons are most of the nodes and none of
    # the information, and the layout would spend the whole canvas on them; past ~30 communities
    # the captions overlap into mush. Raise N_FAMILIES if you want the long tail.
    N_FAMILIES = 24
    big = (nodes.group_by("motif_id").agg(pl.len().alias("n"))
           .filter(pl.col("n") >= 4).sort("n", descending=True).head(N_FAMILIES))
    keep = nodes.filter(pl.col("motif_id").is_in(big["motif_id"].implode())).drop("motif_id")
    return N_FAMILIES, big, edges_all, keep, labels_all, nodes


@app.cell
def _(M, keep, np, pl):
    # Re-derive edges on the retained nodes so indices line up with the drawing frame.
    edges_keep = M.edges(keep, scope="1,1,1,1", match_v=True, match_j=True)
    labels_keep = M.communities(edges_keep, keep.height, method="components")
    epi_codes = {e: i for i, e in enumerate(sorted(keep["epitope"].unique().to_list()))}
    labels_epi = np.array([epi_codes[e] for e in keep["epitope"]])
    consensus = {int(c): keep.filter(pl.Series(labels_keep) == c)["junction_aa"][0]
                 for c in np.unique(labels_keep)}
    return consensus, edges_keep, epi_codes, labels_epi, labels_keep


@app.cell
def _(M, consensus, edges_keep, epi_codes, labels_epi, labels_keep, plt):
    fig_graph, axes_graph = plt.subplots(1, 2, figsize=(20, 8.5))
    _, layout = M.plot_graph(edges_keep, labels_keep, ax=axes_graph[0], names=consensus,
                             min_outline=4, label_top=14)
    axes_graph[0].set_title("communities found by the graph", fontsize=12, fontweight="bold")
    # Epitope is not a spatial grouping -- its members are scattered across the packed layout, so a
    # hull would span the whole canvas. Colour and a legend, no outline.
    M.plot_graph(edges_keep, labels_epi, ax=axes_graph[1], pos=layout,
                 names={v: k for k, v in epi_codes.items()}, min_outline=10 ** 9, legend=True)
    axes_graph[1].set_title("the same layout, coloured by epitope", fontsize=12, fontweight="bold")
    fig_graph
    return axes_graph, fig_graph, layout


@app.cell
def _(mo):
    mo.md(
        r"""
        Note what the two panels say together. Communities are **finer** than epitopes: one epitope
        is served by several convergent families with different V/J, which is the biological fact
        that makes "one PWM per epitope" the wrong model and one PWM per family the right one.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. PWMs, against a matched background

        The background is a **mixture over the members' own (V, J, L) strata**, not a lookup on the
        cluster's plurality V and J. Two consequences worth naming:

        * germline columns cancel to ~0 bits instead of showing fake selection where the family
          spans more than one J;
        * gap columns are exactly neutral, because gap-ness depends only on length and the strata
          partition the members.
        """
    )
    return


@app.cell
def _(M, keep, load_control, np, pl, labels_keep):
    control = load_control(species="human", locus="TRB")
    members = keep.with_columns(pl.Series("motif_id", labels_keep.astype("int64")))
    members = members.filter(
        pl.col("motif_id").is_in(
            members.group_by("motif_id").agg(pl.len().alias("n"))
            .filter(pl.col("n") >= 6)["motif_id"].implode()))
    frame = M.motif_frame(members, weight="uniform")
    logo = M.motif_logo(M.motif_pwm(frame, background=control, species="human", locus="TRB"))
    scores = M.motif_scores(logo)
    summary = (members.group_by("motif_id")
               .agg(pl.col("v_call").first(), pl.col("j_call").first(),
                    pl.col("epitope").mode().first().alias("epitope"),
                    pl.col("junction_aa").str.len_chars().unique().sort().alias("lengths"),
                    pl.len().alias("size"))
               .join(scores.select("motif_id", "d_js_mean", "consensus"), on="motif_id"))
    summary.sort("d_js_mean", descending=True)
    return control, frame, logo, members, scores, summary


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4. The motif tree

        A dendrogram over the motifs with each logo on its leaf. Distance is consensus edit distance
        plus a penalty for a V or J disagreement — not a column-wise PWM comparison, because motifs
        have different frames and different widths and there is no shared coordinate to compare
        columns in.

        Choose what the leaves say:
        """
    )
    return


@app.cell
def _(mo):
    label_kind = mo.ui.dropdown(["v_len", "vj", "v", "consensus", "motif_id"], value="v_len",
                                label="leaf label")
    height_kind = mo.ui.dropdown(["h_sel", "h_ic"], value="h_sel", label="letter heights")
    n_leaves = mo.ui.slider(4, 24, value=14, label="motifs shown")
    mo.hstack([label_kind, height_kind, n_leaves])
    return height_kind, label_kind, n_leaves


@app.cell
def _(M, height_kind, label_kind, logo, n_leaves, scores, summary):
    fig_tree, tree_order = M.plot_motif_tree(
        logo, scores, summary=summary, labels=label_kind.value, extra_label="epitope",
        height_col=height_kind.value, max_motifs=n_leaves.value)
    fig_tree
    return fig_tree, tree_order


@app.cell
def _(mo):
    mo.md(
        r"""
        `h_sel` is the background-subtracted (selection) height and is the default: germline is
        already cancelled, so what remains is what the antigen selected. Switch to `h_ic` to see the
        same families before correction — the `CASS` tower reappears at the left of every leaf, and
        every motif starts to look alike. That contrast is the argument for the whole module.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 5. Junctions of different lengths

        Members of one motif need not share a length. `seqtree.embed_in_frame` gives them a common
        column index by opening **one contiguous gap block** at the frame column that minimises
        summed column entropy — biologically the right shape, since CDR3 length variation is V/J
        trimming plus N-addition, one contiguous event rather than scattered indels.

        Columns only some members occupy are **shaded**, with opacity set by the gap fraction, and
        their letter heights are already scaled by occupancy. Below, the length spectrum of each
        motif next to its logo.
        """
    )
    return


@app.cell
def _(pl, summary):
    spread = (summary.with_columns(pl.col("lengths").list.len().alias("n_len"),
                                   pl.col("lengths").list.min().alias("len_min"),
                                   pl.col("lengths").list.max().alias("len_max"))
              .select("motif_id", "epitope", "v_call", "j_call", "size", "n_len", "len_min",
                      "len_max", "consensus", "d_js_mean")
              .sort(["n_len", "size"], descending=[True, True]))
    spread
    return (spread,)


@app.cell
def _(M, logo, pl, plt, scores, spread, summary):
    # The widest-spanning motif, drawn on its own: the shaded columns are the variable middle.
    wide_id = int(spread["motif_id"][0])
    fig_wide = M.plot_motif_panel(
        logo.filter(pl.col("motif_id") == wide_id),
        meta=summary.filter(pl.col("motif_id") == wide_id).to_dicts()[0])
    fig_wide
    return fig_wide, wide_id


@app.cell
def _(mo):
    mo.md(
        r"""
        ### The reference case: the ankylosing-spondylitis TRBV9 motif

        The published TRBV9/TRBJ2-3 family spans lengths 14 and 15 — `CASSVGLYSTDTQYF` and
        `CASSVGLYGDTQYF` are one motif, not two. This is the case the frame exists for.
        """
    )
    return


@app.cell
def _(AS_MOTIF, M, control, pl):
    as_members = pl.DataFrame({"junction_aa": AS_MOTIF,
                               "v_call": ["TRBV9"] * len(AS_MOTIF),
                               "j_call": ["TRBJ2-3"] * len(AS_MOTIF),
                               "motif_id": [0] * len(AS_MOTIF)})
    as_logo = M.motif_logo(M.motif_pwm(M.motif_frame(as_members), background=control,
                                       species="human", locus="TRB"))
    fig_as = M.plot_motif_panel(as_logo, meta={"v_call": "TRBV9", "j_call": "TRBJ2-3",
                                               "size": len(AS_MOTIF), "lengths": [14, 15]},
                                title="ankylosing spondylitis — TRBV9 / TRBJ2-3")
    fig_as
    return as_logo, as_members, fig_as


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 6. Does a match to VDJdb mean anything?

        Counting matches is not a result. Public, high-generation-probability junctions match VDJdb
        whatever the donor, and the epitopes with the most records collect the most matches for that
        reason alone.

        The null is a **control repertoire annotated identically**, never the database's own
        composition — `vdjdb-web` rejected the latter deliberately, because reachability and record
        count are different things (`YLEPGPVTA` has 11 records and is reached by far more of a random
        repertoire than `EPLPQGQLTAY` with 39). Both sides are conditioned on having matched, so
        sequencing depth cancels and only composition is compared. The test is the Beta-Binomial
        upper tail with the control's counts as the prior.

        Here the "sample" is the set of motif members built above, which are known to be
        epitope-specific — so this is a positive control for the test itself.
        """
    )
    return


@app.cell
def _(M, control, db_motifs, members, pl):
    hits = M.annotate(members.select("junction_aa", "v_call", "j_call"), db_motifs, scope="0,0,0,0")
    ctl_hits = M.annotate(control, db_motifs, scope="0,0,0,0")
    enrich = M.epitope_enrichment(hits, ctl_hits, db=db_motifs, min_db_size=10)
    enrich.select("epitope", "db_unique", "n_hit", "n_matched", "control_hit", "control_matched",
                  "expected", "log_odds", "log_odds_lo", "q_value", "significant").head(15)
    return ctl_hits, enrich, hits


@app.cell
def _(M, ctl_hits, hits, mo):
    _fam = M.collapse_families(hits)
    _cfam = M.collapse_families(ctl_hits)
    mo.md(
        f"""
        Counting **families** instead of clonotypes is the conservative read: members of a
        convergent family are neighbours by construction, so they are not independent draws.
        Here that is {_fam['family_id'].n_unique()} sample families against
        {_cfam['family_id'].n_unique()} control families — pass `unit="family_id"` to
        `epitope_enrichment` to use it.
        """
    )
    return


@app.cell
def _(M, enrich, plt, pl):
    top = enrich.head(12).sort("log_odds")
    fig_enr, ax_enr = plt.subplots(figsize=(8, 0.42 * top.height + 1.4))
    y = range(top.height)
    ax_enr.hlines(y, top["log_odds_lo"], top["log_odds_hi"], color="#777777", lw=1.4)
    ax_enr.scatter(top["log_odds"], y, s=44,
                   c=["#D55E00" if s else "#999999" for s in top["significant"]], zorder=3)
    ax_enr.axvline(0, color="#222222", lw=0.8)
    ax_enr.set_yticks(list(y))
    ax_enr.set_yticklabels(top["epitope"].to_list(), family="monospace", fontsize=9)
    ax_enr.set_xlabel("log2 odds ratio vs control repertoire (95% Woolf interval)")
    ax_enr.set_title("epitope enrichment — coloured where q < 0.05", fontsize=11, loc="left")
    for s in ("top", "right"):
        ax_enr.spines[s].set_visible(False)
    fig_enr
    return ax_enr, fig_enr, top, y


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Where to go next

        * `examples/motif_atlas.py` — the same PWM machinery validated column-for-column against
          VDJdb's shipped `motif_pwms.txt`.
        * `examples/motif_vaccination.py` — discovery on real vaccinee repertoires, day 0 versus
          day 7/15.
        * `examples/ankspond_motif.py` — the ankylosing-spondylitis motif in the only interpretable
          (B27-matched) contrast.
        * `vdjtools motif annotate --hla 'A*02:01,B*07:02'` — the enrichment table from the CLI.
        """
    )
    return


if __name__ == "__main__":
    app.run()
