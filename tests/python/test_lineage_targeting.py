"""Targeting model: motif reach, the fitted rate, and what it refuses to invent."""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage.mutations import KMER, profile
from vdjtools.lineage.targeting import (MOTIFS, TargetingModel, fit_targeting,
                                        load_targeting, motif_contexts,
                                        motif_enrichment, targeting_weights)


def frame(pairs):
    return pl.DataFrame({
        "sequence_id": [f"s{i}" for i in range(len(pairs))],
        "sequence_alignment": [o for o, _ in pairs],
        "germline_alignment": [g for _, g in pairs],
    })


# ---------------------------------------------------------------- motif reach

@pytest.mark.parametrize("pattern,offset,expected", [
    # Free positions multiply by 4; a degenerate code by how many bases it admits.
    ("WRCY", 0, 2 * 2 * 1 * 2 * 4),      # covers 0-3, position 4 free
    ("RGYW", 1, 4 * 2 * 1 * 2 * 2),      # covers 1-4, position 0 free
    ("WA", 1, 2 * 1 * 4 * 4 * 4),        # covers 1-2, three free
    ("TW", 2, 4 * 4 * 1 * 2 * 4),        # covers 2-3, three free
    ("SYC", 0, 2 * 2 * 1 * 4 * 4),       # covers 0-2
    ("GRS", 2, 4 * 4 * 1 * 2 * 2),       # covers 2-4
])
def test_a_motif_covers_the_contexts_the_iupac_code_says(pattern, offset, expected):
    assert len(motif_contexts(pattern, offset)) == expected


def test_every_declared_motif_covers_the_mutated_base():
    # A motif that does not span the centre describes a context, not a mutated position, and
    # counting mutations "in" it would be counting the wrong event.
    for name, pattern, offset, _kind in MOTIFS:
        contexts = motif_contexts(pattern, offset)
        assert contexts, name


def test_a_motif_that_misses_the_mutated_base_is_refused():
    with pytest.raises(ValueError, match="mutated base"):
        motif_contexts("AC", 0)          # covers 0-1, centre is 2


def test_a_motif_that_overruns_the_kmer_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        motif_contexts("ACGTAC", 0)


def test_wrcy_and_rgyw_are_the_same_event_from_two_strands():
    def revcomp(s):
        return s[::-1].translate(str.maketrans("ACGT", "TGCA"))
    assert {revcomp(c) for c in motif_contexts("WRCY", 0)} == set(motif_contexts("RGYW", 1))


# ------------------------------------------------------------------- fitting

def test_a_context_mutating_twice_as_often_gets_twice_the_mutability():
    # Two contexts with equal opportunity, one mutated twice as often. The ratio of fitted
    # mutabilities is the ratio of rates, whatever the normalisation does to their scale.
    # germ indices:   0 AAA 3 CCC 6 GGG 9 TTT 12 AAA 15 CCC 18 GGG 21 TTT
    # Context CGGGT sits at index 7 AND index 19, so it draws 2 opportunities per sequence;
    # GTTTA sits at index 10 only, because index 22's window runs off the end. Six sequences
    # therefore give 12 and 6 opportunities. Four mutations against one then put the rates at
    # 4/12 and 1/6 -- a factor of exactly two.
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    assert germ[5:10] == "CGGGT" and germ[17:22] == "CGGGT" and germ[8:13] == "GTTTA"
    pairs = [(germ, germ) for _ in range(6)]
    for i in range(4):
        hot = list(germ); hot[7] = "A"
        pairs[i] = ("".join(hot), germ)
    cold = list(germ); cold[10] = "C"
    pairs[4] = ("".join(cold), germ)
    t = profile(frame(pairs), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    w = m.weights()
    assert m.mutability.filter(pl.col("context_5mer") == "CGGGT")["n_opportunities"].item() == 12
    assert m.mutability.filter(pl.col("context_5mer") == "GTTTA")["n_opportunities"].item() == 6
    assert w["CGGGT"] == pytest.approx(2 * w["GTTTA"])


def test_mutability_is_normalised_to_an_opportunity_weighted_mean_of_one():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    obs = list(germ); obs[7] = "A"; obs[13] = "G"
    t = profile(frame([("".join(obs), germ), (germ, germ)]), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    d = m.mutability.drop_nulls("mutability")
    mass = (d["mutability"] * d["n_opportunities"]).sum()
    assert mass == pytest.approx(d["n_opportunities"].sum())


def test_a_context_with_no_opportunity_has_a_null_mutability_not_a_zero():
    # Zero is a measurement; this is an absence. An expected count built on a fabricated zero is
    # silently too low, and nothing downstream could tell the two apart.
    germ = "AAACCCGGGTTT"
    t = profile(frame([(germ, germ)]), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    unseen = m.mutability.filter(pl.col("n_opportunities") == 0)
    assert unseen.height > 0
    assert unseen["mutability"].null_count() == unseen.height
    assert m.coverage() < 1.0


def test_the_synonymous_denominator_weights_by_how_many_alternatives_are_silent():
    # Leucine CTN is four-fold degenerate at position 3 (3 synonymous alternatives) while its
    # position 1 has one (TTA/CTA). Methionine ATG has none anywhere. The weighted denominator
    # must see those as 1.0, 1/3 and 0 of an opportunity -- a flat denominator sees 1, 1, 1.
    germ = "CTGATGCTGATG"
    t = profile(frame([(germ, germ)]), regions=None)
    opp = t["opportunities"]
    by_pos = dict(zip(opp["position"].to_list(), opp["n_synonymous"].to_list()))
    assert by_pos[3] == 3            # CTG third position, four-fold degenerate
    assert by_pos[4] == 0            # ATG, Met has a single codon
    assert by_pos[5] == 0
    assert by_pos[6] == 0


def test_substitution_probabilities_sum_to_one_within_each_context():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    rows = []
    for i, pos in enumerate((7, 8, 19, 20)):
        obs = list(germ); obs[pos] = {"G": "A", "T": "C"}[germ[pos]]
        rows.append(("".join(obs), germ))
    t = profile(frame(rows), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    totals = m.substitution.group_by("context_5mer").agg(pl.col("probability").sum())
    assert all(abs(v - 1.0) < 1e-12 for v in totals["probability"].to_list())


def test_a_substitution_never_goes_to_the_germline_base():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    obs = list(germ); obs[7] = "A"
    t = profile(frame([("".join(obs), germ)]), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    for ctx, to in zip(m.substitution["context_5mer"], m.substitution["to_base"]):
        assert to != ctx[KMER // 2]


def test_weights_attach_to_positions_and_an_uncovered_context_is_null():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    obs = list(germ); obs[7] = "A"
    t = profile(frame([("".join(obs), germ)]), regions=None)
    model = TargetingModel(name="tiny",
                           mutability=pl.DataFrame({"context_5mer": ["CGGGT"],
                                                    "mutability": [2.5]}),
                           substitution=pl.DataFrame(schema={"context_5mer": pl.String,
                                                             "to_base": pl.String}))
    w = targeting_weights(t["opportunities"], model)
    covered = w.filter(pl.col("context_5mer") == "CGGGT")
    assert covered.height > 0
    assert set(covered["mutability"].to_list()) == {2.5}
    assert w.filter(pl.col("context_5mer") == "AAACC")["mutability"].null_count() > 0


# ---------------------------------------------------------------- enrichment

def test_enrichment_is_one_when_mutations_follow_opportunity():
    # Every position of a repeat mutated once: observed tracks opportunity exactly, so every
    # motif must come out at 1. A test that only checks hotspots exceed 1 would pass on a
    # function that always returned 2.
    germ = "ACGTACGTACGTACGTACGTACGT"
    rows = []
    for i in range(len(germ)):
        obs = list(germ)
        obs[i] = {"A": "C", "C": "A", "G": "T", "T": "G"}[germ[i]]
        rows.append(("".join(obs), germ))
    t = profile(frame(rows), regions=None)
    e = motif_enrichment(t)
    for ratio in e.drop_nulls("ratio")["ratio"].to_list():
        assert ratio == pytest.approx(1.0)


def test_enrichment_reports_its_denominators():
    germ = "ACGTACGTACGTACGTACGTACGT"
    obs = list(germ); obs[9] = "T"
    t = profile(frame([("".join(obs), germ)]), regions=None)
    e = motif_enrichment(t)
    assert set(e.columns) >= {"motif", "kind", "observed", "expected", "ratio",
                              "n_mutations", "n_opportunities"}
    assert e["motif"].to_list() == [m[0] for m in MOTIFS]


def test_enrichment_on_an_empty_profile_is_typed_and_empty():
    t = profile(pl.DataFrame({"sequence_id": [], "sequence_alignment": [],
                              "germline_alignment": []}, schema={"sequence_id": pl.String,
                                                                 "sequence_alignment": pl.String,
                                                                 "germline_alignment": pl.String}))
    e = motif_enrichment(t)
    assert e.height == 0
    assert e.schema["ratio"] == pl.Float64


def test_the_denominator_weight_reaches_the_denominator_only():
    # A knob must do what it is named. `weight_denominator` must not change which mutations are
    # counted -- only what they are divided by -- or the two fits would not be comparable, which
    # is the whole reason the flag exists.
    germ = "CTGATGCTGATGCTGATGCTGATG"
    obs = list(germ); obs[2] = "A"                  # CTG -> CTA, synonymous (Leu)
    t = profile(frame([("".join(obs), germ)]), regions=None)
    weighted = fit_targeting(t, synonymous_only=True, weight_denominator=True)
    flat = fit_targeting(t, synonymous_only=True, weight_denominator=False)
    assert weighted.n_mutations == flat.n_mutations
    assert weighted.mutability["n_mutations"].sum() == flat.mutability["n_mutations"].sum()
    # ... and it must actually change the denominator, or the test could not fail.
    assert weighted.mutability["n_opportunities"].sum() < flat.mutability["n_opportunities"].sum()
    assert weighted.source == "fitted:synonymous-weighted"
    assert flat.source == "fitted:synonymous-flat"


def test_the_weight_is_not_applied_when_every_substitution_counts():
    germ = "CTGATGCTGATGCTGATGCTGATG"
    obs = list(germ); obs[2] = "A"
    t = profile(frame([("".join(obs), germ)]), regions=None)
    a = fit_targeting(t, synonymous_only=False, weight_denominator=True)
    b = fit_targeting(t, synonymous_only=False, weight_denominator=False)
    assert a.mutability["n_opportunities"].sum() == b.mutability["n_opportunities"].sum()
    assert a.source == "fitted:all-mutations"


def test_a_published_table_marking_missing_contexts_na_reads_as_null(tmp_path):
    """Published 5-mer tables write an unobservable context as ``NA``.

    Mutability is already a nullable column -- null means nothing was observable there -- so NA
    is that value, not a parse failure. Before this, polars failed the whole read on the first
    one, which made the canonical published model unloadable.
    """
    path = tmp_path / "mut.tsv"
    path.write_text("context_5mer\tmutability\nAAAAA\t0.0018\nAAAAC\tNA\nAAAAG\t0.0021\n")
    model = load_targeting(str(path), name="published")
    assert model.mutability["mutability"].null_count() == 1
    assert model.weights() == {"AAAAA": pytest.approx(0.0018), "AAAAG": pytest.approx(0.0021)}


def test_passing_a_frame_instead_of_profile_tables_is_refused_by_name():
    """The argument is `profile`'s dict, and the old failure named a column nobody asked for.

    Indexing a DataFrame with ``"mutations"`` raises ``ColumnNotFoundError: "mutations" not
    found``, which reads as a schema problem in the caller's own data rather than a wrong
    argument. Found by calling the public API end to end as a new user would.
    """
    from vdjtools.lineage.mutations import profile_summary
    from vdjtools.lineage.read import apply_genotype_mask, genotype_candidates
    from vdjtools.lineage.selection import selection
    from vdjtools.lineage.targeting import motif_enrichment

    df = pl.DataFrame({"sequence_id": ["a"], "sequence_alignment": ["ACG"],
                       "germline_alignment": ["ACG"]})
    one = {"mutations": df}                       # a dict, but not a profile result
    for fn in (fit_targeting, motif_enrichment, profile_summary, selection,
               genotype_candidates):
        for bad in (df, one):
            with pytest.raises(TypeError, match="lineage.profile"):
                fn(bad)
    with pytest.raises(TypeError, match="lineage.profile"):
        apply_genotype_mask(df, df, calls=df)
