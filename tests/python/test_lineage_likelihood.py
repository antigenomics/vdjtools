"""The clonal likelihood ratio: what it is made of, and what it refuses.

The ratio is three :func:`~vdjtools.model.weighted.pgen_weighted` calls and no new mathematics,
so the tests that matter here are the identities that say so -- the joint really is the
elementwise product, the batch really is the loop -- plus the refusals that keep a measurement
from being replaced by a default.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from vdjtools.lineage import (junction_log_lr, lr_pairs, markov_threshold,
                             sequence_distances, templated_log_lr,
                             templated_log_lr_pairs)
from vdjtools.model import load_bundled, pgen_weighted, substitution_weights
from vdjtools.model.generate import generate

BASES = "ACGT"


def _pool(locus: str = "IGH", n: int = 2000, seed: int = 2):
    model = load_bundled(locus)
    by_length: dict[int, list] = {}
    for row in generate(model, n, productive_only=True, seed=seed).iter_rows(named=True):
        junction = row["junction_nt"]
        if len(junction) % 3 or set(junction) - set(BASES):
            continue
        by_length.setdefault(len(junction), []).append(
            (junction, row["v_call"], row["j_call"])
        )
    length = max(by_length, key=lambda k: len(by_length[k]))
    return model, length, by_length[length]


def _mutate(rng, junction: str, k: int) -> str:
    out = list(junction)
    for position in rng.choice(len(junction), size=k, replace=False):
        out[position] = rng.choice([b for b in BASES if b != out[position]])
    return "".join(out)


def test_the_threshold_depends_on_the_search_and_nothing_else():
    """Markov's inequality on a ratio whose null expectation is 1 -- no prevalence is fitted."""
    assert markov_threshold(1000, 0.05) == pytest.approx(
        math.log(1000 * 999 / 2) - math.log(0.05)
    )
    assert markov_threshold(10_000) > markov_threshold(1000)   # a wider search demands more
    assert markov_threshold(1000, 0.01) > markov_threshold(1000, 0.05)
    with pytest.raises(ValueError):
        markov_threshold(1)
    with pytest.raises(ValueError):
        markov_threshold(100, alpha=0.0)


def test_the_joint_term_is_the_elementwise_product_of_the_two_emission_matrices():
    """One shared ancestor earns the product of the weights each sequence gives it."""
    model, length, pool = _pool()
    rng = np.random.default_rng(0)
    ancestor, v_call, j_call = pool[0]
    a, b = _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4)
    wa = substitution_weights(a, 3 / length, 1.0)
    wb = substitution_weights(b, 4 / length, 1.0)
    expected = (
        math.log(pgen_weighted(model, wa * wb, v_call, j_call))
        - math.log(pgen_weighted(model, wa, v_call, j_call))
        - math.log(pgen_weighted(model, wb, v_call, j_call))
    )
    got = junction_log_lr(
        model, a, b, distance_a=3 / length, distance_b=4 / length, kappa=1.0, v=v_call, j=j_call
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_clonal_pairs_clear_the_threshold_and_unrelated_ones_do_not():
    # At alpha = 0.05, so that this pins the ORDERING. The tighter default costs recall and the
    # test below pins that cost rather than letting this one hide it.
    model, length, pool = _pool()
    rng = np.random.default_rng(1)
    threshold = markov_threshold(1000, 0.05)
    clonal, unrelated = [], []
    for k in range(8):
        ancestor, v_call, j_call = pool[k]
        clonal.append(junction_log_lr(
            model, _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4),
            distance_a=3 / length, distance_b=4 / length, kappa=1.0, v=v_call, j=j_call,
        ))
        a, b = pool[2 * k][0], pool[2 * k + 1][0]
        unrelated.append(junction_log_lr(
            model, _mutate(rng, a, 3), _mutate(rng, b, 4),
            distance_a=3 / length, distance_b=4 / length, kappa=1.0,
        ))
    assert min(clonal) > threshold > max(unrelated)
    # The library default is tighter, and what it buys is paid for in recall: one of these eight
    # clonal pairs (17.60 nats) falls below it. Nothing here moves it back.
    assert markov_threshold(1000) > threshold
    assert sum(x > markov_threshold(1000) for x in clonal) == 7


def test_the_batch_is_the_per_pair_loop():
    model, length, pool = _pool()
    rng = np.random.default_rng(5)
    ancestor, v_call, j_call = pool[0]
    junctions = [_mutate(rng, ancestor, k) for k in (2, 3, 4)] + [pool[1][0]]
    distances = [2 / length, 3 / length, 4 / length, 3 / length]
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3)]
    batched = lr_pairs(model, junctions, distances, pairs, v=v_call, j=j_call, kappa=1.0)
    loop = [
        junction_log_lr(model, junctions[a], junctions[b], distance_a=distances[a],
                        distance_b=distances[b], kappa=1.0, v=v_call, j=j_call)
        for a, b in pairs
    ]
    assert batched == pytest.approx(loop, rel=1e-12)
    assert batched[3] < min(batched[:3])  # the unrelated member scores lowest


def test_the_templated_batch_is_the_per_pair_loop():
    """The junction term had this guard and the templated one did not, so two independent
    implementations of the same integral went unchecked against each other. They are written
    differently on purpose -- the scalar builds (n, 4, 4) step matrices, the batch picks the
    three K80 parts by relation -- which is exactly why only a test says they agree."""
    rng = np.random.default_rng(11)
    bases = list("ACGT")
    width = 120
    germline = "".join(rng.choice(bases, width))

    def mutate(k):
        out = list(germline)
        for position in rng.choice(width, k, replace=False):
            out[position] = rng.choice(bases)
        return "".join(out)

    sequences = [mutate(k) for k in (5, 8, 12, 3)]
    distances = [sum(x != y for x, y in zip(germline, s)) / width for s in sequences]
    pairs = [(0, 1), (0, 2), (1, 3), (2, 3)]
    batched = templated_log_lr_pairs(
        [germline] * len(sequences), sequences, distances, pairs, kappa=1.9)
    loop = [
        templated_log_lr(germline, sequences[a], sequences[b], distance_a=distances[a],
                         distance_b=distances[b], kappa=1.9)
        for a, b in pairs
    ]
    assert batched == pytest.approx(loop, abs=1e-12)


def test_a_mismatch_no_measured_distance_explains_is_no_evidence_in_either_form(recwarn):
    """A sequence measured at distance 0 that still carries a mismatch -- the mutation sits
    outside the window the distance was measured over, or a base was misread -- leaves the shared
    branch nowhere to live. Both forms answer 0, and neither raises or warns. The scalar used to
    raise here while the batch returned 0, so the documented per-pair entry point failed on input
    the family builder handled."""
    germline = "ACGT" * 20
    a = germline[:79] + "G" + germline[80:]
    b = a
    assert templated_log_lr(germline, a, b, distance_a=0.0, distance_b=0.0, kappa=1.9) == 0.0
    batched = templated_log_lr_pairs([germline] * 2, [a, b], [0.0, 0.0], [(0, 1)], kappa=1.9)
    assert batched.tolist() == [0.0]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_unequal_junction_lengths_are_refused_rather_than_padded():
    """One shared ancestor has one length; silently aligning two is an indel model nobody asked
    for. ``_pair_rows``-style bucketing is the caller's job."""
    model, _, pool = _pool()
    with pytest.raises(ValueError, match="one junction length"):
        junction_log_lr(model, pool[0][0], pool[0][0][:-3], distance_a=0.01, distance_b=0.01, kappa=1.0)


def test_a_missing_distance_is_refused_rather_than_defaulted():
    model, length, pool = _pool()
    with pytest.raises(ValueError, match="measured distance"):
        junction_log_lr(model, pool[0][0], pool[0][0], distance_a=0.01, distance_b=None, kappa=1.0)


def test_sequence_distances_are_measured_per_sequence_and_null_when_nothing_is_callable():
    frame = pl.DataFrame({
        "sequence_id": ["clean", "mutated", "blank"],
        "sequence_alignment": ["ACGTACGTAC", "ACCTACGTTC", "NNNNNNNNNN"],
        "germline_alignment": ["ACGTACGTAC", "ACGTACGTAC", "ACGTACGTAC"],
    })
    out = sequence_distances(frame).sort("sequence_id")
    by_id = dict(zip(out["sequence_id"], out["distance"]))
    assert by_id["clean"] == 0.0
    assert by_id["mutated"] == pytest.approx(0.2)
    assert by_id["blank"] is None


def test_the_templated_term_is_exactly_zero_when_nothing_is_shared_to_share():
    """At ``t0 = 0`` the clonal and independent models coincide, so a pair with no departure
    from germline earns nothing -- not a small positive number."""
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    assert templated_log_lr(germline, germline, germline,
                            distance_a=0.0, distance_b=0.0, kappa=1.0) == 0.0


def test_shared_mutations_are_evidence_and_private_ones_are_not():
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    shared = list(germline)
    for position in (5, 20, 41, 70):
        shared[position] = "T" if shared[position] != "T" else "A"
    a, b = list(shared), list(shared)
    for position in (11, 33):
        a[position] = "G" if a[position] != "G" else "C"
    for position in (55, 77):
        b[position] = "G" if b[position] != "G" else "C"
    distance = 6 / len(germline)
    together = templated_log_lr(germline, "".join(a), "".join(b),
                                distance_a=distance, distance_b=distance, kappa=1.0)

    apart_a, apart_b = list(germline), list(germline)
    for position in (3, 17, 29, 44, 61, 88):
        apart_a[position] = "T" if apart_a[position] != "T" else "A"
    for position in (8, 24, 37, 52, 66, 91):
        apart_b[position] = "T" if apart_b[position] != "T" else "A"
    separately = templated_log_lr(germline, "".join(apart_a), "".join(apart_b),
                                  distance_a=distance, distance_b=distance, kappa=1.0)
    assert together > 0.0 > separately
    assert together - separately > 10.0  # same mutation count, opposite verdicts


def test_a_rate_multiplier_cannot_manufacture_evidence_where_there_is_none():
    """Targeting scales every branch at a position, so it cannot break the ``t0 = 0`` identity."""
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    rng = np.random.default_rng(7)
    rates = rng.uniform(0.2, 5.0, len(germline))
    assert templated_log_lr(germline, germline, germline, distance_a=0.0, distance_b=0.0, kappa=1.0,
                            rates=rates) == 0.0


def test_unreadable_positions_contribute_nothing_rather_than_a_guess():
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    a = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    masked = "NNNNACGTACGTACGTACGTACGTACGTACGT"
    trimmed = germline[4:]
    assert templated_log_lr(germline, masked, masked, distance_a=0.01, distance_b=0.01, kappa=1.0) == \
        templated_log_lr(trimmed, a[4:], a[4:], distance_a=0.01, distance_b=0.01, kappa=1.0)


def test_an_alignment_whose_rows_disagree_about_length_is_refused():
    from vdjtools.lineage.likelihood import templated_log_lr

    with pytest.raises(ValueError, match="one alignment"):
        templated_log_lr("ACGT", "ACG", "ACGT", distance_a=0.01, distance_b=0.01, kappa=1.0)


def test_the_two_halves_add_and_either_can_stand_alone():
    """No position enters both halves, so the whole log ratio is their sum."""
    from vdjtools.lineage import clonal_log_lr
    from vdjtools.lineage.likelihood import templated_log_lr

    model, length, pool = _pool()
    rng = np.random.default_rng(11)
    ancestor, v_call, j_call = pool[0]
    a, b = _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4)
    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    ta, tb = list(germline), list(germline)
    for position in (5, 20, 41):
        ta[position] = tb[position] = "T" if germline[position] != "T" else "A"
    distances = dict(distance_a=3 / length, distance_b=4 / length, kappa=1.0)

    junction_only = clonal_log_lr(model, a, b, v=v_call, j=j_call, **distances)
    both = clonal_log_lr(model, a, b, v=v_call, j=j_call, germline=germline,
                         templated_a="".join(ta), templated_b="".join(tb), **distances)
    templated = templated_log_lr(germline, "".join(ta), "".join(tb), **distances)
    assert both == pytest.approx(junction_only + templated, rel=1e-12)
    assert templated > 0.0


def test_a_half_supplied_templated_alignment_is_refused():
    from vdjtools.lineage import clonal_log_lr

    model, length, pool = _pool()
    with pytest.raises(ValueError, match="all three"):
        clonal_log_lr(model, pool[0][0], pool[0][0], distance_a=0.01, distance_b=0.01, kappa=1.0,
                      germline="ACGT")


def test_kappa_is_the_rate_ratio_and_recovers_the_one_that_generated_the_data():
    """Not the count ratio, which is one half when nothing is biased."""
    from vdjtools.lineage import estimate_kappa
    from vdjtools.model.weighted import _k80_parts

    for kappa in (1.0, 3.7):
        sites = 1_000_000
        _, transition, transversion = _k80_parts(0.1, kappa)
        table = pl.DataFrame({
            "callable": [sites], "n_transitions": [round(sites * float(transition))],
            "n_mutations": [round(sites * float(transition + 2 * transversion))],
        })
        assert estimate_kappa(table) == pytest.approx(kappa, rel=1e-3)
    # Not a refusal at small counts any more: the pseudocount defines it. See the test below.
    assert estimate_kappa(
        pl.DataFrame({"callable": [100], "n_transitions": [3], "n_mutations": [3]})) > 1.0
    # A large unbiased sample is not moved by the prior.
    big = pl.DataFrame({"callable": [10 ** 7], "n_transitions": [100_000],
                        "n_mutations": [300_000]})
    assert estimate_kappa(big) == pytest.approx(estimate_kappa(big, pseudocount=0.0), rel=1e-4)


def test_the_automatic_screen_widens_with_mutation_and_never_drops_an_identical_pair():
    from vdjtools.lineage import screen_limits

    limits = screen_limits(np.array([0.0, 0.001, 0.02, 0.1, 0.3]),
                           np.array([0.0, 0.001, 0.02, 0.1, 0.3]), 48)
    assert limits[0] == 1               # one mismatch is always admissible
    assert list(limits) == sorted(limits)
    assert limits[-1] == 24                       # capped at half of the junction


def _family_frame():
    model, length, pool = _pool()
    junction, v_call, j_call = pool[0]
    other = next(p[0] for p in pool[1:] if sum(a != b for a, b in zip(p[0], junction)) > 20)
    flipped = junction[:20] + ("A" if junction[20] != "A" else "C") + junction[21:]
    germline = "ACGT" * 60
    return model, pl.DataFrame({
        "sequence_id": ["a", "b", "c"], "junction_nt": [junction, flipped, other],
        "v_call": [v_call] * 3, "j_call": [j_call] * 3,
        "sequence_alignment": [germline] * 3, "germline_alignment": [germline] * 3,
    })


def test_the_error_floor_links_an_unmutated_pair_one_misread_base_apart():
    from vdjtools.lineage import lr_families

    model, frame = _family_frame()
    strict = lr_families(frame, model, kappa=2.0)
    assert strict["clone_id"].n_unique() == 3
    floored = lr_families(frame, model, kappa=2.0, error_rate=1e-3)
    ids = dict(zip(floored["sequence_id"], floored["clone_id"]))
    assert ids["a"] == ids["b"] != ids["c"]
    assert floored["error_rate"].to_list() == [1e-3] * 3
    per_row = lr_families(frame.with_columns(pl.lit(1e-3).alias("eps")), model, kappa=2.0,
                          error_rate="eps")
    assert per_row["clone_id"].to_list() == floored["clone_id"].to_list()


def test_the_error_floor_is_never_evidence_of_a_shared_mutation():
    from vdjtools.lineage.likelihood import templated_log_lr, templated_log_lr_pairs

    germline = "ACGT" * 60
    assert templated_log_lr(germline, germline, germline, distance_a=0.0, distance_b=0.0,
                            kappa=2.0, error_rate=0.01) == 0.0
    mutated = "C" + germline[1:]
    single = templated_log_lr(germline, mutated, mutated, distance_a=1 / 240, distance_b=1 / 240,
                              kappa=2.0, error_rate=0.01)
    batched = templated_log_lr_pairs([germline] * 2, [mutated] * 2, [1 / 240] * 2, [(0, 1)],
                                     kappa=2.0, error_rate=[0.01, 0.01])
    assert batched[0] == pytest.approx(single, rel=1e-12)


def test_the_family_builder_measures_kappa_or_refuses():
    from vdjtools.lineage import lr_families

    model, frame = _family_frame()
    measured = lr_families(frame, model)["kappa"][0]
    assert measured == pytest.approx(1.0, abs=0.02)  # nothing mutated: the prior decides it
    assert lr_families(frame, model, kappa=2.0)["kappa"].to_list() == [2.0] * 3
    with pytest.raises(ValueError, match="screen"):
        lr_families(frame, model, kappa=2.0, screen="wide")


def test_sharing_a_gene_pair_is_evidence_and_an_unknown_gene_is_summed_over():
    """Two recombinations reach one V/J pair by chance rarely, so agreeing on it counts."""
    from vdjtools.lineage import lr_families

    model, length, pool = _pool()
    junction, v_call, j_call = pool[0]
    given = junction_log_lr(model, junction, junction, distance_a=0.01, distance_b=0.01,
                            kappa=1.0, v=v_call, j=j_call)
    summed = junction_log_lr(model, junction, junction, distance_a=0.01, distance_b=0.01,
                             kappa=1.0)
    assert given > summed
    _, frame = _family_frame()
    standard = frame.rename({"junction_nt": "junction"}).with_columns(pl.lit("IGHV99-9*01").alias("v_call"))
    out = lr_families(standard, model, kappa=2.0, error_rate=1e-3)   # AIRR name, absent V gene
    assert out["clone_id"][0] == out["clone_id"][1]


def test_a_junction_the_model_cannot_generate_is_not_a_number_and_never_links():
    """0/0 is not a ratio. Real repertoires carry such junctions; the simulations do not."""
    from vdjtools.lineage import lr_families
    from vdjtools.model import weighted

    model, length, pool = _pool()
    junction, v_call, j_call = pool[0]
    frame = pl.DataFrame({
        "sequence_id": ["a", "b"], "junction_nt": [junction, junction],
        "v_call": [v_call] * 2, "j_call": [j_call] * 2,
        "sequence_alignment": ["ACGT" * 12] * 2, "germline_alignment": ["ACGT" * 12] * 2,
    })
    linked = lr_families(frame, model, kappa=1.0, error_rate=1e-3)
    assert linked["clone_id"].n_unique() == 1 and linked["n_pairs_undefined"][0] == 0

    real = weighted.pgen_weighted_batch
    # One junction the model gives no way of being generated: its marginal comes back 0.
    weighted.pgen_weighted_batch = lambda *a, **k: [
        0.0 if i == 0 and len(k.get("v_calls") or a[2] or []) == 2 else v
        for i, v in enumerate(real(*a, **k))]
    try:
        assert np.isnan(lr_pairs(model, [junction] * 2, [0.01] * 2, [(0, 1)],
                                 v=v_call, j=j_call, kappa=1.0)[0])
        out = lr_families(frame, model, kappa=1.0, error_rate=1e-3)
    finally:
        weighted.pgen_weighted_batch = real
    assert out["n_pairs_undefined"][0] == 1
    assert out["clone_id"].n_unique() == 2


def test_kappa_is_defined_at_counts_too_small_for_the_raw_form():
    """A pseudocount, so one rare substitution cannot swing the ratio or make it infinite."""
    from vdjtools.lineage import estimate_kappa
    from vdjtools.lineage.likelihood import KAPPA_PSEUDOCOUNT

    thin = pl.DataFrame({"callable": [1000], "n_transitions": [1], "n_mutations": [1]})
    value = estimate_kappa(thin)
    assert 1.0 < value < 2.0                            # finite, and shrunk toward no bias
    with pytest.raises(ValueError, match="cannot be measured"):
        estimate_kappa(thin, pseudocount=0.0)
    one_more = pl.DataFrame({"callable": [1000], "n_transitions": [2], "n_mutations": [2]})
    assert abs(estimate_kappa(one_more) - value) < 0.25  # one event does not swing it
    assert KAPPA_PSEUDOCOUNT == 5.0
    with pytest.raises(ValueError, match="zero callable sites"):
        estimate_kappa(pl.DataFrame({"callable": [0], "n_transitions": [0], "n_mutations": [0]}))


def test_two_exact_germline_reads_still_get_a_screen_window():
    from vdjtools.lineage import screen_limits

    assert screen_limits(0.0, 0.0, 48) >= 0
    assert screen_limits(1e-9, 1e-9, 48) >= 0
