"""vdjtools.motif — paratope motifs and the position-weight matrices that describe them.

Three stages, each usable on its own:

1. **Discovery** (:mod:`~vdjtools.motif.graph`, :mod:`~vdjtools.motif.cluster`,
   :mod:`~vdjtools.motif.pipeline`) — prefilter a repertoire with the TCRnet neighbourhood
   enrichment test, build the V/J-partitioned similarity graph over the survivors, and group it
   into paratope motifs. :mod:`~vdjtools.motif.presets` names the stringency levels.
2. **Statistics** (:mod:`~vdjtools.motif.pwm`) — embed each paratope motif's members into a common
   column frame, estimate the foreground and a V/J/length-matched background, and turn the pair
   into information-content and background-subtracted (selection) letter heights.
3. **Rendering** (:mod:`~vdjtools.motif.plot`) — sequence logos and the gallery.

:mod:`~vdjtools.motif.vdjdb` reads and writes VDJdb's shipped ``motif_pwms.txt`` /
``cluster_members.txt`` dialect, so a motif computed here can be compared against the published one,
and :mod:`~vdjtools.motif.enrich` tests whether a sample's VDJdb annotation is enriched against a
control repertoire -- per epitope, per VDJdb motif cluster, or for the donor's own HLA. Counting
matches is not a result; a hit list has to be tested before it can be read.

Names are re-exported lazily: ``import vdjtools.motif`` costs nothing, and matplotlib is only
imported when a plotting function is actually called.
"""
from __future__ import annotations

_EXPORTS = {
    "edges": "graph",
    "communities": "cluster",
    "MotifPreset": "presets",
    "PRESETS": "presets",
    "get": "presets",
    "params": "presets",
    "table": "presets",
    "discover": "pipeline",
    "discover_cohort": "pipeline",
    "summarize": "pipeline",
    "load_control": "pipeline",
    "motif_frame": "pwm",
    "frame_scan": "pwm",
    "frame_depth": "pwm",
    "motif_pwm": "pwm",
    "motif_logo": "pwm",
    "motif_columns": "pwm",
    "motif_scores": "pwm",
    "germline_source": "pwm",
    "infer_boundaries": "pwm",
    "annotate": "enrich",
    "collapse_families": "enrich",
    "epitope_enrichment": "enrich",
    "hla_enrichment": "enrich",
    "parse_hla": "enrich",
    "hla_expr": "enrich",
    "load_cluster_members": "vdjdb",
    "from_vdjdb_pwm": "vdjdb",
    "to_vdjdb_pwm": "vdjdb",
    "plot_logo": "plot",
    "plot_motif_panel": "plot",
    "plot_motif_gallery": "plot",
    "plot_graph": "plot",
    "plot_motif_tree": "plot",
    "graph_layout": "plot",
    "motif_distance": "plot",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f".{mod}", __name__), name)


def __dir__() -> list[str]:
    return __all__
