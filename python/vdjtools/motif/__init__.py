"""vdjtools.motif — metaclonotypes and the position-weight matrices that describe them.

Three stages, each usable on its own:

1. **Discovery** (:mod:`~vdjtools.motif.graph`, :mod:`~vdjtools.motif.cluster`,
   :mod:`~vdjtools.motif.pipeline`) — prefilter a repertoire with the TCRnet neighbourhood
   enrichment test, build the V/J-partitioned similarity graph over the survivors, and group it
   into metaclonotypes. :mod:`~vdjtools.motif.presets` names the stringency levels.
2. **Statistics** (:mod:`~vdjtools.motif.pwm`) — embed each metaclonotype's members into a common
   column frame, estimate the foreground and a V/J/length-matched background, and turn the pair
   into information-content and background-subtracted (selection) letter heights.
3. **Rendering** (:mod:`~vdjtools.motif.plot`) — sequence logos and the gallery.

:mod:`~vdjtools.motif.vdjdb` reads and writes VDJdb's shipped ``motif_pwms.txt`` /
``cluster_members.txt`` dialect, so a motif computed here can be compared against the published one.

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
    "load_cluster_members": "vdjdb",
    "from_vdjdb_pwm": "vdjdb",
    "to_vdjdb_pwm": "vdjdb",
    "plot_logo": "plot",
    "plot_motif_panel": "plot",
    "plot_motif_gallery": "plot",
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
