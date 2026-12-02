"""Helper module (not run directly): figure style and shared helpers for scripts/06_paper_figures.py.

Figures are drawn at a comfortable size and then resized to their printed width (PRD revtex: one
column 3.4 in, text width 7.0 in), with fonts set by role (print_size), so LaTeX includes them at
width=\\linewidth with no rescaling.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter, NullLocator  # noqa: E402

BLUE, PINK, INK, GRAY = "#2a78d6", "#c2185b", "#1a1a1a", "#8a8984"   # DR4 blue, DR5 pink
FEH = r"$[\mathrm{M/H}]$"
LABELS = {"alpha": r"$\alpha$", "m0": r"$m_0\ [M_\odot]$",
          "beta": r"$\beta\ [M_\odot\,\mathrm{dex}^{-1}]$", "m_cap": r"$m_\mathrm{cap}\ [M_\odot]$"}
P90 = (5.0, 50.0, 95.0)                   # every interval is the central 90%
COLUMN, TEXTWIDTH = 3.4, 7.0              # inches
FONT = {"tick": 7.5, "label": 9.0, "legend": 7.5, "text": 8.0}   # pt, printed

# COSMIC prescriptions: labels from the COSMIC v4.3 documentation. pisn -5 (weak pulsations) is
# left out of the figures: it has no published reference.
COSMIC_SHORT = {"remnant_1": "Belczynski+02", "remnant_2": "Belczynski+08",
                "delayed": "delayed (Fryer+12)", "remnant_5": "Mandel & Müller 20",
                "remnant_6": "Maltsev+25", "remnant_7": "Fryer+22",
                "wind_0": "Hurley+00", "wind_1": "Belczynski+08", "wind_2": "Vink+01, no LBV",
                "wind_5": r"Vink+01 $\times$ 0.33", "wind_6": "Björklund+23", "wind_7": "Krtička+24",
                "pisn_0": "no pulsations", "pisn_-1": "Spera & Mapelli 17", "pisn_-3": "Woosley 19",
                "pisn_-4": "Renzo+22", "pisn_-5": "Belczynski weak"}
DROPPED = {"pisn_-5"}
CURVE_COLORS = ("#1baf7a", "#e8a33d", "#7a5c3a", "#7b5ea7", "#8c8c00", "#5b6770")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.8, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})

# rc settings for figures drawn directly at print size (the COSMIC comparison figures)
PRINT_RC = {"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
            "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
            "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6}


def half90(samples):
    """90% half-width of each catalog's posterior, per parameter."""
    lo, hi = np.percentile(samples, (P90[0], P90[2]), axis=-2)
    return (hi - lo) / 2


def log_axis_ticks(ax, axis, ticks):
    """Plain-number labels at the given ticks on a log axis."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_ticks(ticks)
    a.set_ticklabels([f"{t:g}" for t in ticks])
    a.set_minor_formatter(NullFormatter())


def print_size(fig, width):
    """Resize fig to the printed width (same aspect ratio) and set fonts and lines for print."""
    w0, h0 = fig.get_size_inches()
    scale = width / w0
    fig.set_size_inches(width, h0 * scale)
    for t in fig.findobj(Text):
        t.set_fontsize(FONT["text"])
    for ax in fig.axes:
        for t in ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"):
            t.set_fontsize(FONT["tick"])
        ax.xaxis.label.set_fontsize(FONT["label"])
        ax.yaxis.label.set_fontsize(FONT["label"])
        ax.title.set_fontsize(FONT["label"])
        ax.tick_params(labelsize=FONT["tick"])
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                t.set_fontsize(FONT["legend"])
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontsize(FONT["legend"])
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(FONT["label"])
    thin = float(np.clip(scale * 1.6, 0.55, 1.0))
    for ln in fig.findobj(Line2D):
        ln.set_linewidth(ln.get_linewidth() * thin)
        ln.set_markersize(ln.get_markersize() * thin)
    for ax in fig.axes:
        ax.tick_params(which="major", length=3, width=0.6)
        ax.tick_params(which="minor", length=1.6, width=0.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    for coll in fig.findobj(lambda o: hasattr(o, "set_linewidths") and hasattr(o, "get_linewidths")):
        try:
            coll.set_linewidths([lw * thin for lw in coll.get_linewidths()])
        except Exception:
            pass


def small_legend(fig):
    """Figure legend tucked into the top right corner."""
    for leg in fig.legends:
        leg.set_bbox_to_anchor((0.99, 0.99), transform=fig.transFigure)


def corner_style(fig, tick=6.0, label=7.5, n_ticks=3, border=1.1):
    """Print look for a corner plot in one column: small unrotated tick labels, at most n_ticks
    per axis (none at the panel edges), smaller axis labels, thicker panel borders."""
    for ax in fig.axes:
        if not ax.get_frame_on():          # empty upper-triangle panels
            continue
        for sp in ax.spines.values():
            sp.set_linewidth(border)
        ax.xaxis.set_major_locator(MaxNLocator(n_ticks, prune="both"))
        if ax.get_yticklabels() and any(t.get_text() for t in ax.get_yticklabels()):
            ax.yaxis.set_major_locator(MaxNLocator(n_ticks, prune="both"))
        ax.tick_params(labelsize=tick, pad=1.5)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_rotation(0)
        ax.xaxis.label.set_fontsize(label)
        ax.yaxis.label.set_fontsize(label)
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontsize(label)


def no_minor_ticks(fig):
    for ax in fig.axes:
        ax.tick_params(which="both", top=False, right=False)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
