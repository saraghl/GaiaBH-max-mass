"""Maximum BH mass against metallicity: the DR4 inference and two DR5 forecasts (90% bands of m_max)
against a diverse set of COSMIC prescriptions. Two panels, PRD full width (7.0 in):
(a) a pessimistic DR5 (N = 45), (b) an optimistic DR5 (N = 100); both in the 20% metal-poor scenario.

Inputs (paths relative to the repository root), besides those of fig_dr4_mmax.py:
  results/dr5_f20.npz           DR5 scan; at each N_BH the catalog with the median m_PI precision
  results/cosmic_curves.npz     heaviest COSMIC single-star BH per [M/H] (scripts/03_cosmic_curves.py);
                                every variant changes one setting of the rapid baseline

Left out as near-duplicates at the scale of the bands: the other remnant recipes (identical to the
baseline below [M/H] ~ -0.2), Spera & Mapelli 17 and Woosley 19 PISN (within ~4 Msun of the
baseline), Krticka+24 winds (like Bjorklund+23), Belczynski weak pulsations (like no PPISN).

    python dr4_fit/fig_cosmic_prescriptions.py        from the repository root

Writes fig_cosmic_prescriptions.{pdf,png} next to fig_dr4_mmax (paper's jay_plots/ folder).
"""
import numpy as np

import fig_dr4_mmax as base                      # sets rcParams, paths and the band helpers
from fig_dr4_mmax import BLUE, CODE, INK, OUT, PINK, X, plt

CURVES = CODE / "results" / "cosmic_curves.npz"
# name: (legend label, colour, linestyle); winds warm/green, pair instability purple
SHOWN = {
    "baseline": (r"\texttt{COSMIC} reference (rapid)", INK, "-"),
    "delayed":  (r"delayed remnants (Fryer+12)", "#8a8a8a", (0, (3, 1.2))),
    "wind_2":   (r"Vink winds, no LBV", "#1b9e77", (0, (1, 1))),
    "wind_5":   (r"Vink+LBV winds $\times\,0.33$", "#e66101", (0, (6, 1.5, 1, 1.5))),
    "wind_6":   (r"Bj\"orklund+23 winds", "#c49a00", (0, (5, 1.5))),
    "wind_1":   (r"StarTrack winds", "#a50f15", (0, (1.2, 1.2))),
    "wind_0":   (r"Hurley+00 winds", "#8c510a", (0, (4, 1.2, 1, 1.2, 1, 1.2))),
    "pisn_-4":  (r"Renzo+22 PPISN", "#6a3d9a", (0, (5, 1.5, 1.2, 1.5))),
    "pisn_0":   (r"no PPISN", "#a184c9", (0, (8, 2))),
}


def dr5_samples(n):
    scan = np.load(CODE / "results" / f"{base.DR5_RUN}.npz")
    return scan["samples"][base.pick_mock(scan, n)]


def main():
    t = base.dr4_bhs()
    lo4, _, hi4 = base.mmax_band(np.load(base.DR4_FIT)["samples"])
    cc = np.load(CURVES)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True, layout="constrained")
    for ax, n, tag in zip(axes, base.DR5_NS, ("(a)", "(b)")):
        lo5, _, hi5 = base.mmax_band(dr5_samples(n))
        h4 = ax.fill_between(X, lo4, hi4, color=BLUE, alpha=0.16, lw=0, zorder=1)
        h5 = ax.fill_between(X, lo5, hi5, color=PINK, alpha=0.28, lw=0, zorder=1.1)
        f = t[t.fitted]
        base.shade_excluded(ax, t)
        hbh = ax.errorbar(f.feh, f.m_bh, yerr=[f.m_bh_lo, f.m_bh_hi], fmt="o", ms=2.6, color=BLUE,
                          mec=INK, mew=0.35, elinewidth=0.5, capsize=0, alpha=0.8, zorder=4)
        lines = [ax.plot(cc["feh"], cc[f"max_{k}"], color=c, ls=ls, lw=1.4 if k == "baseline" else 1.0,
                         zorder=3.5 if k == "baseline" else 3)[0] for k, (_, c, ls) in SHOWN.items()]
        ax.text(0.97, 0.95, rf"{tag} DR5, $N_\mathrm{{BH}}={n}$", transform=ax.transAxes, ha="right", va="top",
                fontsize=9)
        ax.set(xlabel=r"$[\mathrm{M/H}]$", xlim=base.XLIM, ylim=(0, 85))
    axes[0].set_ylabel(r"$m_\mathrm{BH}\ [M_\odot]$")

    # 4 columns filled column by column: data and bands in the first, COSMIC curves in the others
    handles = [hbh, h4, h5] + lines
    labels = ["Gaia DR4 BHs", r"DR4: $m_\mathrm{max}$, 90\%",
              r"DR5 forecast: $m_\mathrm{max}$, 90\%"] + [v[0] for v in SHOWN.values()]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, handlelength=2.8,
               labelspacing=0.3, columnspacing=1.4)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"fig_cosmic_prescriptions.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    print(f"Saved {OUT / 'fig_cosmic_prescriptions.pdf'}")


if __name__ == "__main__":
    main()
