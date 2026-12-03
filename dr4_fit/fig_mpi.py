"""The pair-instability limit m_PI (m_cap): Gaia DR4 and the DR5 forecasts in each metal-poor
scenario, against the COSMIC prescriptions and the literature. PRD full width (7.0 in).

Left: 90% intervals on m_PI from the DR4 fit and from the DR5 scans at N_BH = 45, 100, 300 (bold:
the catalog with the median interval width; thin: the other catalogs). Right: the COSMIC
prescriptions (heaviest BH at [M/H] <= 0) and gravitational-wave measurements of the lower edge of
the pair-instability gap. Grey band: the edge for the 12C(alpha,gamma)16O rate within its 1 sigma
uncertainty; right axis: the rate offset sigma_C12 at the edge masses quoted by Farmer+19/20
(approximate: they publish no fit of the edge against the rate).

Literature (verified against the papers' text, 2026-12-03):
  Farmer+19 (arXiv:1910.12874): +1 sigma -> 40 Msun, -1 sigma -> 56 Msun (abstract; 58 in Sec. V.4)
  Farmer+20 (arXiv:2006.06678): 46 Msun at the median rate, ~95 Msun at -3 sigma (App. B);
            first 10 BBHs: edge 42-44 Msun, 90% about +-10 Msun (Sec. V)
  Antonini+25 (arXiv:2509.04637): GWTC-4 transition mass 44.3 +5.9 -3.5 Msun (level not stated),
            interpreted as the gap edge; S300 = 268 +195 -116 keV b (90%)

    python dr4_fit/fig_mpi.py           Writes fig_mpi.{pdf,png} next to fig_dr4_mmax.
"""
import numpy as np

import fig_dr4_mmax as base                      # rcParams, paths, pick_mock
from fig_dr4_mmax import BLUE, CODE, INK, OUT, plt

RES = CODE / "results"
FRESH = RES / "logs" / "feh0" / "run.sh"         # scans older than the [M/H] <= 0 reruns are skipped
SCEN = [("dr5", r"0.5\%" "\n" r"(unaltered)"), ("dr5_f10", r"10\%"), ("dr5_f20", r"20\%"), ("dr5_f30", r"30\%"),
        ("dr5_f50", r"50\%")]
NS = (45, 100, 300)
NCOL = {45: "#e07b00", 100: "#c2185b", 300: "#6a3d9a"}
PRIOR = (30.0, 100.0)
COSMIC = [("baseline", None), ("pisn_-3", None), ("pisn_-1", None), ("pisn_-4", "Renzo+22"),
          ("pisn_0", "no PPISN")]
COSMIC_GROUP = r"Marchant+19 (ref.)," "\n" r"Woosley 19," "\n" r"Spera \& Mapelli 17"
SIGMA_TICKS = {40.0: "+1", 46.0: "0", 56.0: "-1", 95.0: "-3"}
CO_BAND = (40.0, 56.0)


def q(samples):
    return np.percentile(np.asarray(samples, float)[:, 3], (5, 50, 95))


def interval(ax, x, lo, med, hi, color, lw, ms, alpha=1.0, z=3):
    ax.plot([x, x], [lo, hi], color=color, lw=lw, alpha=alpha, solid_capstyle="butt", zorder=z)
    if ms:
        ax.plot(x, med, "o", ms=ms, color=color, mec="white", mew=0.4, zorder=z + 0.1)


def main():
    fig, ax = plt.subplots(figsize=(7.0, 3.2), layout="constrained")
    ax.axhspan(*CO_BAND, color="0.88", lw=0, zorder=0)
    ax.axhspan(PRIOR[1] - 0.01, 105, color="none")
    cap = base.load_config()["truth"]["m_cap"]

    # DR4
    x, ticks, labels = 0.0, [], []
    lo, med, hi = q(np.load(base.DR4_FIT)["samples"])
    interval(ax, x, lo, med, hi, BLUE, 2.4, 3.6, z=4)
    ticks.append(x); labels.append(r"\textbf{DR4}" "\n" r"$N_\mathrm{BH}=19$")

    # DR5 scenarios
    x += 1.2
    for run, lab in SCEN:
        f = RES / f"{run}.npz"
        if not f.exists() or f.stat().st_mtime < FRESH.stat().st_mtime:
            print(f"skipped {run}: not yet rerun with [M/H] <= 0")
            continue
        sc = np.load(f)
        for j, n in enumerate(NS):
            xn = x + (j - 1) * 0.32
            idx = np.flatnonzero(sc["n_detected"] == n)
            best = base.pick_mock(sc, n)
            for k, i in enumerate(idx):
                if i != best:
                    k_thin = sum(1 for ii in idx[:k] if ii != best)     # thin bars to the right of the bold one
                    interval(ax, xn + 0.075 + 0.045 * k_thin, *q(sc["samples"][i]), NCOL[n], 0.6, 0, alpha=0.5)
            interval(ax, xn, *q(sc["samples"][best]), NCOL[n], 2.2, 3.0)
        ticks.append(x); labels.append(lab)
        x += 1.0
    x_dr5 = (ticks[1] + ticks[-1]) / 2 if len(ticks) > 1 else x
    # the mock reference applies to the DR5 forecasts only
    ax.plot([ticks[1] - 0.55, ticks[-1] + 0.55], [cap, cap], color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=1)

    # COSMIC prescriptions
    x += 0.3
    cc = np.load(RES / "cosmic_curves.npz")
    feh = cc["feh"]
    for k, (name, lab) in enumerate(COSMIC):
        m = float(cc[f"max_{name}"][feh <= 0].max())
        ax.plot([x - 0.22, x + 0.22], [m, m], color=INK if name == "baseline" else "0.35",
                lw=1.4 if name == "baseline" else 0.9, zorder=3)
        if lab:
            ax.text(x + 0.28, m, lab, fontsize=6.5, va="center", ha="left")
    ax.text(x + 0.28, 43.0, COSMIC_GROUP, fontsize=6.5, va="top", ha="left", linespacing=1.0)
    ticks.append(x); labels.append(r"\texttt{COSMIC}")

    # gravitational waves
    x += 2.35
    gw = [("Farmer+20, GWTC-1", 43.0, 10.0, 10.0), ("Antonini+25, GWTC-4", 44.3, 3.5, 5.9)]
    for k, (lab, m, dlo, dhi) in enumerate(gw):
        xg = x + (k - 0.5) * 0.45
        ax.errorbar(xg, m, yerr=[[dlo], [dhi]], fmt="s", ms=3.2, color="#2b8a57", mec="white", mew=0.4,
                    elinewidth=1.4, capsize=0, zorder=4)
        ax.text(xg + 0.08, m + dhi + 1.0, lab, fontsize=6.5, rotation=90, ha="center", va="bottom")
    ticks.append(x); labels.append("GW mergers")

    ax.set_xticks(ticks, labels)
    ax.annotate(r"DR5 forecasts, by share of detected hosts below $[\mathrm{M/H}]=-1.31$", (x_dr5, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -27), textcoords="offset points", ha="center", va="top", fontsize=8)
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set(xlim=(-0.6, x + 0.9), ylim=PRIOR, ylabel=r"$m_\mathrm{PI}\ [M_\odot]$")
    ax.tick_params(axis="y", right=False, which="both")

    sec = ax.secondary_yaxis("right")
    sec.set_yticks(list(SIGMA_TICKS), list(SIGMA_TICKS.values()))
    sec.set_ylabel(r"${}^{12}\mathrm{C}(\alpha,\gamma)^{16}\mathrm{O}$ rate offset $\sigma_\mathrm{C12}$ (approx.)")
    sec.minorticks_off()

    for n in NS:
        ax.plot([], [], color=NCOL[n], lw=2.2, label=rf"DR5, $N_\mathrm{{BH}}={n}$")
    ax.plot([], [], color="0.88", lw=6, label=r"C--O rate $\pm1\sigma$ (Farmer+19)")
    ax.plot([], [], color=INK, lw=0.7, ls=(0, (1, 1.5)), label=r"\texttt{COSMIC} reference")
    ax.legend(loc="upper left", ncol=5, fontsize=7, handlelength=1.8, columnspacing=1.2,
              bbox_to_anchor=(0.0, 1.13))
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"fig_mpi.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    print(f"Saved {OUT / 'fig_mpi.pdf'}")


if __name__ == "__main__":
    main()
