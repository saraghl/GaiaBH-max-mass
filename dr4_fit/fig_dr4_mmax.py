"""Maximum BH mass against metallicity: the Gaia DR4 BHs and the DR4 inference, with an optimistic
DR5 forecast. Two panels (DR5 at N_BH = 45 and 100), PRD full width (7.0 in).

Inputs (paths relative to the repository root):
  dr4_fit/dr4_sample.csv, dr4_fit/dr4_bh_andrae.csv     the 21 DR4 BHs (Gaia Collaboration 2026, Table 1)
  dr4_fit/fit_dr4_fNone_slope_per_star.npz               DR4 posterior (alpha(Z), per-star selection)
  results/dr5_f20.npz                                    DR5 scan; at each N_BH the catalog with the median m_PI precision
  config.yaml                                            COSMIC (rapid) reference values

    python dr4_fit/fig_dr4_mmax.py        from the repository root

Writes fig_dr4_mmax.{pdf,png} to the paper's jay_plots/ folder (environment variable PISN_FIGDIR, else
../paper/jay_plots next to this repository), and to figures/ if that folder does not exist.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
_paper = CODE.parent / "paper" / "jay_plots"
OUT = Path(os.environ.get("PISN_FIGDIR", _paper if _paper.is_dir() else CODE / "figures"))
sys.path.insert(0, str(CODE / "src"))
os.chdir(CODE)                                   # config paths are relative to the repository

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lib_mock import load_config, load_pool, make_catalog, truth_vector  # noqa: E402
from lib_model import PARAM_NAMES_SLOPE, m_max_of_feh  # noqa: E402

DR4_FIT = CODE / "dr4_fit" / "fit_dr4_fNone_slope_per_star.npz"
DR5_RUN = "dr5_f20"                      # 20% metal-poor scenario
DR5_NS = (45, 100)                       # N_BH of the two panels
BLUE, PINK, INK = "#2a78d6", "#c2185b", "#1a1a1a"
FEH_MAX = load_config()["companions"].get("feh_max")      # analysis range: [M/H] <= FEH_MAX
XLIM = (-2.2, 0.35)
X = np.linspace(XLIM[0], XLIM[1] if FEH_MAX is None else FEH_MAX, 300)
P90 = (5.0, 50.0, 95.0)

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def dr4_bhs():
    t = pd.read_csv(CODE / "dr4_fit" / "dr4_sample.csv").merge(
        pd.read_csv(CODE / "dr4_fit" / "dr4_bh_andrae.csv")[["name", "period_d", "mh_table", "mh_xgboost"]],
        on="name")
    t = t[(t.host == "star") & t.type.isin(["O", "A"]) & (t.period_d > 100) & (t.period_d < 4400)].copy()
    t["feh"] = t.mh_xgboost.fillna(t.mh_table)
    t["fitted"] = True if FEH_MAX is None else t.feh <= FEH_MAX
    return t.reset_index(drop=True)


def mmax_band(samples):
    th = np.asarray(samples, dtype=float)
    mm = m_max_of_feh(X[None, :], th[:, 1:2], th[:, 2:3], th[:, 3:4])
    return np.percentile(mm, P90, axis=0)


def pick_mock(scan, n):
    """Index of the catalog at N_BH = n with the median width of the 90% interval on m_PI."""
    idx = np.flatnonzero(scan["n_detected"] == n)
    w = np.ptp(np.percentile(scan["samples"][idx][:, :, 3].astype(float), (5, 95), axis=1), axis=0)
    return int(idx[np.argsort(w)[(len(idx) - 1) // 2]])


def dr5_mock(n):
    """The DR5 mock catalog shown at N_BH = n, rebuilt from its seed, its posterior samples and its
    number of hosts at [M/H] <= -1."""
    scan = np.load(CODE / "results" / f"{DR5_RUN}.npz")
    i = pick_mock(scan, n)
    cfg = load_config(run=DR5_RUN)
    cfg["catalog"]["n_detected"] = n
    cat, _, _ = make_catalog(cfg, np.random.default_rng(int(scan["seeds"][i])), load_pool(cfg))
    return cat, scan["samples"][i], int(scan["n_poor"][i])


def shade_excluded(ax, t):
    """Gray band above the analysis range, with the DR4 BHs there as open markers."""
    if FEH_MAX is None:
        return
    ax.axvspan(FEH_MAX, XLIM[1], color="#8a8984", alpha=0.12, lw=0, zorder=0)
    x = t[~t.fitted]
    return ax.errorbar(x.feh, x.m_bh, yerr=[x.m_bh_lo, x.m_bh_hi], fmt="o", ms=3.6, mfc="white", mec=BLUE,
                       ecolor=BLUE, mew=0.8, elinewidth=0.7, capsize=0, zorder=5,
                       label=r"DR4 BHs at $[\mathrm{M/H}]>0$ (not fitted)")


def main():
    t = dr4_bhs()
    ref = truth_vector(load_config(), PARAM_NAMES_SLOPE)
    lo4, med4, hi4 = mmax_band(np.load(DR4_FIT)["samples"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, layout="constrained")
    for ax, n, tag in zip(axes, DR5_NS, ("(a)", "(b)")):
        cat, s5, n_poor = dr5_mock(n)
        print(f"N_BH = {n}: {n_poor} hosts at [M/H] <= -1")
        lo5, med5, hi5 = mmax_band(s5)
        ax.fill_between(X, lo4, hi4, color=BLUE, alpha=0.16, lw=0, zorder=1)
        ax.plot(X, med4, color=BLUE, lw=1.3, zorder=2, label=r"DR4: $m_\mathrm{max}$, 90\%")
        ax.fill_between(X, lo5, hi5, color=PINK, alpha=0.22, lw=0, zorder=1)
        ax.plot(X, med5, color=PINK, lw=1.3, ls=(0, (4, 1.5)), zorder=2,
                label=r"DR5 forecast: $m_\mathrm{max}$, 90\%")
        ax.plot(cat["feh"], cat["m_obs"], "o", ms=1.9, mew=0, color=PINK, alpha=0.55, zorder=3,
                label="DR5 mock BHs")
        ax.plot(X, m_max_of_feh(X, ref[1], ref[2], ref[3]), color=INK, lw=0.9, ls=":", zorder=2,
                label=r"\texttt{COSMIC} reference")
        f = t[t.fitted]
        ax.errorbar(f.feh, f.m_bh, yerr=[f.m_bh_lo, f.m_bh_hi], fmt="o", ms=3.6, color=BLUE, mec=INK,
                    mew=0.45, elinewidth=0.7, capsize=0, zorder=5, label="Gaia DR4 BHs")
        shade_excluded(ax, t)
        for name, dx, dy in (("BH3", 5, -3), ("BH15", 5, -9)):
            r = t[t.name == name].iloc[0]
            ax.annotate(name, (r.feh, r.m_bh), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, va="center")
        ax.text(0.97, 0.95, rf"{tag} DR5, $N_\mathrm{{BH}}={n}$", transform=ax.transAxes, ha="right",
                va="top", fontsize=9)
        ax.set(xlabel=r"$[\mathrm{M/H}]$", xlim=XLIM, ylim=(0, 85))
    axes[0].set_ylabel(r"$m_\mathrm{BH}\ [M_\odot]$")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [4, 5, 0, 3, 2, 1]       # DR4 BHs, unfitted DR4 BHs, DR4 m_max, COSMIC, DR5 mocks, DR5 m_max
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center",
               ncol=3, handlelength=1.9, columnspacing=1.6)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"fig_dr4_mmax.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    print(f"Saved {OUT / 'fig_dr4_mmax.pdf'}")


if __name__ == "__main__":
    main()
