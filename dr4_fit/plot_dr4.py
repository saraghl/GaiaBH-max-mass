"""Draft figure of the Gaia DR4 analysis (figures/dr4_data.pdf):

(a) the DR4 BHs in mass against host [M/H], with the 90% band of the maximum mass m_max([M/H])
    from the per-star alpha(Z) fit, the COSMIC reference line, and an optimistic DR5 forecast:
    one mock catalog (DR5_RUN, N = DR5_N, the catalog DR5_MOCK of the scan) and its 90% band;
(b) the host [M/H] of the DR4 BHs against the companion pool and the hosts our DR4 selection
    predicts for the real pool (reference population).

    python dr4_fit/plot_dr4.py          from the repository root, after fit_dr4.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotting as pl  # noqa: E402
from lib_mock import (load_config, load_pool, load_stars, make_catalog,  # noqa: E402
                      pool_selection_table, truth_vector)
from lib_model import PARAM_NAMES_SLOPE, m_max_of_feh, shape  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FITS = {"slope": HERE / "fit_dr4_fNone_slope_per_star.npz"}
DR5_RUN, DR5_N, DR5_MOCK = "dr5_f20", 100, 10     # representative: median m_cap precision of 4


def dr5_mock():
    """The DR5 mock catalog DR5_MOCK of the scan DR5_RUN, rebuilt from its seed, and its posterior."""
    scan = np.load(ROOT / "results" / f"{DR5_RUN}.npz")
    assert scan["n_detected"][DR5_MOCK] == DR5_N
    cfg = load_config(run=DR5_RUN)
    cfg["catalog"]["n_detected"] = DR5_N
    cat, _, _ = make_catalog(cfg, np.random.default_rng(int(scan["seeds"][DR5_MOCK])), load_pool(cfg))
    return cat, scan["samples"][DR5_MOCK].astype(float), int(scan["n_poor"][DR5_MOCK])


def table():
    t = pd.read_csv(HERE / "dr4_sample.csv").merge(
        pd.read_csv(HERE / "dr4_bh_andrae.csv")[["name", "period_d", "mh_table", "mh_xgboost"]],
        on="name")
    t = t[t.type.isin(["O", "A"]) & (t.period_d > 100) & (t.period_d < 4400) & (t.host == "star")]
    t["feh"] = t.mh_xgboost.fillna(t.mh_table).clip(upper=0.25)
    return t.reset_index(drop=True)


def band(samples, x):
    th = samples[:4000]
    mm = m_max_of_feh(x[None, :], th[:, 1:2], th[:, 2:3], th[:, 3:4])
    return np.percentile(mm, pl.P90, axis=0)


def main():
    t = table()
    star = t
    cfg = load_config(run="dr4")
    x = np.linspace(-2.2, 0.4, 200)
    plt.rcParams.update(pl.PRINT_RC)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(pl.TEXTWIDTH, 2.7), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.35, 1]})

    # (a) masses against [M/H]
    lo, med, hi = band(np.load(FITS["slope"])["samples"], x)
    ax.fill_between(x, lo, hi, color=pl.BLUE, alpha=0.18, lw=0)
    ax.plot(x, med, color=pl.BLUE, lw=1.2, label=r"DR4: $m_\mathrm{max}$, 90%")
    cat, s5, n_poor = dr5_mock()
    lo, med, hi = band(s5, x)
    ax.fill_between(x, lo, hi, color=pl.PINK, alpha=0.22, lw=0)
    ax.plot(x, med, color=pl.PINK, lw=1.2,
            label=rf"DR5 forecast ($N = {DR5_N}$, 20% metal-poor)")
    ax.plot(cat["feh"], cat["m_obs"], "o", ms=1.8, color=pl.PINK, alpha=0.6, mew=0, zorder=3,
            label="DR5 mock BHs")
    tr = truth_vector(cfg, PARAM_NAMES_SLOPE)
    ax.plot(x, m_max_of_feh(x, tr[1], tr[2], tr[3]), color=pl.INK, lw=0.8, ls=":",
            label=r"COSMIC (rapid) reference $m_\mathrm{max}$")
    ax.errorbar(star.feh, star.m_bh, yerr=[star.m_bh_lo, star.m_bh_hi], fmt="o", ms=3.5,
                color=pl.BLUE, mec=pl.INK, mew=0.4, elinewidth=0.7, capsize=0, zorder=5,
                label="Gaia DR4 BHs")
    for _, r in t[t.m_bh > 25].iterrows():
        ax.annotate(r["name"], (r.feh, r.m_bh), xytext=(5, -2), textcoords="offset points",
                    fontsize=pl.FONT["text"])
    ax.set(xlabel=pl.FEH, ylabel=r"$m_\mathrm{BH}\ [M_\odot]$", xlim=(x[0], x[-1]), ylim=(0, 90))
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.8)
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, va="top", fontsize=pl.FONT["label"])

    # (b) host [M/H]: pool, predicted detected hosts (real pool), DR4
    stars = load_stars(cfg["companions"]["extract"])
    feh_pool = stars["feh"][np.isfinite(stars["feh"])]
    tab = pool_selection_table(stars, cfg)
    alpha, m0, beta, m_cap, alpha1 = tr
    mg, xb = tab["m_grid"], tab["feh"]
    pm = np.where(mg[None, :] < m_max_of_feh(xb[:, None], m0, beta, m_cap),
                  shape(mg[None, :], (alpha + alpha1 * xb)[:, None], cfg["fixed"]["m_min"],
                        cfg["fixed"]["delta_m"]), 0.0)
    w = np.gradient(np.log(mg)) * mg
    pm /= (pm * w).sum(axis=1, keepdims=True)
    eps = (tab["pdet_sum"] * pm * w).sum(axis=1)
    bins = np.arange(-2.2, 0.45, 0.15)
    bx.hist(feh_pool, bins=bins, density=True, histtype="stepfilled", color=pl.GRAY, alpha=0.3,
            label="DR3 companion pool")
    bx.hist(xb, bins=bins, weights=eps, density=True, histtype="step", color=pl.INK, lw=1.0,
            label="predicted DR4 hosts")
    bx.hist(star.feh, bins=bins, density=True, histtype="step", color=pl.BLUE, lw=1.4,
            label=f"Gaia DR4 hosts ({len(star)})")
    share = eps[xb < -1].sum() / eps.sum()
    bx.text(0.03, 0.80, f"below $-1$: predicted {100 * share:.1f}%\n"
            f"observed {np.sum(star.feh < -1)}/{len(star)}", transform=bx.transAxes,
            fontsize=pl.FONT["text"] - 1, va="top")
    bx.set(xlabel=pl.FEH, ylabel="density", yscale="log", ylim=(2e-3, 5))
    bx.legend(loc="upper left", fontsize=6.5, bbox_to_anchor=(0.0, 1.0), ncol=1)
    bx.text(0.97, 0.96, "(b)", transform=bx.transAxes, va="top", ha="right", fontsize=pl.FONT["label"])
    out = ROOT / "figures" / "dr4_data.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
