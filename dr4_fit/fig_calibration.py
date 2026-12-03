"""How the population model follows COSMIC (appendix figure). PRD full width (7.0 in).

(a) The single-star BHs of the reference COSMIC simulation against [M/H], with the heaviest BH per
    metallicity on the prescription grid and the maximum BH mass of the reference model (Table I):
    the line L = m0 + beta [M/H] joined smoothly to the ceiling m_PI.
(b)-(e) BH masses in four metallicity bins against the reference model, alpha(Z) = alpha + alpha1
    [M/H], and the best fit with a constant alpha. Each model curve is averaged over the
    metallicities of the simulated BHs in the bin, as in the likelihood.

Inputs (repository root): results/cosmic_andrae_rapid.npz (scripts/02_cosmic_sample.py),
results/cosmic_curves.npz (scripts/03_cosmic_curves.py), and the two calibrations of
scripts/04_calibrate.py at [M/H] < 0: results/cosmic_calibration_rapid_cap_n40{_slope,}_feh0.npz.

    python dr4_fit/fig_calibration.py      Writes fig_calibration.{pdf,png} next to fig_dr4_mmax.
"""
import numpy as np

import fig_dr4_mmax as base                      # rcParams, paths
from fig_dr4_mmax import BLUE, CODE, INK, OUT, plt
from lib_model import m_max_of_feh, norm_below, shape

RES = CODE / "results"
N_SMOOTH = 40.0
BINS = [(-2.15, -1.3), (-1.3, -0.7), (-0.7, -0.3), (-0.3, 0.0)]
CONST = "#e07b00"


def best(name):
    d = np.load(RES / f"cosmic_calibration_rapid_{name}_feh0.npz")
    return dict(zip([str(n) for n in d["names"]], d["best"].astype(float))), float(d["m_min"]), float(d["delta_m"])


def model_pdf(mg, feh, th, m_min, dm):
    """p(m | [M/H]) of Eq. (pop), averaged over the metallicities feh."""
    a = th["alpha"] + th.get("alpha1", 0.0) * feh
    edge = m_max_of_feh(feh, th["m0"], th["beta"], th["m_cap"], n=N_SMOOTH)
    p = np.where(mg[None, :] <= edge[:, None], shape(mg[None, :], a[:, None], m_min, dm), 0.0)
    return (p / norm_below(edge, a, m_min, dm)[:, None]).mean(axis=0)


def main():
    with np.load(RES / "cosmic_andrae_rapid.npz") as f:
        bh = f["kstar"] == 14
        feh, m = f["feh"][bh], f["m_final"][bh]
    ref, m_min, dm = best("cap_n40_slope")
    const, _, _ = best("cap_n40")
    cc = np.load(RES / "cosmic_curves.npz")

    fig = plt.figure(figsize=(7.0, 4.9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.25, 1.0), hspace=0.04)
    ax = top.subplots()
    axs = bottom.subplots(1, 4, sharey=True)

    # (a) masses against metallicity
    fit = feh < 0
    ax.plot(feh[fit], m[fit], "o", ms=1.3, mew=0, color="0.55", alpha=0.35, rasterized=True, zorder=1)
    ax.plot(feh[~fit], m[~fit], "o", ms=1.3, mew=0, color="0.8", alpha=0.35, rasterized=True, zorder=1)
    ax.axvspan(0, 0.4, color="0.94", lw=0, zorder=0)
    ax.text(0.17, 47.5, "not fitted", ha="center", va="center", fontsize=7.5, color="0.35")
    ax.plot(cc["feh"], cc["max_baseline"], color=INK, lw=1.3, zorder=3)
    xg = np.linspace(-2.15, 0.0, 400)
    ax.plot(xg, m_max_of_feh(xg, ref["m0"], ref["beta"], ref["m_cap"], n=N_SMOOTH), color=BLUE, lw=1.5, zorder=4)
    xl = np.linspace(-1.6, 0.0, 50)
    ax.plot(xl, ref["m0"] + ref["beta"] * xl, color=BLUE, lw=0.8, ls=(0, (4, 2)), zorder=3.5)
    ax.axhline(ref["m_cap"], color=BLUE, lw=0.8, ls=(0, (1, 1.5)), zorder=3.5)
    x_join = (ref["m_cap"] - ref["m0"]) / ref["beta"]
    ax.annotate(rf"$L = m_\mathrm{{PI}}$ at $[\mathrm{{M/H}}] = {x_join:.2f}$", (x_join, ref["m_cap"]),
                xytext=(x_join + 0.25, 50.0), ha="left", va="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    for lo, hi in BINS[1:]:
        ax.axvline(lo, color="0.7", lw=0.5, ls=":", zorder=0.5)
    for k, (lo, hi) in enumerate(BINS):
        ax.text((lo + hi) / 2, 1.5, f"({'bcde'[k]})", ha="center", va="bottom", fontsize=7.5, color="0.35")
    ax.set(xlim=(-2.2, 0.36), ylim=(0, 56), xlabel=r"$[\mathrm{M/H}]$", ylabel=r"$m_\mathrm{BH}\ [M_\odot]$")
    h = [plt.Line2D([], [], ls="", marker="o", ms=3, color="0.55"),
         plt.Line2D([], [], color=INK, lw=1.3), plt.Line2D([], [], color=BLUE, lw=1.5),
         plt.Line2D([], [], color=BLUE, lw=0.8, ls=(0, (4, 2))),
         plt.Line2D([], [], color=BLUE, lw=0.8, ls=(0, (1, 1.5)))]
    ax.legend(h, [rf"\texttt{{COSMIC}} BHs ({fit.sum():,} at $[\mathrm{{M/H}}]<0$)".replace(",", "{,}"),
                  r"\texttt{COSMIC}: heaviest BH", r"model: $m_\mathrm{max}$ (Table~I)",
                  r"line $L = m_0 + \beta\,[\mathrm{M/H}]$", r"ceiling $m_\mathrm{PI}$"],
              loc="lower left", fontsize=7.5, ncol=1, bbox_to_anchor=(0.005, 0.33), frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.9, borderpad=0.3)
    ax.text(0.01, 0.97, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=9)

    # (b)-(e) mass distributions in metallicity bins
    for k, (axb, (lo, hi)) in enumerate(zip(axs, BINS)):
        sel = (feh >= lo) & (feh < hi)
        top_m = m[sel].max()
        mg = np.linspace(m_min, top_m * 1.08 + 1, 500)
        edges = np.arange(np.floor(m_min), top_m + 1.5, 1.0)
        axb.hist(m[sel], bins=edges, density=True, histtype="stepfilled", color="0.85", lw=0)
        axb.plot(mg, model_pdf(mg, feh[sel], ref, m_min, dm), color=BLUE, lw=1.2)
        axb.plot(mg, model_pdf(mg, feh[sel], const, m_min, dm), color=CONST, lw=1.0, ls=(0, (4, 1.5)))
        axb.set_yscale("log")
        axb.set(ylim=(2e-4, 3.0), xlim=(m_min - 0.5, mg[-1]), xlabel=r"$m_\mathrm{BH}\ [M_\odot]$")
        axb.text(0.95, 0.96, f"({'bcde'[k]})\n" + rf"${lo:g} \le [\mathrm{{M/H}}] < {hi:g}$" + f"\n{sel.sum():,} BHs".replace(",", "{,}"),
                 transform=axb.transAxes, ha="right", va="top", fontsize=7)
    axs[0].set_ylabel(r"$p(m_\mathrm{BH})\ [M_\odot^{-1}]$")
    hb = [plt.Rectangle((0, 0), 1, 1, color="0.85"), plt.Line2D([], [], color=BLUE, lw=1.2),
          plt.Line2D([], [], color=CONST, lw=1.0, ls=(0, (4, 1.5)))]
    bottom.legend(hb, [r"\texttt{COSMIC}", rf"model, $\alpha([\mathrm{{M/H}}]) = {ref['alpha']:.2f} + {ref['alpha1']:.2f}\,[\mathrm{{M/H}}]$",
                       rf"model, constant $\alpha = {const['alpha']:.2f}$ ($\Delta\ln Z = -37.6$)"],
                  loc="outside upper center", ncol=3, fontsize=7.5)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"fig_calibration.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=kw.get("dpi", 300))
    print(f"Saved {OUT / 'fig_calibration.pdf'}")


if __name__ == "__main__":
    main()
