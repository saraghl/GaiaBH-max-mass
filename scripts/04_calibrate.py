"""Step 4: reference values (Table I). Fit the population model to the COSMIC BHs of
02_cosmic_sample.py with the same likelihood as the forecast, treating them as a perfect catalog
(exact masses, every BH detected). delta_m = 0.5 Msun, m_min = lightest COSMIC BH - delta_m.

    python scripts/04_calibrate.py rapid line      alpha, m0, beta (model without the ceiling)
    python scripts/04_calibrate.py rapid n=40      alpha, m0, beta, m_cap (smooth join n = 40)
    python scripts/04_calibrate.py delayed line    delayed recipe, without the ceiling
    python scripts/04_calibrate.py rapid n=40 slope   also alpha1: alpha(Z) = alpha + alpha1 [M/H]
    add `plots` for a corner plot and a check figure in figures/

The paper's reference values: alpha, m0, beta from `rapid line`, m_cap from `rapid n=40` (its
highest-likelihood point); the delayed row of Table I from `delayed line`. Flat priors; m_cap on
20-100 Msun here (the forecast itself uses config.yaml priors). Writes
results/cosmic_calibration_<recipe>_<line|cap_n40>[_slope][_feh<max>].npz, fitting only the
BHs below companions.feh_max of config.yaml when it is set.
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lib_mock import HERE, load_config  # noqa: E402
from lib_model import (PARAM_NAMES, PARAM_NAMES_LINE, PARAM_NAMES_SLOPE,  # noqa: E402
                       likelihood_data, m_max_of_feh,
                       norm_below, run_nested, set_smooth_n, shape)

RECIPE = sys.argv[1] if len(sys.argv) > 1 else "rapid"
LINE = "line" in sys.argv[2:]
SLOPE = "slope" in sys.argv[2:]
if LINE and SLOPE:
    sys.exit("slope needs the model with the ceiling (theta of 5 parameters)")
NAMES = PARAM_NAMES_LINE if LINE else (PARAM_NAMES_SLOPE if SLOPE else PARAM_NAMES)
SMOOTH_N = float(next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("n=")), 0.0))
TAG = ("line" if LINE else ("cap" if SMOOTH_N == 0 else f"cap_n{SMOOTH_N:g}")) + ("_slope" if SLOPE else "")
DELTA_M = 0.5
CALIBRATION_PRIORS = {"m_cap": [20.0, 100.0]}      # as in the paper's calibration
LABELS = [r"$\alpha$", r"$m_0\ [M_\odot]$", r"$\beta\ [M_\odot\,\mathrm{dex}^{-1}]$",
          r"$m_\mathrm{PI}\ [M_\odot]$", r"$\alpha_1$"][:len(NAMES)]


def main():
    with np.load(HERE / "results" / f"cosmic_andrae_{RECIPE}.npz") as f:
        feh_all, kstar, m_final = f["feh"], f["kstar"], f["m_final"]
    feh_max = load_config()["companions"].get("feh_max")    # analysis range of the fits
    bh = kstar == 14
    if feh_max is not None:
        bh &= feh_all < feh_max                                # as for Table I: 10,655 BHs below 0
    feh, m = feh_all[bh], m_final[bh]
    m_min = m.min() - DELTA_M
    print(f"COSMIC ({RECIPE}): {bh.sum()} BHs from {len(feh_all)} stars; m_min = {m_min:.3f}; "
          f"fitting {', '.join(NAMES)}")

    cfg = copy.deepcopy(load_config())
    cfg["fixed"] = {"m_min": float(m_min), "delta_m": DELTA_M, "smooth_n": SMOOTH_N}
    cfg["priors"].update(CALIBRATION_PRIORS)
    cfg.pop("gauss_priors", None)
    set_smooth_n(SMOOTH_N)
    data = likelihood_data(feh, m, None, np.array([5.0, 300.0]), np.ones((len(m), 2)), m_min, DELTA_M)

    t0 = time.time()
    flat, logz, logzerr, res = run_nested(data, cfg, np.random.default_rng(cfg["seed"]), names=NAMES)
    best = res["samples"][np.argmax(res["logl"])]           # highest-likelihood point
    print(f"nested sampling: {time.time() - t0:.0f} s; ln Z = {logz:.2f} +- {logzerr:.2f}")
    q = np.percentile(flat, [5, 50, 95], axis=0)
    print(f"\n{'param':>6}  {'best fit':>9}  {'median':>8}  {'90% range':>19}")
    for i, n in enumerate(NAMES):
        print(f"{n:>6}  {best[i]:9.3f}  {q[1, i]:8.3f}  {q[0, i]:8.3f} .. {q[2, i]:7.3f}")

    cut = "" if feh_max is None else f"_feh{feh_max:g}"
    out = HERE / "results" / f"cosmic_calibration_{RECIPE}_{TAG}{cut}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, samples=flat, logz=logz, logzerr=logzerr, best=best, m_min=m_min,
             delta_m=DELTA_M, smooth_n=SMOOTH_N, names=NAMES, recipe=RECIPE, n_bh=len(m))
    print(f"\nSaved {out.relative_to(HERE)}")
    if "plots" in sys.argv[2:]:
        make_plots(feh, m, flat, best, m_min)


def make_plots(feh, m, flat, best, m_min):
    import corner
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (HERE / "figures").mkdir(exist_ok=True)
    stem = HERE / "figures" / f"cosmic_calibration_{RECIPE}_{TAG}"
    fig = corner.corner(flat, labels=LABELS, levels=(0.90,), smooth=0.5, bins=40, truths=best,
                        plot_datapoints=False, plot_density=False, fill_contours=False)
    fig.savefig(f"{stem}_corner.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    alpha, m0, beta = best[:3]
    m_cap = best[3] if len(best) == 4 else np.inf
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    ax.plot(feh, m, "o", ms=1.5, alpha=0.3, mew=0, label=f"COSMIC BHs ({len(m)})")
    xg = np.linspace(feh.min(), feh.max(), 200)
    ax.plot(xg, m_max_of_feh(xg, m0, beta, m_cap), color="k", lw=1.6, label="fitted maximum mass")
    ax.set_xlabel(r"$[\mathrm{M/H}]$")
    ax.set_ylabel(r"BH mass [$M_\odot$]")
    ax.legend(frameon=False, fontsize=8)
    mg = np.linspace(m_min, m.max() * 1.15, 600)
    edges = m_max_of_feh(feh, m0, beta, m_cap)
    pdf = np.where(mg[None, :] <= edges[:, None], shape(mg[None, :], alpha, m_min, DELTA_M),
                   0.0) / norm_below(edges, alpha, m_min, DELTA_M)[:, None]
    axr.hist(m, bins=np.arange(np.floor(m_min), m.max() + 1.0, 0.5), density=True, alpha=0.35,
             label="COSMIC")
    axr.plot(mg, pdf.mean(axis=0), color="k", lw=1.6, label="fitted model")
    axr.set_yscale("log")
    axr.set_xlabel(r"BH mass [$M_\odot$]")
    axr.legend(frameon=False, fontsize=8)
    fig.savefig(f"{stem}_check.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.name}_corner.png and _check.png in figures/")


if __name__ == "__main__":
    main()
