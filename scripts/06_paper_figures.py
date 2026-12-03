"""Step 6: the figures and the table of the paper, from the scans of step 5 and the COSMIC files of
steps 2-3. Nothing is fitted here. Writes vector PDFs at printed size (and PNG previews) to
figures/, and the m_cap table to figures/mcap_metal_poor.tex.

    python scripts/06_paper_figures.py              every figure and the table
    python scripts/06_paper_figures.py count-lowz   rebuild the scan catalogs (no fit) and count
                                                    the detected hosts below [M/H] = -1.31 in
                                                    every run; needs the pool

Figures (every interval is the central 90%; "pooled" = the 10 catalogs at one N with equal weight):
  population_corner          mock systems against those detected in DR4 and DR5
  posteriors_sigma_vs_n      posteriors of beta, m0, m_cap at N = 30, 45, 100, 300 and the
                             precision of beta and m0 against N (DR4 and DR5)
  corner_dr4_n30_dr5_n45     the four parameters at the expected N of each release
  edge_vs_cosmic             m_max([M/H]) forecast against the COSMIC wind prescriptions
  mcap_metal_poor_posteriors m_cap posterior (N = 300, DR4 and DR5) in the metal-poor scenarios
  pisn_lowz                  m_max at low [M/H] against the pair-instability prescriptions, in
                             the 10, 30 and 50% scenarios (N = 300, DR4 and DR5)
  rapid_vs_delayed           m0-beta plane with the rapid and delayed reference values
Metal-poor scenarios: a share f = 10, 20, 30 or 50% of the detected hosts below [M/H] = -1.31,
where the reference line meets m_cap (runs dr4_f10 ... dr5_f50).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import corner  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter, NullLocator  # noqa: E402
from scipy.stats import gaussian_kde, truncnorm, uniform  # noqa: E402

import plotting as pl  # noqa: E402
from lib_mock import load_config, load_stars, simulate_systems, truth_vector  # noqa: E402
from lib_model import PARAM_NAMES, m_max_of_feh  # noqa: E402

OUT = ROOT / "figures"

# Runs of config.yaml behind each figure
MAIN = (("dr4", 30), ("dr5", 45))                 # each release at its expected N
STYLE = {"dr4": ("DR4", pl.BLUE, "o"), "dr5": ("DR5", pl.PINK, "s")}
SHOW_N = (30, 45, 100, 300)                       # catalog sizes of the scans
# Metal-poor scenarios: share of detected hosts below LOWZ_CUT (where the reference line meets
# m_cap); run = release + suffix
LOWZ_CUT = -1.31
SCENARIOS = (("_f10", 10), ("_f20", 20), ("_f30", 30), ("_f50", 50))
SCENARIO_N = 300                                   # catalog size of the scenario figures
PISN_PANELS = ("_f10", "_f30", "_f50")
DELAYED_TRUTH = {"m0": 10.18, "beta": -27.14}     # Table I, delayed (04_calibrate.py delayed line)


def scan(run):
    cfg = load_config(run=run)
    with np.load(ROOT / cfg["paths"]["scan"]) as f:
        return cfg, {k: f[k] for k in f.files}


def cap_samples(s, n):
    """(catalogs x samples, 4) samples at N = n as floats."""
    return s["samples"][s["n_detected"] == n].reshape(-1, 4).astype(float)


def mcap_prior(cfg):
    """The m_cap prior of a run: flat on cfg priors, or a truncated Gaussian if gauss_priors."""
    lo, hi = cfg["priors"]["m_cap"]
    g = (cfg.get("gauss_priors") or {}).get("m_cap")
    if g:
        mean, sd = g
        return truncnorm((lo - mean) / sd, (hi - mean) / sd, loc=mean, scale=sd)
    return uniform(loc=lo, scale=hi - lo)


def save(fig, name, width, post=None):
    pl.print_size(fig, width)
    if post is not None:
        post(fig)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(f"{name}.pdf  ({width} in wide)")


def population_corner(n_batches=16, n_batch=5000):
    """BH mass, [M/H], distance and period of 80,000 mock systems (grey) and of those detected in
    DR4 (blue) and DR5 (pink); the same stars and orbits pass through both releases' cuts."""
    runs = [r for r, _ in MAIN]
    cfgs = [load_config(run=r) for r in runs]
    stars = load_stars(cfgs[0]["companions"]["extract"])
    pool = np.flatnonzero(np.isfinite(stars["feh"]))
    idx = np.random.default_rng(cfgs[0]["seed"] + 5).choice(pool, n_batches * n_batch, replace=False)
    parts, passed = [], {r: [] for r in runs}
    for b in range(n_batches):
        rows = idx[b * n_batch:(b + 1) * n_batch]
        for r, c in zip(runs, cfgs):
            sys_ = simulate_systems(stars, rows, c, np.random.default_rng(c["seed"] + 6 + b))
            passed[r].append(sys_["detected"])
        parts.append(np.column_stack([sys_["m_true"], sys_["feh"], 1.0 / sys_["parallax"],
                                      np.log10(sys_["period"])]))
    x = np.concatenate(parts)
    labels = [r"$M_\mathrm{BH}\ [M_\odot]$", pl.FEH, r"$d$ [kpc]", r"$\log_{10}(P\,/\,\mathrm{d})$"]
    ranges = [(5, 45), (-2.0, 0.5), (0, 6), (2, 3.61)]
    bins = 25
    ok = np.isfinite(x).all(axis=1) & (x[:, 2] > 0)
    ok &= np.all([(x[:, j] >= lo) & (x[:, j] <= hi) for j, (lo, hi) in enumerate(ranges)], axis=0)

    def draw(sel, color, fig=None):
        return corner.corner(x[sel], fig=fig, color=color, labels=labels, range=ranges, bins=bins,
                             smooth=1.5, levels=(0.90,), plot_datapoints=False, plot_density=False,
                             fill_contours=False, no_fill_contours=True, max_n_ticks=3,
                             label_kwargs={"fontsize": 14}, hist_kwargs={"lw": 1.6},
                             contour_kwargs={"linewidths": 1.4})
    fig = draw(ok, pl.GRAY)
    for r in runs:
        draw(ok & np.concatenate(passed[r]), STYLE[r][1], fig=fig)
    grid = np.array(fig.axes).reshape(4, 4)
    for j in range(4):                     # room above the tallest (all-systems) histogram
        counts, _ = np.histogram(x[ok, j], bins=bins, range=ranges[j])
        grid[j, j].set_ylim(0, 1.1 * counts.max())
    pl.no_minor_ticks(fig)
    for ax in fig.axes:
        ax.tick_params(labelsize=11)
    h = [plt.Line2D([], [], color=c, lw=2.0) for c in [pl.GRAY] + [STYLE[r][1] for r in runs]]
    fig.legend(h, ["all systems"] + [f"detected, {STYLE[r][0]}" for r in runs], loc="upper right",
               bbox_to_anchor=(0.95, 0.95), fontsize=14)
    save(fig, "population_corner", pl.COLUMN,
         post=lambda f: (pl.small_legend(f), pl.corner_style(f)))


def kde_in_bounds(v, x, reflect):
    """KDE of samples v on the grid x. With reflect, mirrored at both ends of x (the prior bounds),
    so a posterior that is flat up to a hard prior edge is not drawn falling off before it."""
    k = gaussian_kde(v)
    if not reflect:
        return k(x)
    return k(x) + k(2 * x[0] - x) + k(2 * x[-1] - x)


def posteriors_sigma_vs_n(params=("beta", "m0", "m_cap"), show_n=SHOW_N,
                          sigma_params=("beta", "m0"), grid_n=300):
    """Top: one row per N, one column per parameter; DR4 (solid) and DR5 (dashed) posteriors,
    each the mean of the 10 per-catalog KDEs; dashed black: the truth. Bottom: 90% half-width
    against N, median over the catalogs (markers) and their 5th-95th percentile (bars)."""
    scans = {run: scan(run) for run, _ in MAIN}
    cfg = scans[MAIN[0][0]][0]
    fig = plt.figure(figsize=(10.5, 8.6))
    outer = fig.add_gridspec(2, 1, height_ratios=(len(show_n) * 1.0, 2.0), hspace=0.32)
    top = outer[0].subgridspec(len(show_n), len(params), hspace=0.1, wspace=0.08)
    bottom = outer[1].subgridspec(1, len(params), wspace=0.32)
    xticks = {"beta": [-50, -25, 0, 25, 50], "m0": [20, 40, 60, 80]}
    for c, name in enumerate(params):
        i = PARAM_NAMES.index(name)
        x = np.linspace(*cfg["priors"][name], grid_n)
        for r, n in enumerate(show_n):
            ax = fig.add_subplot(top[r, c])
            peak = 0.0
            for (run, _), ls in zip(MAIN, ("-", "--")):
                s = scans[run][1]
                combined = np.mean([kde_in_bounds(v, x, name == "m_cap")
                                    for v in s["samples"][s["n_detected"] == n][:, :, i]], axis=0)
                ax.plot(x, combined, color=STYLE[run][1], lw=1.8, ls=ls)
                peak = max(peak, combined.max())
            ax.axvline(cfg["truth"][name], color=pl.INK, lw=1.0, ls="--", zorder=1)
            ax.set_ylim(0, 1.08 * peak)
            ax.set_xlim(x[0], x[-1])
            if name in xticks:
                ax.set_xticks(xticks[name])
            else:                          # m_cap: ticks clear of the prior edges
                ax.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
            ax.yaxis.set_major_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="x", which="both", top=False)
            if c == 0:
                ax.set_ylabel(rf"$N = {n:g}$", rotation=0, ha="right", va="center")
            if r < len(show_n) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(pl.LABELS[name])
    ylabels = {"beta": r"$\sigma_{90}(\beta)\ [M_\odot\,\mathrm{dex}^{-1}]$",
               "m0": r"$\sigma_{90}(m_0)\ [M_\odot]$"}
    yticks = {"beta": [1, 2, 3, 5, 10, 20, 30], "m0": [0.3, 1, 3, 10, 30]}
    handles, legend_ax = [], None
    for c, name in enumerate(params):
        ax = fig.add_subplot(bottom[0, c])
        if name not in sigma_params:
            ax.axis("off")
            legend_ax = ax
            continue
        for k, (run, _) in enumerate(MAIN):
            label, color, marker = STYLE[run]
            s = scans[run][1]
            v = pl.half90(s["samples"])[:, PARAM_NAMES.index(name)]
            ns = np.unique(s["n_detected"])
            lo, med, hi = (np.array([np.percentile(v[s["n_detected"] == n], p) for n in ns])
                           for p in pl.P90)
            xs = ns * np.exp((-1) ** (k + 1) * 0.04)          # DR4 left, DR5 right
            ax.vlines(xs, lo, hi, color=color, lw=1.0, alpha=0.8)
            line, = ax.plot(xs, med, marker=marker, color=color, lw=1.5, ms=4.5, label=label,
                            ls="-" if k == 0 else "--", mfc=color if k == 0 else "white", mew=1.2)
            if c == 0:
                handles.append(line)
        ax.set_xscale("log")
        ax.set_yscale("log")
        pl.log_axis_ticks(ax, "x", np.array(SHOW_N))
        ax.set_xlim(SHOW_N[0] / 1.25, SHOW_N[-1] * 1.25)
        lo_y, hi_y = ax.get_ylim()
        ax.set_yticks([t for t in yticks[name] if lo_y <= t <= hi_y])
        ax.set_ylim(lo_y, hi_y)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"number of detected BHs, $N$")
        ax.set_ylabel(ylabels[name])
    legend_ax.legend(handles=handles, loc="center", fontsize=12)
    save(fig, "posteriors_sigma_vs_n", pl.TEXTWIDTH)


def corner_dr4_dr5():
    """alpha, m0, beta, m_cap for DR4 at N = 30 and DR5 at N = 45, catalogs pooled; 90%."""
    pooled = {run: cap_samples(scan(run)[1], n) for run, n in MAIN}
    lo, hi = np.percentile(np.concatenate(list(pooled.values())), (0.5, 99.5), axis=0)
    pad = 0.08 * (hi - lo)
    ranges = list(zip(lo - pad, hi + pad))
    smoothing = {"dr4": (2.0, 30), "dr5": (1.0, 40)}     # DR4's long m0 tail is sparse
    fig = None
    for run, n in MAIN:
        smooth, bins = smoothing[run]
        fig = corner.corner(pooled[run], fig=fig, labels=[pl.LABELS[p] for p in PARAM_NAMES],
                            range=ranges, color=STYLE[run][1], levels=(0.90,), smooth=smooth,
                            bins=bins, max_n_ticks=4, plot_datapoints=False, plot_density=False,
                            fill_contours=False, hist_kwargs={"density": True, "lw": 1.4},
                            contour_kwargs={"linewidths": 1.4})
        q = np.percentile(pooled[run], pl.P90, axis=0)
        print(f"  {STYLE[run][0]}, N = {n}: " + ", ".join(
            f"{p} {q[1, i]:.2f} [{q[0, i]:.2f}, {q[2, i]:.2f}]" for i, p in enumerate(PARAM_NAMES)))
    corner.overplot_lines(fig, list(truth_vector(load_config())), color=pl.INK, lw=1.0, ls="--")
    pl.no_minor_ticks(fig)
    handles = [plt.Line2D([], [], color=STYLE[r][1], lw=2.0) for r, _ in MAIN]
    fig.legend(handles, [f"{STYLE[r][0]}, $N = {n}$" for r, n in MAIN], loc="upper right",
               bbox_to_anchor=(0.95, 0.95), fontsize=14)
    save(fig, "corner_dr4_n30_dr5_n45", pl.COLUMN, post=pl.corner_style)


def cosmic_curves():
    with np.load(ROOT / "results" / "cosmic_curves.npz") as f:
        c = {k: f[k] for k in f.files}
    c["family"] = ["winds" if g.startswith("winds") else g for g in c["groups"]]
    return c


def band_patch(color, label):
    return plt.matplotlib.patches.Patch(facecolor=color, alpha=0.3, edgecolor=color, lw=0.9,
                                        ls="--", label=label)


def draw_band(ax, feh, lo, hi, color):
    ax.fill_between(feh, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(feh, lo, color=color, lw=0.9, ls="--")
    ax.plot(feh, hi, color=color, lw=0.9, ls="--")


def mmax_band(s, n, feh, thin=10):
    """5th and 95th percentile of m_max at each feh, catalogs at N = n pooled (thinned: memory)."""
    smp = cap_samples(s, n)[::thin]
    edges = m_max_of_feh(feh[None, :], smp[:, 1, None], smp[:, 2, None], smp[:, 3, None])
    return np.percentile(edges, (pl.P90[0], pl.P90[2]), axis=0)


def edge_vs_cosmic(family="winds", name="edge_vs_cosmic", show_n=SHOW_N, feh_lim=(-2.2, 0.35),
                   ylim=(0, 100)):
    """2x2 panels (N = show_n): forecast of m_max (DR4, DR5; realistic pool), COSMIC baseline
    (dashed) and the prescriptions of one family: "winds" (edge_vs_cosmic) or "pisn"
    (edge_vs_cosmic_pisn). Remnant-mass prescriptions are reported in the text (in the range of
    the hosts they differ from the baseline by about the forecast spread or less)."""
    c = cosmic_curves()
    winds = [m for m, g in zip(c["names"], c["family"]) if g == family and m not in pl.DROPPED]
    feh = np.linspace(*feh_lim, 200)
    bands = {}
    for run, _ in MAIN:
        s = scan(run)[1]
        for n in show_n:
            bands[run, n] = mmax_band(s, n, feh)
    with plt.rc_context(pl.PRINT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(pl.TEXTWIDTH, 4.9), sharex=True, sharey=True,
                                 gridspec_kw={"wspace": 0.05, "hspace": 0.07})
        fig.subplots_adjust(left=0.08, right=0.99, top=0.99, bottom=0.25)
        for ax, n in zip(axes.flat, show_n):
            h = []
            for run, _ in MAIN:
                label, color, _ = STYLE[run]
                draw_band(ax, feh, *bands[run, n], color)
                h.append(band_patch(color, f"90% forecast, {label}"))
            h += ax.plot(c["feh"], c["max_baseline"], color=pl.INK, lw=1.4, ls="--",
                         label="COSMIC baseline", zorder=5)
            for color, m in zip(pl.CURVE_COLORS, winds):
                h += ax.plot(c["feh"], c[f"max_{m}"], color=color, lw=1.2, label=pl.COSMIC_SHORT[m],
                             zorder=3)
            for xv in (-1.0, 0.0):
                ax.axvline(xv, color=pl.GRAY, lw=0.6, ls=":")
            ax.text(0.03, 0.95, rf"$N = {n}$", transform=ax.transAxes, fontsize=8, va="top")
            ax.set_xlim(*feh_lim)
            ax.set_ylim(*ylim)
        for ax in axes[-1]:
            ax.set_xlabel(pl.FEH)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$m_\mathrm{max}\ [M_\odot]$")
        left, right = axes[-1, 0].get_position().x0, axes[-1, 1].get_position().x1
        fig.legend(handles=h, loc="upper center", bbox_to_anchor=((left + right) / 2, 0.15),
                   ncol=3, frameon=False, handlelength=2.2, borderaxespad=0.0,
                   columnspacing=1.8, labelspacing=0.35)
        fig.savefig(OUT / f"{name}.pdf", bbox_inches=None)
        fig.savefig(OUT / f"{name}.png", bbox_inches=None, dpi=150)
        plt.close(fig)
    print(f"{name}.pdf  ({pl.TEXTWIDTH} in wide)")


def pisn_lowz(n=SCENARIO_N, feh_lim=(-2.2, -0.8), ylim=(20, 100)):
    """One panel per metal-poor scenario (PISN_PANELS, N = n): forecast of m_max for DR4 and DR5
    (catalogs pooled), COSMIC baseline and the pair-instability prescriptions."""
    c = cosmic_curves()
    pisn = [m for m, g in zip(c["names"], c["family"]) if g == "pisn" and m not in pl.DROPPED]
    feh = np.linspace(*feh_lim, 200)
    pct = dict(SCENARIOS)
    with plt.rc_context(pl.PRINT_RC):
        fig, axes = plt.subplots(1, len(PISN_PANELS), figsize=(pl.TEXTWIDTH, 2.9), sharex=True,
                                 sharey=True, gridspec_kw={"wspace": 0.05})
        fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.36)
        for ax, tag in zip(axes, PISN_PANELS):
            h = []
            for rel, _ in MAIN:
                label, color, _ = STYLE[rel]
                draw_band(ax, feh, *mmax_band(scan(rel + tag)[1], n, feh), color)
                h.append(band_patch(color, f"90% forecast, {label}"))
            h += ax.plot(c["feh"], c["max_baseline"], color=pl.INK, lw=1.4, ls="--",
                         label="COSMIC baseline", zorder=5)
            for col, m in zip(pl.CURVE_COLORS, pisn):
                h += ax.plot(c["feh"], c[f"max_{m}"], color=col, lw=1.2, label=pl.COSMIC_SHORT[m],
                             zorder=3)
            ax.axvline(LOWZ_CUT, color=pl.GRAY, lw=0.6, ls=":")
            ax.set_title(f"{pct[tag]}% metal-poor, $N = {n}$", fontsize=9)
            ax.set_xlim(*feh_lim)
            ax.set_ylim(*ylim)
            ax.set_xlabel(pl.FEH)
        axes[0].set_ylabel(r"$m_\mathrm{max}\ [M_\odot]$")
        left, right = axes[0].get_position().x0, axes[-1].get_position().x1
        fig.legend(handles=h, loc="upper center", bbox_to_anchor=((left + right) / 2, 0.19),
                   ncol=4, frameon=False, handlelength=2.2, borderaxespad=0.0,
                   columnspacing=1.8, labelspacing=0.35)
        fig.savefig(OUT / "pisn_lowz.pdf", bbox_inches=None)
        fig.savefig(OUT / "pisn_lowz.png", bbox_inches=None, dpi=150)
        plt.close(fig)
    print(f"pisn_lowz.pdf  ({pl.TEXTWIDTH} in wide)")


def mcap_metal_poor(ns=SHOW_N, n_post=SCENARIO_N, grid_n=400):
    """m_cap in the metal-poor scenarios (SCENARIOS), DR4 and DR5. A table: median and central 90%
    range at every N in ns (catalogs pooled), with the prior as the first row. A figure: one panel
    per release, the posterior at N = n_post (mean of the 10 per-catalog KDEs, reflected at the
    prior bounds) for each scenario, light to dark with the share; dashed grey: the prior;
    dashed black: the truth."""
    cfg0 = load_config(run=MAIN[0][0] + SCENARIOS[0][0])
    prior = mcap_prior(cfg0)
    lo_p, hi_p = cfg0["priors"]["m_cap"]
    cell = lambda q: f"{q[1]:.0f} ({q[0]:.0f}--{q[2]:.0f})"
    pq = prior.ppf(np.array(pl.P90) / 100)
    lines = [r"\begin{tabular}{ll" + "c" * len(ns) + "}", r"\hline",
             r" & Metal-poor & " + " & ".join(f"$N = {n}$" for n in ns) + r" \\", r"\hline",
             r"Prior & & " + " & ".join([cell(pq)] * len(ns)) + r" \\"]
    x = np.linspace(lo_p, hi_p, grid_n)
    colors = plt.cm.YlGnBu(np.linspace(0.35, 0.95, len(SCENARIOS)))
    fig, axes = plt.subplots(1, len(MAIN), figsize=(6.8, 2.6), sharey=True, gridspec_kw={"wspace": 0.06})
    peak = 0.0
    for ax, (rel, _) in zip(axes, MAIN):
        label = STYLE[rel][0]
        lines.append(r"\hline")
        handles = ax.plot(x, prior.pdf(x), color=pl.GRAY, lw=1.4, ls="--", label="prior")
        for k, ((tag, pct), color) in enumerate(zip(SCENARIOS, colors)):
            _, s = scan(rel + tag)
            qs = [np.percentile(s["samples"][s["n_detected"] == n][:, :, 3].astype(float), pl.P90)
                  for n in ns]
            lines.append((label if k == 0 else "") + rf" & {pct}\% & " + " & ".join(cell(q) for q in qs) + r" \\")
            print(f"{label} {pct:2d}%: " + "  ".join(f"N={n}: {q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}]"
                                                  for n, q in zip(ns, qs)))
            curves = [kde_in_bounds(v, x, True)
                      for v in s["samples"][s["n_detected"] == n_post][:, :, 3].astype(float)]
            mean_curve = np.mean(curves, axis=0)
            peak = max(peak, mean_curve.max())
            handles += ax.plot(x, mean_curve, color=color, lw=1.6, label=f"{pct}%")
        ax.axvline(cfg0["truth"]["m_cap"], color=pl.INK, lw=1.0, ls="--", zorder=1)
        ax.set_xlim(lo_p, hi_p)
        ax.xaxis.set_major_locator(MaxNLocator(5, prune="both"))   # no labels at the shared edge
        ax.yaxis.set_major_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(pl.LABELS["m_cap"])
        ax.text(0.97, 0.93, f"{label}, $N = {n_post}$", transform=ax.transAxes, ha="right", va="top")
    axes[0].set_ylabel("posterior density")
    axes[0].set_ylim(0, 1.08 * peak)                  # shared y: room for the tallest curve
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / "mcap_metal_poor.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("mcap_metal_poor.tex")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
               fontsize=9, handlelength=1.6, columnspacing=1.2, title="metal-poor share of detected BHs",
               title_fontsize=9)
    save(fig, "mcap_metal_poor_posteriors", pl.TEXTWIDTH)


def mcap_metal_poor_by_n(rel="dr4", ns=SHOW_N, grid_n=400):
    """m_cap posterior in the metal-poor scenarios for one release, one panel per N (mean of the
    10 per-catalog KDEs, reflected at the prior bounds), light to dark with the share; dashed
    grey: the prior; dashed black: the truth. Shared y-axis, so the panels compare directly."""
    cfg0 = load_config(run=rel + SCENARIOS[0][0])
    prior = mcap_prior(cfg0)
    lo_p, hi_p = cfg0["priors"]["m_cap"]
    x = np.linspace(lo_p, hi_p, grid_n)
    colors = plt.cm.YlGnBu(np.linspace(0.35, 0.95, len(SCENARIOS)))
    scans = {tag: scan(rel + tag)[1] for tag, _ in SCENARIOS}
    label = STYLE[rel][0]
    fig, axes = plt.subplots(1, len(ns), figsize=(10.0, 2.8), sharey=True, gridspec_kw={"wspace": 0.06})
    peak = 0.0
    for ax, n in zip(axes, ns):
        handles = ax.plot(x, prior.pdf(x), color=pl.GRAY, lw=1.4, ls="--", label="prior")
        for (tag, pct), color in zip(SCENARIOS, colors):
            s = scans[tag]
            curve = np.mean([kde_in_bounds(v, x, True)
                             for v in s["samples"][s["n_detected"] == n][:, :, 3].astype(float)], axis=0)
            peak = max(peak, curve.max())
            handles += ax.plot(x, curve, color=color, lw=1.6, label=f"{pct}%")
        ax.axvline(cfg0["truth"]["m_cap"], color=pl.INK, lw=1.0, ls="--", zorder=1)
        ax.set_xlim(lo_p, hi_p)
        ax.xaxis.set_major_locator(MaxNLocator(4, prune="both"))   # no labels at the shared edges
        ax.yaxis.set_major_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(pl.LABELS["m_cap"])
        ax.text(0.95, 0.93, f"$N = {n}$", transform=ax.transAxes, ha="right", va="top")
    axes[0].set_ylabel("posterior density")
    axes[0].set_ylim(0, 1.08 * peak)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(handles),
               fontsize=9, handlelength=1.6, columnspacing=1.2,
               title=f"{label}: metal-poor share of detected BHs", title_fontsize=9)
    save(fig, f"mcap_metal_poor_{rel}", pl.TEXTWIDTH)


def credible_level(xy, point, grid):
    """Credibility of the highest-density region whose edge passes through `point`, from a 2-D
    histogram on a fine grid (no smoothing: the m0 posterior is a narrow spike with a long tail,
    and smoothing spreads it below the samples). Outside every region if the point's bin is empty."""
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=grid)
    i = np.searchsorted(grid[0], point[0]) - 1
    j = np.searchsorted(grid[1], point[1]) - 1
    if h[i, j] == 0:
        return 1.0
    return float(h[h > h[i, j]].sum() / len(xy))


def rapid_vs_delayed(lims=((7.0, 25.0), (-60.0, 10.0))):
    """m0-beta plane: 90% regions for the rapid-recipe mocks (DR4 N = 30, DR5 N = 45, pooled), with
    the rapid (star) and delayed (diamond) reference values. Prints, at N = 30/45 and 100, the
    share of samples with m0 below the delayed value."""
    cfg = load_config()
    i_m0, i_b = PARAM_NAMES.index("m0"), PARAM_NAMES.index("beta")
    grid = (np.arange(5.0, 35.01, 0.5), np.arange(-60.0, 10.01, 1.0))
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    handles = []
    for run, n in MAIN:
        label, color, _ = STYLE[run]
        _, s = scan(run)
        xy = cap_samples(s, n)[:, [i_m0, i_b]]
        inside = ((xy[:, 0] >= lims[0][0]) & (xy[:, 0] <= lims[0][1])
                  & (xy[:, 1] >= lims[1][0]) & (xy[:, 1] <= lims[1][1]))
        level = min(0.90 / inside.mean(), 0.999)      # corner's levels refer to the plotted samples
        corner.hist2d(xy[inside, 0], xy[inside, 1], ax=ax, levels=(level,), smooth=0.7,
                      bins=(int(round((lims[0][1] - lims[0][0]) / 0.5)), int(round(lims[1][1] - lims[1][0]))),
                      range=list(lims), color=color, plot_datapoints=False, plot_density=False,
                      fill_contours=False, no_fill_contours=True, contour_kwargs={"linewidths": 1.4})
        handles.append(plt.Line2D([], [], color=color, lw=1.4, label=f"{label}, $N = {n}$"))
        for nn in sorted({n, SHOW_N[-1]}):
            xy_n = cap_samples(s, nn)[:, [i_m0, i_b]]
            lev = credible_level(xy_n, (DELAYED_TRUTH["m0"], DELAYED_TRUTH["beta"]), grid)
            print(f"  {label}, N = {nn}: delayed values on the {100 * lev:.1f}% region; "
                  f"{100 * np.mean(xy_n[:, 0] <= DELAYED_TRUTH['m0']):.2f}% of samples have "
                  f"m0 <= {DELAYED_TRUTH['m0']}; lowest m0 sample {xy_n[:, 0].min():.2f}")
    t = cfg["truth"]
    handles += ax.plot(t["m0"], t["beta"], "*", color=pl.INK, ms=9, label="rapid, true", zorder=5)
    handles += ax.plot(DELAYED_TRUTH["m0"], DELAYED_TRUTH["beta"], "D", color=pl.INK, mfc="white",
                       ms=5, mew=1.2, label="delayed, true", zorder=5)
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_xlabel(pl.LABELS["m0"])
    ax.set_ylabel(pl.LABELS["beta"])
    from matplotlib.contour import ContourSet         # drop specks from DR4's sparse tail
    for cs in [a for a in ax.get_children() if isinstance(a, ContourSet)]:
        cs.set_paths([plt.matplotlib.path.Path(piece) for p in cs.get_paths()
                      for piece in p.to_polygons(closed_only=False) if np.ptp(piece[:, 0]) >= 1.5])
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8)
    save(fig, "rapid_vs_delayed", pl.COLUMN)


def count_lowz():
    """Rebuild every scan catalog from its seed (no fit) and print the mean number and share of
    detected hosts below LOWZ_CUT, per run and N. The count below -1 must match the saved n_poor."""
    import copy
    import importlib.util

    from lib_mock import load_pool, make_catalog
    spec = importlib.util.spec_from_file_location("scans", ROOT / "scripts" / "05_scans.py")
    scans = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scans)
    for rel, _ in MAIN:
        for tag in [""] + [t for t, _ in SCENARIOS]:
            cfg, s = scan(rel + tag)
            blocks, _ = scans.scan_seeds(cfg)
            stars = load_pool(cfg)
            row = f"{rel + tag:8s}"
            for k, n in enumerate(cfg["scan"]["n_detected"]):
                c = copy.deepcopy(cfg)
                c["catalog"]["n_detected"] = n
                low, poor = [], []
                for seed in blocks[k]:
                    cat, _, _ = make_catalog(c, np.random.default_rng(int(seed)), stars)
                    low.append(int((cat["feh"] < LOWZ_CUT).sum()))
                    poor.append(int((cat["feh"] <= -1).sum()))
                ok = poor == list(s["n_poor"][s["n_detected"] == n])
                row += f"  N={n}: {np.mean(low):5.1f} ({np.mean(low) / n:5.1%}){'' if ok else ' MISMATCH'}"
            print(row, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    load_config()                            # sets the smooth join n for m_max_of_feh
    population_corner()
    posteriors_sigma_vs_n()
    corner_dr4_dr5()
    edge_vs_cosmic()
    edge_vs_cosmic("pisn", "edge_vs_cosmic_pisn")
    mcap_metal_poor()
    mcap_metal_poor_by_n("dr4")
    pisn_lowz()
    rapid_vs_delayed()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "count-lowz":
        count_lowz()
    else:
        main()
