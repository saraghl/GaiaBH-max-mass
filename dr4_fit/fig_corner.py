"""Posteriors of the five population parameters: the Gaia DR4 fit and the DR5 forecasts at N_BH = 45
and 100 (20% metal-poor scenario; at each N the catalog with the median m_PI precision, as in
fig_dr4_mmax and fig_mpi). Contours enclose 90%; dashed lines: the mock reference (DR5 only).
One PRD column (3.4 in). Replaces the old corner of the pooled mock DR4 (N = 30) and DR5 (N = 45).

    python dr4_fit/fig_corner.py        Writes fig_corner.{pdf,png} next to fig_dr4_mmax.
"""
import corner
import numpy as np
from matplotlib.lines import Line2D

import fig_dr4_mmax as base                      # rcParams, paths, pick_mock
from fig_dr4_mmax import BLUE, CODE, INK, OUT, plt

ORDER = ["alpha", "alpha1", "m0", "beta", "m_cap"]
LABELS = {"alpha": r"$\alpha$", "alpha1": r"$\alpha_1$", "m0": r"$m_0$", "beta": r"$\beta$",
          "m_cap": r"$m_\mathrm{PI}$"}           # units (Msun, Msun/dex) in the caption
TICKS = {"alpha": [0, 2, 4], "alpha1": [0, 2, 4], "m0": [20, 50, 80], "beta": [-50, -25],
         "m_cap": [40, 60, 80]}
NCOL = {45: "#e07b00", 100: "#c2185b"}           # as in fig_mpi


def columns(samples, names):
    names = [str(n) for n in names]
    return np.asarray(samples, float)[:, [names.index(p) for p in ORDER]]


def main():
    cfg = base.load_config()
    pri = cfg["priors"]
    d4 = np.load(base.DR4_FIT)
    sets = [("Gaia DR4, $N_\\mathrm{BH}=19$", BLUE, columns(d4["samples"], d4["names"]), 2.0)]
    scan = np.load(CODE / "results" / f"{base.DR5_RUN}.npz")
    for n in base.DR5_NS:
        i = base.pick_mock(scan, n)
        sets.append((rf"DR5 forecast, $N_\mathrm{{BH}}={n}$", NCOL[n], columns(scan["samples"][i], scan["names"]), 1.0))
        print(f"DR5 N = {n}: catalog {i}, {int(scan['n_poor'][i])} hosts at [M/H] <= -1")

    allx = np.concatenate([s for *_, s, _ in sets])
    lo, hi = np.percentile(allx, (0.3, 99.7), axis=0)
    ranges = [(max(a - 0.04 * (b - a), pri[p][0]), min(b + 0.04 * (b - a), pri[p][1]))
              for p, a, b in zip(ORDER, lo, hi)]

    fig = plt.figure(figsize=(3.4, 3.4))
    for lab, col, x, smooth in sets:
        corner.corner(x, fig=fig, range=ranges, bins=30, smooth=smooth, smooth1d=1.0, color=col,
                      levels=(0.90,), labels=[LABELS[p] for p in ORDER], plot_datapoints=False,
                      plot_density=False, fill_contours=False, max_n_ticks=3, labelpad=0.08,
                      hist_kwargs={"lw": 0.9}, weights=np.full(len(x), 1.0 / len(x)), contour_kwargs={"linewidths": 0.9})
        q = np.percentile(x, base.P90, axis=0)
        print(f"  {lab}: " + ", ".join(f"{p} {q[1, k]:.2f} [{q[0, k]:.2f}, {q[2, k]:.2f}]"
                                        for k, p in enumerate(ORDER)))
    truth = cfg["truth"]
    corner.overplot_lines(fig, [truth[p] for p in ORDER], color=INK, lw=0.6, ls=(0, (3, 2)))

    k = len(ORDER)
    for n, ax in enumerate(fig.axes):
        if not ax.get_frame_on():
            continue
        r, c = divmod(n, k)
        ax.minorticks_off()
        ax.tick_params(which="major", labelsize=6, pad=1.2, length=2.2, top=False, right=False)
        ax.set_xticks(TICKS[ORDER[c]])
        if c < r:
            ax.set_yticks(TICKS[ORDER[r]])
        if r == k - 1:
            ax.set_xticklabels([f"{t:g}" for t in TICKS[ORDER[c]]])
        if c == 0 and r > 0:
            ax.set_yticklabels([f"{t:g}" for t in TICKS[ORDER[r]]])
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_rotation(0)
        ax.xaxis.label.set_fontsize(8.5)
        ax.yaxis.label.set_fontsize(8.5)
    fig.subplots_adjust(left=0.15, bottom=0.13, right=0.98, top=0.98, wspace=0.06, hspace=0.06)

    handles = [Line2D([], [], color=c, lw=1.4) for _, c, _, _ in sets]
    handles.append(Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2))))
    fig.legend(handles, [s[0] for s in sets] + [r"\texttt{COSMIC} reference"], loc="upper right",
               bbox_to_anchor=(0.98, 0.98), fontsize=7, handlelength=1.8)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"fig_corner.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    print(f"Saved {OUT / 'fig_corner.pdf'}")


if __name__ == "__main__":
    main()
