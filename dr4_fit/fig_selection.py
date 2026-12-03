"""The Gaia selection: detection probability P_det(m | star), the fraction of orbits (periods
log-uniform in 100-4400 d, eccentricities uniform in 0-0.9, isotropic orientations) that pass the
cuts (parallax and a0 SNR > 5, predicted RUWE > 1.4). Appendix figure, PRD full width (7.0 in).

(a) For each of the 19 fitted DR4 hosts, in DR4, colored by [M/H] as in (b) (the per-star normalization of Eq. like-host).
(b) Averaged over the host pool at [M/H] <= 0, in four metallicity bins, for DR4 and DR5.
(c) Averaged over the pool against distance (1 / parallax), for three BH masses, DR4 and DR5.

Inputs: data/dr3_flame_pool.npz (scripts/01_pool.py), dr4_fit/dr4_sample.csv, dr4_bh_andrae.csv.

    python dr4_fit/fig_selection.py      Writes fig_selection.{pdf,png} next to fig_dr4_mmax.
"""
import copy

import numpy as np

import fig_dr4_mmax as base                      # rcParams, paths
from fig_dr4_mmax import BLUE, INK, OUT, plt
from lib_mock import load_config, load_stars, pdet_orbit_average

M = np.geomspace(5.2, 60.0, 80)
BINS = [(-2.15, -1.3), (-1.3, -0.7), (-0.7, -0.3), (-0.3, 0.0)]
BIN_COL = ["#08306b", "#2171b5", "#6baed6", "#9ecae1"]
M_DIST = [(8.0, "#e07b00"), (20.0, "#c2185b"), (40.0, "#6a3d9a")]
N_POOL = 60_000


def pdet(cfg, release, plx, err, m_star, g, m=M):
    c = copy.deepcopy(cfg)
    c["gaia"]["release"] = release
    return pdet_orbit_average(plx, err, m_star, m, c, g_mag=g)


def main():
    cfg = load_config(run="dr4")
    months = cfg["gaia"]["baseline_months"]

    # DR4 hosts: parallax errors of the DR4 orbits, scaled to DR3 as in fit_dr4.py
    t = base.dr4_bhs()
    t = t[t.fitted].reset_index(drop=True)
    p_host = pdet(cfg, "DR4", t.parallax.to_numpy(float),
                  t.parallax_err.to_numpy(float) * np.sqrt(months["DR4"] / months["DR3"]),
                  t.m_star.to_numpy(float), t.g_mag.to_numpy(float))

    # pool: a random subset at [M/H] <= 0
    s = load_stars(cfg["companions"]["extract"])
    ok = np.flatnonzero(np.isfinite(s["feh"]) & (s["feh"] <= 0) & (s["parallax"] > 0))
    i = np.random.default_rng(3).choice(ok, min(N_POOL, len(ok)), replace=False)
    feh, plx = s["feh"][i].astype(float), s["parallax"][i].astype(float)
    args = (plx, s["parallax_error"][i].astype(float), s["m_star"][i].astype(float), s["g_mag"][i].astype(float))
    pool = {r: pdet(cfg, r, *args) for r in ("DR4", "DR5")}
    dist = 1.0 / plx

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), layout="constrained")

    # (a) DR4 hosts
    ax = axs[0]
    for k, row in t.iterrows():
        col = next(c for (lo, hi), c in zip(BINS, BIN_COL) if lo <= row["feh"] < hi or (hi == 0 and row["feh"] == 0))
        ax.plot(M, p_host[k], color=col, lw=0.9)
    ax.set(ylim=(0.0, 1.02), ylabel=r"$P_\mathrm{det}(m_\mathrm{BH} \mid \mathrm{star})$")
    ax.text(0.04, 0.05, f"(a) the {len(t)} DR4 hosts, DR4", transform=ax.transAxes, fontsize=7.5)

    # (b) pool, by metallicity
    ax = axs[1]
    for (lo, hi), col in zip(BINS, BIN_COL):
        sel = (feh >= lo) & (feh < hi)
        for r, ls in (("DR4", "-"), ("DR5", (0, (4, 1.5)))):
            ax.plot(M, pool[r][sel].mean(0), color=col, lw=1.2, ls=ls)
        ax.plot([], [], color=col, lw=1.6, label=rf"${lo:g} \le [\mathrm{{M/H}}] < {hi:g}$")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.4, frameon=False, borderaxespad=0.2)
    ax.set(ylim=(0.0, 1.02), ylabel=r"pool average of $P_\mathrm{det}$")
    ax.text(0.04, 0.95, "(b) host pool", transform=ax.transAxes, fontsize=7.5, va="top")

    for ax in axs[:2]:
        ax.set_xscale("log")
        ax.set_xticks([6, 10, 20, 40], ["6", "10", "20", "40"])
        ax.minorticks_off()
        ax.set(xlim=(M[0], M[-1]), xlabel=r"$m_\mathrm{BH}\ [M_\odot]$")

    # (c) pool, against distance
    ax = axs[2]
    edges = np.linspace(0, 10, 26)
    mid = 0.5 * (edges[1:] + edges[:-1])
    kb = np.digitize(dist, edges) - 1
    for m, col in M_DIST:
        j = np.argmin(np.abs(M - m))
        for r, ls in (("DR4", "-"), ("DR5", (0, (4, 1.5)))):
            y = np.array([pool[r][kb == b, j].mean() if np.sum(kb == b) > 50 else np.nan for b in range(len(mid))])
            ax.plot(mid, y, color=col, lw=1.2, ls=ls)
        ax.plot([], [], color=col, lw=1.6, label=rf"${m:g}\,M_\odot$")
    h, n = np.histogram(dist, bins=edges)[0], len(dist)
    ax.bar(mid, h / h.max() * 0.25, width=np.diff(edges), color="0.9", lw=0, zorder=0)
    ax.text(0.6, 0.2, "pool stars", fontsize=6.5, color="0.45")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.45), fontsize=6.5, handlelength=1.4, frameon=False)
    ax.set(xlim=(0, 10), ylim=(0.0, 1.02), xlabel=r"distance $1/\varpi$ [kpc]", ylabel=r"pool average of $P_\mathrm{det}$")
    ax.text(0.96, 0.95, "(c) host pool", transform=ax.transAxes, fontsize=7.5, va="top", ha="right")

    hl = [plt.Line2D([], [], color=INK, lw=1.2), plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 1.5)))]
    fig.legend(hl, ["DR4 (66 months)", "DR5 (126 months)"], loc="outside upper center", ncol=2, fontsize=7.5)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"fig_selection.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    print(f"Saved {OUT / 'fig_selection.pdf'}")
    for r in ("DR4", "DR5"):
        print(r, "pool mean P_det at 8/20/40:", [round(float(pool[r][:, np.argmin(np.abs(M - m))].mean()), 3) for m, _ in M_DIST],
              " P_det = 0 (parallax cut):", round(float(np.mean(pool[r].max(1) == 0)), 3))
    print("DR4 hosts P_det range at 6 / 40 Msun:", p_host[:, 1].min().round(2), p_host[:, 1].max().round(2), "/",
          p_host[:, np.argmin(np.abs(M - 40))].min().round(2), p_host[:, np.argmin(np.abs(M - 40))].max().round(2))


if __name__ == "__main__":
    main()
