"""Step 3: maximum BH mass against [M/H] from COSMIC single stars, for the baseline and for every
prescription compared in the paper (winds, remnant recipes, pair instability; one change at a
time). Writes results/cosmic_curves.npz. Run where COSMIC runs (WSL on Windows):

    python scripts/03_cosmic_curves.py

Grid: 50 values of [M/H] across COSMIC-SSE's range (Z from 1e-4 to 0.03) x 200 initial masses
from 15 to 150 Msun (log-spaced). Single-star evolution is deterministic, so the maximum BH mass
at each [M/H] is the heaviest BH over the mass grid. Same setup as 02_cosmic_sample.py.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
from cosmic.evolve import Evolve

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cosmic_sample", HERE / "02_cosmic_sample.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

FEH_MAX = np.log10(cs.Z_MAX / cs.ZSUN)            # +0.331
N_FEH, N_MASS = 50, 200
BASE = {"remnantflag": 3, "windflag": 3, "pisn": -2}
SETTINGS = {                                     # name: (group, change from BASE, label)
    "baseline":   ("baseline", {}, "rapid, Vink winds + LBV, Marchant+18 PISN"),
    "remnant_1":  ("recipe", {"remnantflag": 1}, "Belczynski+02"),
    "remnant_2":  ("recipe", {"remnantflag": 2}, "Belczynski+08"),
    "delayed":    ("recipe", {"remnantflag": 4}, "delayed (Fryer+12)"),
    "remnant_5":  ("recipe", {"remnantflag": 5, "kickflag": 6, "mxns": 2.0, "rembar_massloss": 0.1},
                   "Mandel & Mueller 20 (with its recommended settings)"),
    "remnant_6":  ("recipe", {"remnantflag": 6}, "Maltsev+25"),
    "remnant_7":  ("recipe", {"remnantflag": 7}, "Fryer+22"),
    "wind_0":     ("winds_old", {"windflag": 0}, "Hurley+00 winds"),
    "wind_1":     ("winds_old", {"windflag": 1}, "StarTrack winds (Belczynski+08)"),
    "wind_2":     ("winds_old", {"windflag": 2}, "Vink winds without the LBV term"),
    "wind_5":     ("winds_new", {"windflag": 5}, "Vink + LBV winds x 0.33"),
    "wind_6":     ("winds_new", {"windflag": 6}, "Bjorklund+23 winds"),
    "wind_7":     ("winds_new", {"windflag": 7}, "Krticka+24 winds"),
    "pisn_0":     ("pisn", {"pisn": 0}, "no pulsational pair instability"),
    "pisn_-1":    ("pisn", {"pisn": -1}, "Spera & Mapelli 17 PISN"),
    "pisn_-3":    ("pisn", {"pisn": -3}, "Woosley 19 PISN"),
    "pisn_-4":    ("pisn", {"pisn": -4}, "Renzo+22 / Hendriks+23 PISN"),
    "pisn_-5":    ("pisn", {"pisn": -5}, "Belczynski weak PISN pulsations"),
}


def max_bh(feh_grid, m_grid, change):
    """Heaviest BH at each [M/H] of feh_grid over the initial masses m_grid (nan if none)."""
    feh = np.repeat(feh_grid, len(m_grid))
    m_init = np.tile(m_grid, len(feh_grid))
    _, bcm, _, _ = Evolve.evolve(initialbinarytable=cs.single_stars(m_init, cs.ZSUN * 10**feh),
                                 BSEDict={**cs.default_bse(), **BASE, **change})
    kstar, m_final = cs.final_state(bcm)
    m_bh = np.where(kstar == cs.BH, m_final, np.nan).reshape(len(feh_grid), len(m_grid))
    with np.errstate(invalid="ignore"):
        top = np.nanmax(np.where(np.isnan(m_bh), -np.inf, m_bh), axis=1)
    return np.where(np.isfinite(top), top, np.nan), m_bh


def main():
    feh_grid = np.linspace(cs.FEH_MIN, FEH_MAX, N_FEH)
    m_grid = np.geomspace(cs.M_LO, cs.M_HI, N_MASS)
    out = {"feh": feh_grid, "m_init": m_grid}
    for name, (_, change, _) in SETTINGS.items():
        t0 = time.time()
        out[f"max_{name}"], out[f"bh_{name}"] = max_bh(feh_grid, m_grid, change)
        print(f"  {name:9s} {time.time() - t0:6.1f} s", flush=True)
    path = cs.ROOT / "results" / "cosmic_curves.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **out, names=list(SETTINGS), groups=[g for g, _, _ in SETTINGS.values()],
             labels=[l for _, _, l in SETTINGS.values()])
    print(f"Saved {path.relative_to(cs.ROOT)}")


if __name__ == "__main__":
    main()
