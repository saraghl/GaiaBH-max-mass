"""Step 2: COSMIC single stars for the calibration (Table I of the paper).

20,000 single stars, Kroupa (2001) initial masses between 15 and 150 Msun, each with the [M/H]
of a star drawn at random from the companion pool (within COSMIC-SSE's validity range), evolved
with one supernova recipe. Writes results/cosmic_andrae_<recipe>.npz, fitted by 04_calibrate.py.

COSMIC (cosmic-popsynth 4.3.2) does not run on Windows: on Windows run it inside WSL.

    python scripts/02_cosmic_sample.py rapid [pool.npz]
    python scripts/02_cosmic_sample.py delayed [pool.npz]

Setup: Z = Z_sun 10^[M/H] with Z_sun = 0.014; every setting from cosmic_Params.ini (the COSMIC
defaults, including windflag = 3 and pisn = -2) except remnantflag: 3 = rapid (Fryer et al.
2012, Giacobbo & Mapelli 2020 proto-core), 4 = delayed (Fryer et al. 2012). COSMIC's convention
for single stars: mass_2 = 0, kstar_2 = 15, porb = ecc = -1.
"""

import sys
import time
from pathlib import Path

import numpy as np
from cosmic import utils
from cosmic.evolve import Evolve
from cosmic.sample.initialbinarytable import InitialBinaryTable

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "cosmic_Params.ini"
M_LO, M_HI = 15.0, 150.0          # Msun, initial mass range
IMF_SLOPE = 2.3                   # Kroupa (2001) above 1 Msun
ZSUN = 0.014
Z_MIN, Z_MAX = 1e-4, 0.03         # COSMIC-SSE's valid metallicity range
FEH_MIN = np.log10(Z_MIN / ZSUN)  # -2.146
RECIPES = {"rapid": 3, "delayed": 4}
BH = 14                           # BSE stellar type of a black hole
SEED = 42
N_STARS = 20_000


def draw_imf(n, lo, hi, slope, rng):
    """Inverse-CDF draw from dN/dM ∝ M^-slope between lo and hi."""
    a = 1.0 - slope
    u = rng.uniform(size=n)
    return (lo**a + u * (hi**a - lo**a)) ** (1.0 / a)


def single_stars(m_init, z):
    """Initial table of single stars (each with its own Z), in COSMIC's convention."""
    n = len(m_init)
    z = np.broadcast_to(np.asarray(z, dtype=float), (n,))
    if np.any((z < Z_MIN * (1 - 1e-9)) | (z > Z_MAX * (1 + 1e-9))):
        raise SystemExit(f"metallicities outside COSMIC-SSE's range [{Z_MIN}, {Z_MAX}]")
    z = np.clip(z, Z_MIN, Z_MAX)
    return InitialBinaryTable.InitialBinaries(
        m1=m_init, m2=np.zeros(n), porb=np.full(n, -1.0), ecc=np.full(n, -1.0),
        tphysf=np.full(n, 13700.0), kstar1=np.ones(n), kstar2=np.full(n, 15.0),
        metallicity=z.copy())


def final_state(bcm):
    """Last row of each star: its remnant type and mass, in input order."""
    last = bcm.groupby("bin_num").tail(1).sort_values("bin_num")
    return last["kstar_1"].to_numpy(), last["mass_1"].to_numpy()


def default_bse():
    parsed = utils.parse_inifile(str(PARAMS))
    return next(p for p in parsed if isinstance(p, dict) and "remnantflag" in p)


def run(recipe, pool_path):
    rng = np.random.default_rng(SEED)
    with np.load(pool_path) as f:
        pool = f["feh"].astype(float)
    feh_max = np.log10(Z_MAX / ZSUN)
    inside = np.isfinite(pool) & (pool >= FEH_MIN) & (pool <= feh_max)
    feh = rng.choice(pool[inside], N_STARS, replace=False)
    m_init = draw_imf(N_STARS, M_LO, M_HI, IMF_SLOPE, rng)
    t0 = time.time()
    _, bcm, _, _ = Evolve.evolve(initialbinarytable=single_stars(m_init, ZSUN * 10**feh),
                                 BSEDict={**default_bse(), "remnantflag": RECIPES[recipe]})
    kstar, m_final = final_state(bcm)
    bh = kstar == BH
    print(f"{recipe}: {time.time() - t0:.0f} s; {bh.sum()} BHs, mass {m_final[bh].min():.2f} "
          f"to {m_final[bh].max():.2f} Msun")
    out = ROOT / "results" / f"cosmic_andrae_{recipe}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, feh=feh, m_init=m_init, kstar=kstar, m_final=m_final, recipe=recipe)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in RECIPES:
        raise SystemExit(__doc__)
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / "data" / "dr3_flame_pool.npz")
