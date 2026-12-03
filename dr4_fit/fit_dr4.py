"""Rough fit of the population model to the Gaia DR4 'solid' BHs (Gaia Collaboration 2026, Table 1).

Sample: astrometric solutions (O, A) with 100 < P < 4400 d around normal stars (drops the sdB
stars BH6/BH10, the WD BH21, the SB1 BH4 at 1.9 d and BH17 at 21.6 d): 21 BHs.
[M/H]: Andrae et al. (2023), as in our pool; BH14 (no Andrae value) takes the table's ESP-HS
value, clipped to the pool's upper limit of 0.25.
Masses: split log-normal posterior samples from the table's asymmetric errors.
Selection: our DR4 selection (epsilon over the pool), with the pool thinned to a metal-poor
share f (companions.poor_fraction; None = real pool).

    python dr4_fit/fit_dr4.py [f] [slope] [per_star] [dr3] [fm=2]     from the repository root
    slope:    also fit alpha1, alpha(Z) = alpha + alpha1 [M/H]
    per_star: per-star selection (P_det of each DR4 host), not epsilon over the pool
    dr3:      the DR3 acceptance cuts (gaia.cuts = dr3) in place of the loose ones
    fm=X:     astrometric mass function above X Msun (gaia.min_mass_function; DR4 used 2)
    dr4cuts:  the cuts of the DR4 BH search (Gaia Collaboration 2026): parallax / sigma > 7,
              f_M > 2 Msun and m_BH > 2 m_star
    sig_g:    for each host, the parallax error of a single star of its G (median of the pool)
              in place of the published one, which the orbit fit can shrink or inflate
    drop=A,B: leave these BHs out (e.g. drop=BH3)
    with_sdb: also keep the BHs around hot subdwarfs (BH6, BH10), whose XP [M/H] is less reliable
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lib_mock import load_config, load_stars, thin_pool, pool_selection_table, fit_data  # noqa
from lib_model import run_nested, PARAM_NAMES, PARAM_NAMES_SLOPE  # noqa

HERE = Path(__file__).resolve().parent
FLAGS = ("slope", "per_star", "dr3", "dr4cuts", "sig_g")
SLOPE = "slope" in sys.argv[1:]
PER_STAR = "per_star" in sys.argv[1:]
DR3_CUTS = "dr3" in sys.argv[1:]
DR4_CUTS = "dr4cuts" in sys.argv[1:]
SIG_G = "sig_g" in sys.argv[1:]
FM = next((float(a[3:]) for a in sys.argv[1:] if a.startswith("fm=")), None)
DROP = next((a[5:].split(",") for a in sys.argv[1:] if a.startswith("drop=")), [])
WITH_SDB = "with_sdb" in sys.argv[1:]
args = [a for a in sys.argv[1:] if a not in FLAGS + ("with_sdb",) and not a.startswith(("fm=", "drop="))]
f = None if not args or args[0] == "None" else float(args[0])
TAG = f"f{f}" + "".join(f"_{x}" for x, on in (("slope", SLOPE), ("per_star", PER_STAR),
                                              ("dr3", DR3_CUTS), ("dr4cuts", DR4_CUTS), ("sig_g", SIG_G),
                                              ("sdb", WITH_SDB)) if on) + (f"_fm{FM:g}" if FM else "")
TAG += "".join(f"_no{d}" for d in DROP)
NAMES = PARAM_NAMES_SLOPE if SLOPE else PARAM_NAMES

t = pd.read_csv(HERE / "dr4_sample.csv")
a = pd.read_csv(HERE / "dr4_bh_andrae.csv")[["name", "period_d", "mh_table", "mh_xgboost"]]
t = t.merge(a, on="name")
keep = t.host.isin(["star", "sdB"] if WITH_SDB else ["star"]) & ~t.name.isin(DROP) & t.type.isin(["O", "A"]) & (t.period_d > 100) & (t.period_d < 4400)
t = t[keep].reset_index(drop=True)
feh = t.mh_xgboost.fillna(t.mh_table).clip(upper=0.25).to_numpy(float)
print(f"{len(t)} BHs: {', '.join(t.name)}")
print(f"  [M/H] < -1: {list(t.name[feh < -1])};  < -1.31: {list(t.name[feh < -1.31])}")

cfg = load_config(run="dr4")
fmax = cfg["companions"].get("feh_max")
if fmax is not None and np.any(feh > fmax):
    print(f"  dropped above [M/H] = {fmax}: {list(t.name[feh > fmax])}")
    t, feh = t[feh <= fmax].reset_index(drop=True), feh[feh <= fmax]
cfg["companions"]["poor_fraction"] = f
if PER_STAR:
    cfg["selection_function"]["method"] = "per_star"
if DR3_CUTS:
    cfg["gaia"]["cuts"] = "dr3"
if FM:
    cfg["gaia"]["min_mass_function"] = FM
if DR4_CUTS:
    cfg["gaia"].update(min_parallax_snr=7, min_mass_function=2.0, min_mass_ratio=2.0)
print(f"variant {TAG}")
stars = thin_pool(load_stars(cfg["companions"]["extract"]), cfg)
table = pool_selection_table(stars, cfg)

rng = np.random.default_rng(7)
K = cfg["errors"]["n_mass_samples"]
m = t.m_bh.to_numpy(float)
s_hi, s_lo = np.log1p(t.m_bh_hi / m).to_numpy(), -np.log1p(-t.m_bh_lo / m).to_numpy()
z = rng.standard_normal((len(m), K))
samples = m[:, None] * np.exp(np.where(z > 0, s_hi[:, None], s_lo[:, None]) * z)
# DR3-like parallax error for the per-star P_det (not used by the epsilon likelihood)
months = cfg["gaia"]["baseline_months"]
plx_err_dr3 = t.parallax_err.to_numpy(float) * np.sqrt(months["DR4"] / months["DR3"])
if SIG_G:                                   # single-star DR3 error at the host's G (0.25 mag bins)
    g_pool, e_pool = np.asarray(stars["g_mag"], float), np.asarray(stars["parallax_error"], float)
    g_host = t.g_mag.to_numpy(float)
    plx_err_dr3 = np.array([np.median(e_pool[np.abs(g_pool - g) < 0.125]) for g in g_host])
    print("  sigma_parallax(G) / published: " + ", ".join(
        f"{n} {r:.2f}" for n, r in zip(t.name, plx_err_dr3 / (t.parallax_err.to_numpy(float) * np.sqrt(months["DR4"] / months["DR3"])))))
cat = {"feh": feh, "m_obs": m, "parallax": t.parallax.to_numpy(float),
       "parallax_error": plx_err_dr3,
       "m_star": t.m_star.to_numpy(float), "g_mag": t.g_mag.to_numpy(float)}
data, _, _ = fit_data(cat, samples, cfg, rng, table)
flat, logz, _, _ = run_nested(data, cfg, rng, names=NAMES, pivot=float(feh.mean()))

q = np.percentile(flat, [5, 50, 95], axis=0)
print(f"pool f = {f}: ln Z = {logz:.2f}")
for i, p in enumerate(NAMES):
    print(f"  {p:6s} {q[1, i]:7.2f}  (90%: {q[0, i]:.2f} to {q[2, i]:.2f})   reference {cfg['truth'].get(p, 0.0)}")
if SLOPE:
    a_poor = flat[:, 0] + flat[:, 4] * -1.5
    print(f"  alpha at [M/H] = -1.5: {np.median(a_poor):.2f} (90%: {np.percentile(a_poor, 5):.2f} to "
          f"{np.percentile(a_poor, 95):.2f});  P(alpha1 > 0) = {np.mean(flat[:, 4] > 0):.2f}")

# metal-poor share: expected detected share below -1 at the posterior median, against f
from lib_model import m_max_of_feh  # noqa
th = np.median(flat, axis=0)
alpha, m0, beta, m_cap = th[:4]
alpha1 = th[4] if SLOPE else 0.0
mg = table["m_grid"]
x = table["feh"]
mmax = m_max_of_feh(x[:, None], m0, beta, m_cap)
from lib_model import shape  # noqa
pm = np.where(mg[None, :] < mmax, shape(mg[None, :], (alpha + alpha1 * x)[:, None], cfg["fixed"]["m_min"],
                                       cfg["fixed"]["delta_m"]), 0.0)
w = np.gradient(np.log(mg)) * mg                        # dm on the log grid
pm = pm / (pm * w).sum(axis=1, keepdims=True)
eps_bin = (table["pdet_sum"] * pm * w).sum(axis=1)    # sum over stars in bin of detection prob
poor = x < -1
share = eps_bin[poor].sum() / eps_bin.sum()
print(f"detected share below -1 for this pool: {share:.3f}   (DR4: {np.sum(feh < -1)}/{len(feh)} = "
      f"{np.mean(feh < -1):.3f})")
np.savez(HERE / f"fit_dr4_{TAG}.npz", samples=flat, names=NAMES, logz=logz, feh=feh, m=m, f=np.nan if f is None else f,
         share_poor=share)
