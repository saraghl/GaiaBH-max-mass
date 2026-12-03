"""Helper module (not run directly): everything that builds the mock catalogs.

For each candidate system:
  1. a real Gaia DR3 star from the companion pool (scripts/01_pool.py)
  2. a BH mass from p(m | Z) at the star's true [M/H]; an orbit; the wobble a0 (step 3)
  3. the Gaia detection cuts for the chosen release (step 4)
Candidates are drawn until n_detected systems are DETECTED (any metallicity).
Then the detected systems get measurement errors (step 5).

Contents: config | companions (step 2) | orbits (step 3) | detection and errors (steps
4-5) | building the catalog | reading and writing files
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lib_model import (PARAM_NAMES, PARAM_NAMES_SLOPE, likelihood_data, sample_masses,
                       set_smooth_n)

HERE = Path(__file__).resolve().parents[1]     # repository root: config.yaml, data/, results/
DAYS_PER_YEAR = 365.25


# --------------------------------------------------------------------------- config

def _merge(base, extra):
    """Copy the nested dict `extra` over `base`, in place."""
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def load_config(path=HERE / "config.yaml", run=None):
    """The config, with one entry of its `runs` section on top (the argument, or the
    environment variable PISN_RUN; neither = the base settings). The environment variable
    PISN_POOL, if set, replaces companions.extract (the pool file's path on a cluster)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    run = run or os.environ.get("PISN_RUN")
    if run:
        _merge(cfg, cfg["runs"][run])
    if os.environ.get("PISN_POOL"):
        cfg["companions"]["extract"] = os.environ["PISN_POOL"]
    set_smooth_n(cfg["fixed"].get("smooth_n", 0.0))       # smooth join of L and m_cap (lib_model)
    return cfg


def fit_names(cfg):
    """The fitted parameters: PARAM_NAMES, plus alpha1 when fit.alpha_slope is true."""
    return PARAM_NAMES_SLOPE if (cfg.get("fit") or {}).get("alpha_slope") else PARAM_NAMES


def truth_vector(cfg, names=None):
    """Reference values for `names` (default: the fitted ones, fit_names); alpha1 is 0 when
    the truth section does not set it."""
    names = fit_names(cfg) if names is None else names
    return np.array([cfg["truth"].get(p, 0.0) if p == "alpha1" else cfg["truth"][p]
                     for p in names])


# ------------------------------------------------------------- companions (step 2)
# Source: our random Gaia DR3 download with Andrae, Rix & Chandra (2023) table 1
# metallicities (XGBoost, from XP spectra) and DR3 FLAME masses (00a_companion_pool.py).
# Metallicity is [M/H] = log10(Z / Z_sun), Z_sun = 0.014: Andrae's mh_xgboost, and the same
# quantity as COSMIC's total-metal Z. The variable name `feh` is kept for the files, but
# it holds [M/H] everywhere.

STAR_COLUMNS = ("source_id", "feh", "parallax", "parallax_error", "g_mag")


def load_stars(path):
    """The companion pool (.npz); a relative path is taken from the repository root."""
    path = Path(path)
    if not path.is_absolute():
        path = HERE / path
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def load_pool(cfg):
    """The companion pool of this run: load_stars, then thin_pool."""
    return thin_pool(load_stars(cfg["companions"]["extract"]), cfg)


def thin_pool(stars, cfg):
    """With companions.poor_fraction = f (edge_mass, 2026-11-23): keep every pool star with
    [M/H] < companions.poor_cut and a random subset of the others, so that a share f of the
    pool is metal-poor. Both the mock hosts and epsilon then use this pool, so the fit stays
    consistent. Meaning: a metal-poor star is (f / (1 - f)) / (f0 / (1 - f0)) times more likely
    to host a BH than in the real pool (share f0). The metal-rich stars kept are a random
    subset, so their distances, magnitudes and masses are unchanged. f = null: no thinning.
    With companions.feh_max set, stars above it are dropped first (the analysis range)."""
    comp = cfg["companions"]
    fmax = comp.get("feh_max")
    if fmax is not None:            # analysis range: drop every pool star above feh_max
        n = len(stars["feh"])
        cut = np.isfinite(stars["feh"]) & (stars["feh"] <= fmax)
        stars = {k: (v[cut] if np.ndim(v) and len(v) == n else v) for k, v in stars.items()}
    f = comp.get("poor_fraction")
    if not f:
        return stars
    feh = stars["feh"]
    ok = np.isfinite(feh)
    poor = np.flatnonzero(ok & (feh < comp.get("poor_cut", -1.0)))
    rich = np.flatnonzero(ok & (feh >= comp.get("poor_cut", -1.0)))
    n_rich = int(round(len(poor) * (1.0 - f) / f))
    if n_rich > len(rich):
        raise ValueError(f"poor_fraction {f} is below the pool's own share "
                         f"{len(poor) / (len(poor) + len(rich)):.3f}")
    rng = np.random.default_rng([cfg["seed"], 7])
    keep = np.sort(np.concatenate([poor, rng.choice(rich, n_rich, replace=False)]))
    n = len(feh)
    return {k: (v[keep] if np.ndim(v) and len(v) == n else v) for k, v in stars.items()}


# ----------------------------------------------------------------- orbits (step 3)
# Each system gets a period, eccentricity and orientation (i, omega, Omega), independent
# of the BH mass. Kepler's law gives the size of the star's orbit; the parallax turns it
# into an angle on the sky, a0, the wobble Gaia measures:
#     a       = (M_BH + M_star)^(1/3) * P^(2/3)     [AU, Msun, yr]
#     a_star  = a * M_BH / (M_BH + M_star)          the star's own orbit (the BH is dark)
#     a0      = a_star * parallax                   [mas]
# e, i and omega do not change a0; they change how much of it shows on the sky (delta_theta
# below). Omega only rotates the orbit on the sky, so nothing uses it yet.

def draw_orbits(n, orb, rng):
    """n periods (days, log-uniform), eccentricities (uniform), cos i (isotropic), and
    omega, Omega (uniform). The two angles come from their own stream, so every other
    draw of a catalog stays what it was before they were added."""
    p_lo, p_hi = orb["period_days"]
    e_lo, e_hi = orb["ecc"]
    angles = rng.spawn(1)[0].uniform(0.0, 2.0 * np.pi, (2, n))
    return {
        "period": np.exp(rng.uniform(np.log(p_lo), np.log(p_hi), n)),
        "ecc": rng.uniform(e_lo, e_hi, n),
        "cos_i": rng.uniform(-1.0, 1.0, n),
        "omega": angles[0],
        "Omega": angles[1],
    }


def separation_au(m_bh, m_star, period_days):
    """Semi-major axis of the relative orbit (Kepler's third law), in AU."""
    return ((m_bh + m_star) * (np.asarray(period_days) / DAYS_PER_YEAR) ** 2) ** (1.0 / 3.0)


def wobble_mas(m_bh, m_star, period_days, parallax_mas):
    """a0: angular semi-major axis of the star's orbit around the centre of mass, in mas."""
    a_star = separation_au(m_bh, m_star, period_days) * m_bh / (m_bh + m_star)
    return a_star * parallax_mas


def orbit_geometry(cos_i, ecc, omega):
    """f = (delta_theta / a0)^2: the share of the orbit's size that shows as motion on the
    sky, Lam, El-Badry & Simon (arXiv:2411.00654) Eq. 4, from Penoyre+20 Eq. 17. Time
    average over a full orbit. As printed there, cos^2 omega sits where the standard omega
    has sin^2 omega (Penoyre's phi_v = omega + 90 deg): the same for a uniform omega."""
    sin2_i = 1.0 - np.asarray(cos_i) ** 2
    return 1.0 - sin2_i / 2.0 - (3.0 + sin2_i * (np.cos(omega) ** 2 - 2.0)) / 4.0 * np.asarray(ecc) ** 2


def delta_theta(a0, cos_i, ecc, omega):
    """Predicted astrometric excess noise (mas) of a single-star fit, Lam Eq. 4."""
    return a0 * np.sqrt(orbit_geometry(cos_i, ecc, omega))


# Along-scan error per CCD (not per field-of-view transit) against G: gaiamock's
# al_uncertainty_per_ccd_interp, the "EDR3 adjusted" line of Holl+23 (arXiv:2206.05439) Fig. 3
_G_NODES = (4, 5, 6, 7, 8.2, 8.4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
_SIGMA_AL_NODES = (0.4, 0.35, 0.15, 0.17, 0.23, 0.13, 0.13, 0.135, 0.125, 0.13, 0.15, 0.23,
                   0.36, 0.63, 1.05, 2.05, 4.1)


def sigma_al(g_mag):
    """sigma_AL(G) per CCD, mas. The error of one measurement: the same in every release."""
    return np.interp(g_mag, _G_NODES, _SIGMA_AL_NODES)


def predicted_ruwe(dtheta, g_mag):
    """ruwe of a single-star fit to a star with excess noise dtheta: Lam Eq. 3 rearranged."""
    return np.sqrt(1.0 + (dtheta / sigma_al(g_mag)) ** 2)


@lru_cache(maxsize=None)
def geometry_nodes(ecc_lo, ecc_hi, n_nodes=40, n_draws=200_000):
    """n_nodes equal-weight values of f for orbits from the mock's distribution, so an
    average over e, i and omega is a plain mean (always the same draws: deterministic)."""
    rng = np.random.default_rng(20261105)
    f = orbit_geometry(rng.uniform(-1.0, 1.0, n_draws), rng.uniform(ecc_lo, ecc_hi, n_draws),
                       rng.uniform(0.0, 2.0 * np.pi, n_draws))
    return np.quantile(f, (np.arange(n_nodes) + 0.5) / n_nodes)


# --------------------------------------------------- detection and errors (steps 4-5)
# Precision: DR3 parallax errors scaled to the release, error ∝ 1/sqrt(mission length).
# sigma_a0 = factor * sigma_parallax (Lam Eq. 7, without their simulation-based correction;
# Nagarajan+25 use gaiamock).
# Detection cuts, config gaia.cuts:
#     loose (Nagarajan et al. 2025, arXiv:2502.03527):
#         parallax / sigma_parallax > 5,  a0 / sigma_a0 > 5
#     dr3 (the DR3 acceptance cuts, Halbwachs+23; Lam Table 1):
#         parallax / sigma_parallax > 20000 d / P,  a0 / sigma_a0 > max(5, 158 / sqrt(P / d))
# Optional gaia.min_mass_function (Msun): the astrometric mass function of a dark companion,
#     f_M = m^3 / (m + m_star)^2, above it (the DR4 BH search, Gaia Collaboration 2026: 2 Msun).
# Optional gaia.min_mass_ratio: the companion mass above this multiple of the host's
#     (the DR4 BH search: M2,min > 2 M1).
# In both, the period below the per-release limit, and if config gaia.ruwe_min is set,
# the predicted ruwe above it (Lam Eqs. 3 and 4): this is where the orbital plane enters.
# The cuts use the true values (the expected signal-to-noise), not a noisy realisation.
# Mass error: sigma_M / M = sqrt( (3 sigma_parallax / parallax)^2 + floor^2 )
# (M ∝ parallax^-3, so the fractional parallax error triples; floor = the orbit fit).

def sigma_parallax(parallax_error_dr3, gaia, release):
    """DR3 parallax error scaled to a release: more observations, error ∝ 1/sqrt(time)."""
    months = gaia["baseline_months"]
    return parallax_error_dr3 * np.sqrt(months["DR3"] / months[release])


def mass_function_ok(m_bh, m_star, gaia):
    """True where the astrometric mass function m^3 / (m + m_star)^2 passes
    gaia.min_mass_function and m_bh / m_star passes gaia.min_mass_ratio (each always True
    when it is not set)."""
    ok = np.ones(np.broadcast(m_bh, m_star).shape, dtype=bool)
    f_min, q_min = gaia.get("min_mass_function"), gaia.get("min_mass_ratio")
    if f_min:
        ok &= m_bh**3 / (m_bh + m_star) ** 2 > f_min
    if q_min:
        ok &= m_bh > q_min * m_star
    return ok


def detected(systems, gaia, release):
    """Boolean mask: which systems pass the detection cuts. The mass-function cut needs
    m_bh and m_star in `systems` (skipped where they are absent)."""
    sig_par = sigma_parallax(systems["parallax_error"], gaia, release)
    sig_a0 = gaia["sigma_a0_over_sigma_parallax"] * sig_par
    period = systems["period"]
    if gaia.get("cuts", "loose") == "dr3":
        par_min = 20000.0 / period
        a0_min = np.maximum(gaia["min_a0_snr"], 158.0 / np.sqrt(period))
    else:
        par_min, a0_min = gaia["min_parallax_snr"], gaia["min_a0_snr"]
    passed = ((systems["parallax"] / sig_par > par_min)
              & (systems["a0"] / sig_a0 > a0_min)
              & (period < gaia["max_period_days"][release]))
    if gaia.get("ruwe_min"):
        dtheta = delta_theta(systems["a0"], systems["cos_i"], systems["ecc"], systems["omega"])
        passed = passed & (predicted_ruwe(dtheta, systems["g_mag"]) > gaia["ruwe_min"])
    if (gaia.get("min_mass_function") or gaia.get("min_mass_ratio")) and "m_bh" in systems:
        passed = passed & mass_function_ok(systems["m_bh"], systems["m_star"], gaia)
    return passed


def mass_error(systems, gaia, errors, release):
    """Fractional (log-normal) mass error per system: errors.mass_fraction for every system
    if set (agreed 2026-11-12: 0.03, as published for Gaia BH1-BH3 with spectroscopic
    follow-up, 1.9-3.8%), else the parallax-based formula used before."""
    if errors.get("mass_fraction") is not None:
        return np.full(len(systems["parallax"]), float(errors["mass_fraction"]))
    sig_par = sigma_parallax(systems["parallax_error"], gaia, release)
    from_parallax = errors["mass_parallax_factor"] * sig_par / systems["parallax"]
    return np.sqrt(from_parallax**2 + errors["mass_floor"] ** 2)


# [M/H] precision of Gaia XP metallicities against G, from Andrae, Rix & Chandra (2023):
# 0.10 dex overall (p. 6, cross-validation; taken for G <= 14), about 0.2 at G = 16 and
# 0.17-0.32 at G = 17.65 attributable to XGBoost (p. 8; we take 0.25). Linear in between and
# flat outside: the interpolation is our choice.
_FEH_ERR_G = (14.0, 16.0, 17.65)
_FEH_ERR = (0.10, 0.20, 0.25)


def sigma_feh(g_mag):
    """Per-star [M/H] error (dex) from G, for errors.feh = "andrae"."""
    return np.interp(g_mag, _FEH_ERR_G, _FEH_ERR)


def feh_error(cat, errors):
    """[M/H] error of each catalog star: errors.feh is 0, a number (dex), or "andrae"."""
    if errors["feh"] == "andrae":
        return sigma_feh(np.asarray(cat["g_mag"], dtype=float))
    return np.full(len(cat["g_mag"]), float(errors["feh"]))


def selection_function(cat, cfg, rng):
    """Step 6: P_det(m | star) for every star in the catalog, by injection.

    For each star, draw n_orbits random orbits from the same distribution as the mock
    (config `orbits`), put a BH of each mass on the grid on every one of those orbits,
    and record the fraction that passes the detection cuts. Using the same orbits at
    every mass makes each curve smooth in m. Each star's own mass (m_star column) is used
    when present. Returns (mass grid, table of shape (n_stars, n_mass)). With selection
    switched off, P_det = 1 everywhere."""
    sf, orb, gaia = cfg["selection_function"], cfg["orbits"], cfg["gaia"]
    lo, hi = sf["mass_range"]
    m_grid = np.exp(np.linspace(np.log(lo), np.log(hi), sf["n_mass"]))
    n = len(cat["parallax"])
    if not gaia["selection"]:
        return m_grid, np.ones((n, len(m_grid)))
    pdet = np.empty((n, len(m_grid)))
    m_star = (np.asarray(cat["m_star"], dtype=float) if "m_star" in cat
              else np.full(n, float(orb["m_star"])))
    for i in range(n):
        orbits = draw_orbits(sf["n_orbits"], orb, rng)
        period = orbits["period"][None, :]
        injected = {"parallax": cat["parallax"][i], "parallax_error": cat["parallax_error"][i],
                    "period": period,
                    "a0": wobble_mas(m_grid[:, None], m_star[i], period, cat["parallax"][i]),
                    "ecc": orbits["ecc"][None, :], "cos_i": orbits["cos_i"][None, :],
                    "omega": orbits["omega"][None, :],
                    "m_bh": m_grid[:, None], "m_star": m_star[i]}
        if "g_mag" in cat:
            injected["g_mag"] = cat["g_mag"][i]
        pdet[i] = detected(injected, gaia, gaia["release"]).mean(axis=1)
    return m_grid, pdet


def min_period_days(a_need, c):
    """Shortest period [d] at which the star's orbit a_star = c P_yr^(2/3) reaches a_need [AU]."""
    return DAYS_PER_YEAR * (a_need / c) ** 1.5


def pdet_orbit_average(parallax, parallax_error, m_star, m_grid, cfg, g_mag=None):
    """P_det(m | star): the fraction of all orbits that pass the cuts, computed exactly
    (the same as drawing many random orbits and counting, without the sampling noise).

    Kepler for a dark companion: a_star = c P_yr^(2/3) [AU], with c = m / (m + m_star)^(2/3)
    (masses in Msun), which depends only on the two masses. Each cut asks for a_star above
    some size a_need, i.e. P above min_period_days(a_need, c) = (a_need / c)^(3/2) yr:
        a0 cut:    a0 / sigma_a0 > 5             a_need = 5 sigma_a0 / parallax
        ruwe cut:  a0 sqrt(f) > 0.98 sigma_AL    a_need = 0.98 sigma_AL / (parallax sqrt(f)),
                   so the period limit scales as f^(-3/4); averaged over f (geometry_nodes)
    The dr3 cuts add P > 20000 d / (parallax SNR), and a0 / sigma_a0 > 158 / sqrt(P / d),
    which solved for P gives P_yr > (158 sigma_a0 / (c parallax sqrt(365.25)))^(6/7).
    With P log-uniform on [p_lo, p_hi] (and below the release's period limit), the
    detected fraction is the share of ln P above the highest limit; with the loose cuts,
    0 if the parallax cut fails. Returns (n_stars, n_mass)."""
    orb, gaia = cfg["orbits"], cfg["gaia"]
    release = gaia["release"]
    parallax = np.asarray(parallax, dtype=float)[:, None]
    if not gaia["selection"]:
        return np.ones((len(parallax), len(m_grid)))
    sig_par = sigma_parallax(np.asarray(parallax_error, dtype=float), gaia, release)[:, None]
    sig_a0 = gaia["sigma_a0_over_sigma_parallax"] * sig_par
    m_s = np.asarray(m_star, dtype=float)[:, None]
    m = np.asarray(m_grid, dtype=float)[None, :]
    c = m / (m + m_s) ** (2.0 / 3.0)          # a_star = c P_yr^(2/3) [AU]
    dr3 = gaia.get("cuts", "loose") == "dr3"
    with np.errstate(divide="ignore", invalid="ignore"):
        p_cut = min_period_days(gaia["min_a0_snr"] * sig_a0 / parallax, c)
        if dr3:
            p_cut = np.maximum(p_cut, DAYS_PER_YEAR * (
                158.0 * sig_a0 / (c * parallax * np.sqrt(DAYS_PER_YEAR))) ** (6.0 / 7.0))
            p_cut = np.maximum(p_cut, 20000.0 * sig_par / parallax)
    p_lo, p_hi = orb["period_days"]
    p_top = min(p_hi, gaia["max_period_days"][release])

    def share_above(limit):
        return np.clip((np.log(p_top) - np.log(np.maximum(limit, p_lo))) / np.log(p_hi / p_lo),
                       0.0, 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        if gaia.get("ruwe_min"):
            sal = sigma_al(np.asarray(g_mag, dtype=float))[:, None]
            # face-on circular orbit (f = 1); smaller f needs P longer by f^(-3/4)
            p_ruwe = min_period_days(np.sqrt(gaia["ruwe_min"] ** 2 - 1.0) * sal / parallax, c)
            nodes = geometry_nodes(*orb["ecc"])
            frac = sum(share_above(np.maximum(p_cut, p_ruwe * f ** -0.75)) for f in nodes) / len(nodes)
        else:
            frac = share_above(p_cut)
    parallax_ok = parallax > 0 if dr3 else parallax / sig_par > gaia["min_parallax_snr"]
    return np.where(parallax_ok & mass_function_ok(m, m_s, gaia), frac, 0.0)


def pool_selection_table(stars, cfg, chunk=50_000):
    """For Jay's selection term epsilon (lib_model.log_epsilon): P_det(m | star) for EVERY
    star in the companion pool (detected or not), summed within narrow [M/H] bins
    (selection_function.feh_bin wide). p(m | Z) depends on the star only through [M/H],
    so stars in one bin can be added up once here; the fit then sums over bins (~60)
    instead of stars (~500,000). Within a bin of width w the edge moves by |beta| w.
    Returns feh (mean of each bin), count, pdet_sum (n_bins, n_mass), m_grid, n_stars."""
    sf = cfg["selection_function"]
    bin_width = sf["feh_bin"]
    lo, hi = sf["mass_range"]
    m_grid = np.exp(np.linspace(np.log(lo), np.log(hi), sf["n_mass"]))
    keep = np.flatnonzero(np.isfinite(stars["feh"]))
    feh = stars["feh"][keep].astype(float)
    m_star = (stars["m_star"][keep] if "m_star" in stars
              else np.full(len(keep), float(cfg["orbits"]["m_star"])))
    k = np.floor((feh - feh.min()) / bin_width).astype(int)
    n_bins = k.max() + 1
    pdet_sum = np.zeros((n_bins, len(m_grid)))
    for s in range(0, len(keep), chunk):
        rows = keep[s:s + chunk]
        p = pdet_orbit_average(stars["parallax"][rows], stars["parallax_error"][rows],
                               m_star[s:s + chunk], m_grid, cfg,
                               stars["g_mag"][rows] if "g_mag" in stars else None)
        for j in range(len(m_grid)):
            pdet_sum[:, j] += np.bincount(k[s:s + chunk], weights=p[:, j], minlength=n_bins)
    count = np.bincount(k, minlength=n_bins)
    used = count > 0
    return {"feh": np.bincount(k, weights=feh, minlength=n_bins)[used] / count[used],
            "count": count[used], "pdet_sum": pdet_sum[used], "m_grid": m_grid,
            "n_stars": len(keep),
            # the pool's [M/H] histogram on the same bins (empty bins included), for
            # p_pool([M/H]) when the fit averages over true metallicities (pool_density)
            "hist_lo": float(feh.min()), "hist_width": bin_width, "hist_count": count}


def pool_density(feh, table):
    """p_pool([M/H]): density of the pool's metallicities (histogram of pool_selection_table,
    the bins epsilon uses), 0 outside the pool's range."""
    k = np.floor((np.asarray(feh) - table["hist_lo"]) / table["hist_width"]).astype(int)
    inside = (k >= 0) & (k < len(table["hist_count"]))
    dens = table["hist_count"][np.clip(k, 0, len(table["hist_count"]) - 1)] \
        / (table["n_stars"] * table["hist_width"])
    return np.where(inside, dens, 0.0)


def fit_data(cat, samples, cfg, rng, pool_table=None):
    """likelihood_data for one catalog, with the selection chosen by
    selection_function.method: 'epsilon' (Jay's; pool_table from pool_selection_table)
    or 'per_star' (P_det for each catalog star). The per-star P_det is computed either
    way (for the plots). With cfg["ignore_selection"] the fit pretends nothing was missed
    (P_det = 1), on the prior of the fit with selection: this shows the bias selection
    would cause. Returns (data, m_grid, per-star pdet)."""
    m_grid, pdet = selection_function(cat, cfg, rng)
    check_pdet_grid(cat, cfg, m_grid)
    if cfg["selection_function"]["method"] == "epsilon":
        if pool_table is None:
            raise ValueError("method 'epsilon' needs the pool table (pool_selection_table)")
    else:
        pool_table = None
    fixed = cfg["fixed"]
    feh_s = feh_w = None
    feh_err = np.asarray(cat.get("feh_err", np.zeros(len(cat["feh"]))), dtype=float)
    if np.any(feh_err > 0):
        # Mandel, Farr & Gair 2019 Eq. 10 with theta = (m, [M/H]): samples of each star's
        # true [M/H] for a flat prior (a Gaussian around the observed value), paired with the
        # mass samples; p_pop = p_pool([M/H]) p(m | [M/H]) puts the pool density in the
        # numerator (feh_w). Drawn after everything else, so other draws are unchanged.
        if pool_table is None:
            raise ValueError("[M/H] errors need selection_function.method 'epsilon'")
        n_s = samples.shape[1] if samples is not None else cfg["errors"]["n_mass_samples"]
        feh_s = cat["feh"][:, None] + feh_err[:, None] * rng.standard_normal((len(feh_err), n_s))
        feh_w = pool_density(feh_s, pool_table)
    data = likelihood_data(cat["feh"], cat["m_obs"], samples, m_grid, pdet,
                           fixed["m_min"], fixed["delta_m"], pool=pool_table,
                           feh_samples=feh_s, feh_weights=feh_w)
    if cfg.get("ignore_selection"):
        prior_range = data.get("feh_prior")
        data = likelihood_data(cat["feh"], cat["m_obs"], samples, m_grid, np.ones_like(pdet),
                               fixed["m_min"], fixed["delta_m"])
        if prior_range is not None:
            data["feh_prior"] = prior_range
    return data, m_grid, pdet


def check_pdet_grid(cat, cfg, m_grid):
    """Stop if the P_det grid does not reach the highest edge the priors allow for these
    stars (beyond it P_det would silently be held at its last value). The maximum mass never
    exceeds m_cap (hard min or smooth join), so the cap's prior bounds it too.
    Raises RuntimeError, not SystemExit: in a multiprocessing worker SystemExit kills the
    worker without returning a result and Pool.map then waits forever."""
    pr = cfg["priors"]
    top_edge = max(pr["m0"][1] + max(pr["beta"][0] * f, pr["beta"][1] * f)
                   for f in (cat["feh"].min(), cat["feh"].max()))
    if "m_cap" in pr:
        top_edge = min(top_edge, pr["m_cap"][1])
    if top_edge > m_grid[-1]:
        raise RuntimeError(f"selection_function.mass_range tops out at {m_grid[-1]:.0f} Msun, "
                         f"but the priors allow edges up to {top_edge:.0f} Msun for this "
                         "catalog: raise the upper end of mass_range in config.yaml.")


# ------------------------------------------------------------ building the catalog

def simulate_systems(stars, idx, cfg, rng):
    """Steps 2-4 for the stars at positions idx: BH mass, orbit, wobble, detection."""
    sys_ = {k: stars[k][idx] for k in STAR_COLUMNS}
    sys_["feh"] = sys_["feh"].astype(float)
    fixed, orb, gaia = cfg["fixed"], cfg["orbits"], cfg["gaia"]
    sys_["m_true"] = sample_masses(sys_["feh"], truth_vector(cfg, PARAM_NAMES_SLOPE), fixed["m_min"],
                                   fixed["delta_m"], rng)
    sys_.update(draw_orbits(len(idx), orb, rng))
    # the companion's own mass from the pool (Gaia DR3 FLAME), else the config fallback
    sys_["m_star"] = (stars["m_star"][idx].astype(float) if "m_star" in stars
                      else np.full(len(idx), float(orb["m_star"])))
    sys_["a0"] = wobble_mas(sys_["m_true"], sys_["m_star"], sys_["period"], sys_["parallax"])
    sys_["m_bh"] = sys_["m_true"]                      # for the optional mass-function cut
    sys_["detected"] = (detected(sys_, gaia, gaia["release"]) if gaia["selection"]
                        else np.ones(len(idx), bool))
    return sys_


def draw_detected(stars, pool, n_want, cfg, rng, batch_factor=5):
    """Draw candidates from `pool` (star positions), in random order, until n_want are
    detected. Returns the detected systems and how many candidates it took (counted up
    to the last one needed, not whole batches)."""
    kept, n_tried, used, n_have = [], 0, set(), 0
    while n_have < n_want:
        n_left = n_want - n_have
        idx = rng.choice(pool, size=max(batch_factor * n_left, 200), replace=False)
        idx = np.array([i for i in idx if i not in used])
        used.update(idx.tolist())
        sys_ = simulate_systems(stars, idx, cfg, rng)
        hits = np.flatnonzero(sys_["detected"])
        if len(hits) >= n_left:               # enough: stop at the n_left-th detection
            hits = hits[:n_left]
            n_tried += hits[-1] + 1
        else:
            n_tried += len(idx)
        kept.append({k: v[hits] for k, v in sys_.items()})
        n_have += len(hits)
    out = {k: np.concatenate([b[k] for b in kept]) for k in kept[0]}
    return out, n_tried


def add_errors(cat, cfg, rng):
    """Step 5: measured mass and [M/H], and per-object mass posterior samples."""
    err, gaia = cfg["errors"], cfg["gaia"]
    n = len(cat["m_true"])
    cat["feh_true"] = cat["feh"]
    if not err["enabled"]:
        cat["s"] = np.zeros(n)
        cat["m_obs"] = cat["m_true"].copy()
        cat["feh_err"] = np.zeros(n)
        return cat, None
    cat["s"] = mass_error(cat, gaia, err, gaia["release"])
    cat["m_obs"] = cat["m_true"] * np.exp(cat["s"] * rng.standard_normal(n))
    cat["feh_err"] = feh_error(cat, err)
    cat["feh"] = cat["feh_true"] + cat["feh_err"] * rng.standard_normal(n)
    # Posterior samples of each mass, for a prior flat in ln m (pi(m) ∝ 1/m): with a
    # log-normal measurement this is again log-normal around m_obs. The 1/m prior must
    # be divided out when these samples are used in the population likelihood.
    k = err["n_mass_samples"]
    samples = cat["m_obs"][:, None] * np.exp(cat["s"][:, None] * rng.standard_normal((n, k)))
    return cat, samples


def make_catalog(cfg, rng, stars=None):
    """Detected mock catalog; returns (catalog, mass samples or None, candidates tried)."""
    if stars is None:
        stars = load_pool(cfg)
    pool = np.flatnonzero(np.isfinite(stars["feh"]))
    sys_, tried = draw_detected(stars, pool, cfg["catalog"]["n_detected"], cfg, rng)
    cat = {k: v for k, v in sys_.items() if k != "detected"}
    cat, samples = add_errors(cat, cfg, rng)
    return cat, samples, tried


# ------------------------------------------------------------ reading and writing

CATALOG_COLUMNS = ("source_id", "feh", "feh_err", "m_obs", "s", "feh_true", "m_true",
                   "parallax", "parallax_error", "g_mag", "m_star", "period", "ecc",
                   "cos_i", "omega", "Omega", "a0")


def save_catalog(cat, path, samples=None, samples_path=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in CATALOG_COLUMNS if c in cat]
    pd.DataFrame({c: cat[c] for c in cols}).to_csv(path, index=False, float_format="%.6f")
    if samples is not None:
        np.savez(samples_path, m=samples.astype(np.float32), source_id=cat["source_id"],
                 prior="1/m")


def load_catalog(path):
    df = pd.read_csv(path)
    return {c: df[c].to_numpy() for c in df.columns}
