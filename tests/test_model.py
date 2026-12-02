import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lib_mock import (delta_theta, detected, draw_orbits, fit_data, load_config,  # noqa: E402
                      make_catalog, mass_error, orbit_geometry, pdet_orbit_average,
                      pool_selection_table, predicted_ruwe, selection_function, separation_au,
                      sigma_al, sigma_parallax, wobble_mas)
from lib_model import (likelihood_data, log_epsilon, log_likelihood,  # noqa: E402
                       log_posterior, log_prior, m_max_of_feh, norm_below, sample_masses,
                       shape, smoothing)

M_MIN, DELTA_M = 5.0, 5.0
THETA = (3.4, 25.0, -10.0)                      # alpha, m0, beta
BOUNDS = [(-2, 8), (10, 100), (-60, 60)]


def pdf_direct(m, feh, theta):
    """Normalised p(m | Z) by adaptive quadrature, as an independent reference.
    theta = (alpha, m0, beta) or (alpha, m0, beta, m_cap)."""
    alpha, m0, beta = theta[:3]
    m_max = min(m0 + beta * feh, theta[3]) if len(theta) == 4 else m0 + beta * feh
    norm = quad(lambda t: shape(t, alpha, M_MIN, DELTA_M), M_MIN, m_max, limit=200)[0]
    return np.where(m <= m_max, shape(m, alpha, M_MIN, DELTA_M), 0.0) / norm, m_max

def base_config():
    """config.yaml with the settings these tests were written for: no RUWE cut (several
    selection tests give no G magnitudes) and the earlier period limits. Tests of the RUWE cut
    and of the period limits set them explicitly (_cut_config)."""
    cfg = load_config()
    cfg["gaia"]["ruwe_min"] = None
    cfg["gaia"]["max_period_days"] = {"DR3": 4000, "DR4": 7000, "DR5": 10000}
    return cfg


def test_smoothing_limits_and_midpoint():
    s = smoothing(np.array([3.0, 5.0, 7.5, 10.0, 20.0]), M_MIN, DELTA_M)
    assert s[0] == 0 and s[1] == 0 and s[-1] == 1 and s[-2] == 1
    assert np.isclose(s[2], 0.5)                # f = 0 halfway through the turn-on
    assert np.all(np.diff(smoothing(np.linspace(5, 10, 300), M_MIN, DELTA_M)) >= 0)


def test_edge_formula():
    assert np.isclose(m_max_of_feh(0.0, 25.0, -10.0), 25.0)     # m0 is the edge at solar
    assert np.isclose(m_max_of_feh(-2.0, 25.0, -10.0), 45.0)
    assert np.allclose(m_max_of_feh(np.linspace(-2.5, 0.3, 20), 25.0, 0.0), 25.0)


def test_norm_matches_quadrature():
    for alpha, m_max in [(3.4, 45.0), (3.4, 10.5), (1.0, 30.0), (-0.5, 20.0)]:
        expected = quad(lambda t: shape(t, alpha, M_MIN, DELTA_M), M_MIN, m_max, limit=200)[0]
        assert np.isclose(norm_below(m_max, alpha, M_MIN, DELTA_M), expected, rtol=1e-4)


M_GRID = np.exp(np.linspace(np.log(5.0), np.log(300.0), 80))


def data_for(feh, m_obs, samples=None, pdet=None):
    """Likelihood inputs; P_det = 1 everywhere unless given."""
    feh = np.atleast_1d(np.asarray(feh, dtype=float))
    pdet = np.ones((len(feh), len(M_GRID))) if pdet is None else pdet
    return likelihood_data(feh, np.atleast_1d(np.asarray(m_obs, dtype=float)), samples,
                           M_GRID, pdet, M_MIN, DELTA_M)


def test_exact_mass_likelihood_is_the_population():
    # with P_det = 1 the denominator is the normalisation, so L_i = p(m_i | Z_i)
    feh = np.array([-1.7, -0.4, 0.2])
    m = np.array([30.0, 12.0, 8.0])
    expected = sum(np.log(pdf_direct(mi, fi, THETA)[0]) for mi, fi in zip(m, feh))
    got = log_likelihood(THETA, data_for(feh, m), M_MIN, DELTA_M, base_config()["n_grid"])
    assert np.isclose(got, expected, atol=2e-3)


THETA_CAP = (3.4, 25.0, -10.0, 35.0)            # alpha, m0, beta, m_cap: knee at [M/H] = -1


def test_centred_line_is_the_same_line():
    """uncenter: m0c + beta ([M/H] - pivot) and m0 + beta [M/H] give the same maximum mass
    at every metallicity, for one point and for rows of samples."""
    from lib_model import uncenter
    pivot, feh = -0.3, np.linspace(-2.5, 0.5, 31)
    theta_c = np.array([1.55, 20.553, -24.31, 42.9])            # alpha, m0c, beta, m_cap
    theta = uncenter(theta_c, pivot)
    assert np.isclose(theta[1], 13.26, atol=1e-3)
    assert np.allclose(theta_c[1] + theta_c[2] * (feh - pivot), theta[1] + theta[2] * feh)
    rows = np.vstack([theta_c, theta_c + [0.1, 2.0, 5.0, 1.0]])
    back = uncenter(rows, pivot)
    assert np.allclose(back[:, 1], rows[:, 1] - rows[:, 2] * pivot)
    assert np.allclose(back[:, [0, 2, 3]], rows[:, [0, 2, 3]])  # other parameters untouched


def test_smooth_join_limits():
    """m_max = [L^-n + m_cap^-n]^(-1/n): never above min(L, m_cap); 2^(-1/n) m_cap where
    L = m_cap; close to the hard min far from that point and for large n; hard min for
    n = 0; L exactly without a cap; L returned where L <= 0; no jump in slope."""
    feh = np.linspace(-2.5, 0.5, 301)
    m0, beta, cap, n = 25.0, -10.0, 35.0, 10.0              # L = m_cap at [M/H] = -1
    line = m0 + beta * feh
    hard = np.minimum(line, cap)
    soft = m_max_of_feh(feh, m0, beta, cap, n=n)
    assert np.all(soft <= hard + 1e-12)
    assert np.isclose(m_max_of_feh(-1.0, m0, beta, cap, n=n), 2 ** (-1 / n) * cap)
    far = np.abs(feh + 1.0) >= 1.0
    assert np.allclose(soft[far], hard[far], rtol=0.01)
    assert np.allclose(m_max_of_feh(feh, m0, beta, cap, n=1000.0), hard, rtol=1e-3)
    assert np.allclose(m_max_of_feh(feh, m0, beta, cap, n=0.0), hard)
    assert np.allclose(m_max_of_feh(feh, m0, beta, np.inf, n=n), line)
    assert m_max_of_feh(1.0, 5.0, -10.0, cap, n=n) == -5.0   # L <= 0: L, rejected by the prior
    d = np.diff(soft) / np.diff(feh)
    assert np.max(np.abs(np.diff(d))) < 1.0
    stack = m_max_of_feh(feh[None, :], np.array([[m0], [m0]]), np.array([[beta], [beta]]),
                         np.array([[cap], [np.inf]]), n=n)   # broadcasting over samples
    assert np.allclose(stack[0], soft) and np.allclose(stack[1], line)


def test_cap_formula():
    # hard min (n = 0), independent of the configured smooth_n
    assert np.isclose(m_max_of_feh(0.0, 25.0, -10.0, 35.0, n=0), 25.0)      # line above the knee
    assert np.isclose(m_max_of_feh(-1.0, 25.0, -10.0, 35.0, n=0), 35.0)     # the knee
    assert np.isclose(m_max_of_feh(-2.0, 25.0, -10.0, 35.0, n=0), 35.0)     # plateau below it
    assert np.isclose(m_max_of_feh(-2.0, 25.0, -10.0, n=0), 45.0)           # no cap: the line


def test_cap_above_all_masses_is_the_line_model():
    rng = np.random.default_rng(5)
    feh, m = rng.uniform(-2.5, 0.3, 50), rng.uniform(5.5, 22.0, 50)
    for d in (data_for(feh, m), {**data_for(feh, m), "pdet_one": False}):
        assert np.isclose(log_likelihood((*THETA, 1000.0), d, M_MIN, DELTA_M, 64),
                          log_likelihood(THETA, d, M_MIN, DELTA_M, 64))


def test_capped_likelihood_is_the_population():
    # two BHs on the plateau ([M/H] < -1), two on the line
    feh = np.array([-1.7, -1.2, -0.4, 0.2])
    m = np.array([30.0, 34.0, 12.0, 8.0])
    expected = sum(np.log(pdf_direct(mi, fi, THETA_CAP)[0]) for mi, fi in zip(m, feh))
    got = log_likelihood(THETA_CAP, data_for(feh, m), M_MIN, DELTA_M, base_config()["n_grid"])
    assert np.isclose(got, expected, atol=2e-3)
    # a BH above the plateau is impossible even where the line would allow it
    assert log_likelihood(THETA_CAP, data_for(-2.0, 38.0), M_MIN, DELTA_M, 64) == -np.inf
    assert np.isfinite(log_likelihood(THETA, data_for(-2.0, 38.0), M_MIN, DELTA_M, 64))


def test_exact_mass_above_edge_is_impossible():
    # a 30 Msun BH at solar metallicity sits above the 25 Msun edge
    assert log_likelihood(THETA, data_for(0.0, 30.0), M_MIN, DELTA_M, 64) == -np.inf


def test_config_grid_is_accurate():
    # denominator on the config grid vs the exact closed form (P_det = 1): for 100 BHs
    # the total ln L is off by < 0.02, far below the ~0.5 that corresponds to 1 sigma
    n_grid = base_config()["n_grid"]
    rng = np.random.default_rng(3)
    d = data_for(rng.uniform(-2.5, 0.3, 100), rng.uniform(5.5, 22.0, 100))
    exact = log_likelihood(THETA, d, M_MIN, DELTA_M, n_grid)          # closed-form shortcut
    on_grid = log_likelihood(THETA, {**d, "pdet_one": False}, M_MIN, DELTA_M, n_grid)
    fine = log_likelihood(THETA, {**d, "pdet_one": False}, M_MIN, DELTA_M, 4000)
    assert abs(exact - fine) < 1e-3          # the shortcut is the same integral
    assert abs(exact - on_grid) < 0.02


def test_denominator_with_selection_matches_quadrature():
    # P_det = 0 below ~12 Msun, 1 above: the denominator must integrate p(m) * P_det
    pdet = (M_GRID >= M_GRID[20]).astype(float)[None, :]
    p_of_m = lambda m: np.interp(np.log(m), np.log(M_GRID), pdet[0])   # as the code sees it
    feh, m_obs = -1.2, 20.0
    _, m_max = pdf_direct(0.0, feh, THETA)
    alpha = THETA[0]
    denom = quad(lambda m: shape(m, alpha, M_MIN, DELTA_M) * p_of_m(m), M_MIN, m_max,
                 limit=400, points=[M_GRID[19], M_GRID[20]])[0]
    expected = np.log(shape(m_obs, alpha, M_MIN, DELTA_M)) - np.log(denom)
    got = log_likelihood(THETA, data_for(feh, m_obs, pdet=pdet), M_MIN, DELTA_M, 4000)
    assert np.isclose(got, expected, atol=1e-3)


def test_mass_samples_reproduce_the_error_integral():
    # samples made with prior pi(m) ∝ 1/m: averaging p(m_s)/pi(m_s) must give the true
    # likelihood  ∫ p(m | Z) p(m_obs | m) dm  up to a constant that does not depend on
    # the parameters, so DIFFERENCES in ln L between two parameter sets must agree.
    # Wide errors (50%) on purpose: with narrow ones a wrong 1/pi weight nearly cancels
    # (weight 1 instead of m gives -0.05 here instead of the correct +0.06)
    feh, m_obs, s = -1.2, 15.0, 0.5
    rng = np.random.default_rng(9)
    samples = (m_obs * np.exp(s * rng.standard_normal(400_000)))[None, :]
    d = data_for(feh, m_obs, samples=samples)

    def true_ln_l(theta):
        _, m_max = pdf_direct(0.0, feh, theta)
        kernel = lambda m: np.exp(-0.5 * (np.log(m_obs / m) / s) ** 2) / m_obs
        return np.log(quad(lambda m: pdf_direct(m, feh, theta)[0] * kernel(m),
                           M_MIN, m_max, limit=200)[0])

    other = (2.0, 30.0, -5.0)
    got = (log_likelihood(THETA, d, M_MIN, DELTA_M, 4000)
           - log_likelihood(other, d, M_MIN, DELTA_M, 4000))
    assert np.isclose(got, true_ln_l(THETA) - true_ln_l(other), atol=0.005)


def test_likelihood_smooth_as_edge_moves():
    # the denominator's grid ends exactly at the edge, so moving the edge gives no jumps
    d = data_for(0.0, 12.0)
    ll = np.array([log_likelihood((3.4, m0, -10.0), d, M_MIN, DELTA_M, 64)
                   for m0 in np.linspace(24.0, 30.0, 400)])
    assert np.abs(np.diff(ll, 2)).max() < 1e-3


def test_stacked_walkers_match_single_calls():
    rng = np.random.default_rng(4)
    feh = rng.uniform(-2.5, 0.3, 20)
    m_obs = rng.uniform(5.5, 20.0, 20)
    samples = m_obs[:, None] * np.exp(0.2 * rng.standard_normal((20, 300)))
    pdet = np.clip(rng.uniform(0.5, 1.5, (20, len(M_GRID))), 0, 1)
    thetas = np.array([THETA, (2.0, 30.0, -5.0), (3.4, 25.0, -60.0)])
    for d in (data_for(feh, m_obs, pdet=pdet), data_for(feh, m_obs, samples, pdet)):
        stacked = log_posterior(thetas, d, M_MIN, DELTA_M, BOUNDS, 64)
        singles = [log_posterior(th, d, M_MIN, DELTA_M, BOUNDS, 64) for th in thetas]
        assert np.allclose(stacked, singles)


def test_sampled_masses_follow_population():
    rng = np.random.default_rng(1)
    m = sample_masses(np.full(4000, -1.5), THETA, M_MIN, DELTA_M, rng)
    _, m_max = pdf_direct(0.0, -1.5, THETA)
    assert m.min() >= M_MIN and m.max() <= m_max
    grid = np.linspace(M_MIN, m_max, 4000)
    pdf = pdf_direct(grid, -1.5, THETA)[0]
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid))])
    assert kstest(m, lambda t: np.interp(t, grid, cdf)).pvalue > 0.01


def test_sampled_masses_follow_capped_population():
    # at [M/H] = -1.5 the line would allow 40 Msun; the plateau stops the masses at 35
    rng = np.random.default_rng(2)
    m = sample_masses(np.full(4000, -1.5), THETA_CAP, M_MIN, DELTA_M, rng)
    _, m_max = pdf_direct(0.0, -1.5, THETA_CAP)
    assert np.isclose(m_max, 35.0) and m.max() <= 35.0
    grid = np.linspace(M_MIN, m_max, 4000)
    pdf = pdf_direct(grid, -1.5, THETA_CAP)[0]
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid))])
    assert kstest(m, lambda t: np.interp(t, grid, cdf)).pvalue > 0.01


def test_gaussian_prior_factor():
    from lib_model import gauss_terms
    feh = np.array([-2.5, 0.3])
    bounds = BOUNDS + [(20, 100)]
    cfg = {"gauss_priors": {"m_cap": [45.0, 3.6]}}
    gauss = gauss_terms(cfg, ("alpha", "m0", "beta", "m_cap"))
    assert gauss == ((3, 45.0, 3.6),)
    at_mean = log_prior((*THETA, 45.0), bounds, feh, M_MIN, DELTA_M, gauss)
    one_sigma = log_prior((*THETA, 48.6), bounds, feh, M_MIN, DELTA_M, gauss)
    assert np.isclose(at_mean, 0.0) and np.isclose(one_sigma, -0.5)
    assert log_prior((*THETA, 48.6), bounds, feh, M_MIN, DELTA_M) == 0.0   # flat without it


def test_kepler_earth_and_gaia_bh1():
    # Earth around the Sun: 1 AU in one year
    assert np.isclose(separation_au(0.0, 1.0, 365.25), 1.0)
    # Gaia BH1 (El-Badry et al. 2023): 9.62 + 0.93 Msun, P = 185.6 d -> a = 1.40 AU
    assert np.isclose(separation_au(9.62, 0.93, 185.6), 1.40, rtol=0.01)
    # its wobble: star's share of the orbit, seen at parallax 2.09 mas
    a0 = wobble_mas(9.62, 0.93, 185.6, 2.09)
    assert np.isclose(a0, 1.40 * 9.62 / 10.55 * 2.09, rtol=0.01)


def test_wobble_scaling():
    # twice as close -> twice the angle; heavier BH -> bigger wobble
    assert np.isclose(wobble_mas(10, 1, 1000, 2.0), 2 * wobble_mas(10, 1, 1000, 1.0))
    assert wobble_mas(20, 1, 1000, 1.0) > wobble_mas(10, 1, 1000, 1.0)


def test_orbit_distributions():
    rng = np.random.default_rng(6)
    orb = {"period_days": [100, 3000], "ecc": [0.0, 0.9]}
    o = draw_orbits(20000, orb, rng)
    assert o["period"].min() >= 100 and o["period"].max() <= 3000
    # log-uniform: ln P is uniform
    lo, hi = np.log(100), np.log(3000)
    assert kstest((np.log(o["period"]) - lo) / (hi - lo), "uniform").pvalue > 0.01
    assert kstest(o["ecc"] / 0.9, "uniform").pvalue > 0.01
    # isotropic: cos i uniform on [-1, 1]
    assert kstest((o["cos_i"] + 1) / 2, "uniform").pvalue > 0.01


GAIA = {"baseline_months": {"DR3": 34, "DR4": 66, "DR5": 126}, "min_parallax_snr": 5,
        "min_a0_snr": 5, "sigma_a0_over_sigma_parallax": 1.0,
        "max_period_days": {"DR3": 4000, "DR4": 7000, "DR5": 10000}}


def test_release_precision_scaling():
    assert np.isclose(sigma_parallax(0.1, GAIA, "DR3"), 0.1)
    assert np.isclose(sigma_parallax(0.1, GAIA, "DR4"), 0.1 * np.sqrt(34 / 66))
    assert sigma_parallax(0.1, GAIA, "DR5") < sigma_parallax(0.1, GAIA, "DR4")


def test_detection_cuts():
    f = np.sqrt(34 / 66)                       # DR4 factor on DR3 errors
    base = {"parallax": np.full(4, 1.0), "parallax_error": np.full(4, 0.1 / f),
            "a0": np.full(4, 1.0), "period": np.full(4, 500.0)}
    # DR4 sigma_parallax = 0.1 mas: parallax and a0 SNR = 10, period well below the limit
    base["parallax"][1] = 0.4                  # parallax SNR 4: fails
    base["a0"][2] = 0.4                        # wobble SNR 4: fails
    base["period"][3] = 7500.0                 # above the DR4 limit of 7000 d: fails
    assert list(detected(base, GAIA, "DR4")) == [True, False, False, False]
    assert detected(base, GAIA, "DR5")[3]      # but below the DR5 limit of 10000 d
    # (DR5's smaller errors also rescue the SNR-4 cases, so check only the period one)


def test_mass_error_at_the_cut():
    # at parallax SNR = 5: 3 / 5 = 0.6 from the parallax, plus a 5% floor in quadrature
    f = np.sqrt(34 / 66)
    sys_ = {"parallax": np.array([1.0]), "parallax_error": np.array([0.2 / f])}
    errs = {"mass_parallax_factor": 3.0, "mass_floor": 0.05}
    assert np.isclose(mass_error(sys_, GAIA, errs, "DR4")[0], np.hypot(0.6, 0.05))


def test_selection_function_by_injection():
    cfg = base_config()
    f = np.sqrt(34 / 66)                       # DR4 factor on DR3 errors
    cat = {"parallax": np.array([1.0, 0.467, 0.10]),
           # star 0: precise; star 1: borderline (like the worst star in our pool);
           # star 2: parallax SNR < 5 in DR4, fails for every mass
           "parallax_error": np.array([0.02, 0.117, 0.04 / f])}
    m_grid, pdet = selection_function(cat, cfg, np.random.default_rng(10))
    assert np.allclose(pdet[0], 1.0)
    assert np.allclose(pdet[2], 0.0)
    assert np.all(np.diff(pdet[1]) >= 0)       # rises with BH mass (bigger wobble)
    assert pdet[1][0] < 0.95 and np.isclose(pdet[1][-1], 1.0)


def test_companion_mass_from_pool_and_fallback():
    cfg = base_config()
    rng = np.random.default_rng(11)
    n = 3000
    stars = {"source_id": np.arange(n), "feh": rng.uniform(-2.5, 0.25, n).astype(np.float32),
             "parallax": rng.uniform(0.5, 2.0, n), "parallax_error": np.full(n, 0.03),
             "g_mag": np.full(n, 14.0), "m_star": rng.uniform(0.8, 4.0, n).astype(np.float32)}
    cat, _, _ = make_catalog(cfg, rng, stars)
    own = stars["m_star"][cat["source_id"]].astype(float)
    assert np.allclose(cat["m_star"], own)                    # each star keeps its own mass
    del stars["m_star"]
    cat, _, _ = make_catalog(cfg, rng, stars)
    assert np.allclose(cat["m_star"], cfg["orbits"]["m_star"])  # fallback without masses


def test_selection_uses_companion_mass():
    # same borderline star; a heavier companion moves less, so it is detected less often
    cfg = base_config()
    base = {"parallax": np.array([0.467, 0.467]), "parallax_error": np.array([0.117, 0.117]),
            "m_star": np.array([1.0, 5.0])}
    m_grid, pdet = selection_function(base, cfg, np.random.default_rng(12))
    light = m_grid < 10
    assert np.all(pdet[1, light] <= pdet[0, light]) and pdet[1, 0] < pdet[0, 0]


def test_exact_orbit_average_matches_random_orbits():
    # a sure detection, a borderline star (heavy companion), a parallax failure, and one
    # that only heavy BHs pass
    cfg = base_config()
    cfg["selection_function"]["n_orbits"] = 40000
    stars = {"parallax": np.array([2.0, 0.467, 0.1, 0.3]),
             "parallax_error": np.array([0.02, 0.117, 0.1, 0.07]),
             "m_star": np.array([1.0, 5.0, 1.0, 1.0])}
    m_grid, mc = selection_function(stars, cfg, np.random.default_rng(13))
    exact = pdet_orbit_average(stars["parallax"], stars["parallax_error"], stars["m_star"],
                               m_grid, cfg)
    assert np.max(np.abs(exact - mc)) < 0.015        # MC noise ~ 0.5/sqrt(40000) = 0.0025
    assert 0 < exact[1, 0] < 1 and 0 < exact[3, 0] < 1 and np.all(exact[2] == 0)


def test_orbit_geometry_limits():
    # circular: 1 face-on, 1/2 edge-on, and omega does not matter
    assert np.isclose(orbit_geometry(1.0, 0.0, 0.7), 1.0)
    assert np.isclose(orbit_geometry(0.0, 0.0, 0.7), 0.5)
    # Lam Eq. 5 is Eq. 4 with cos^2 omega = 1/2
    c, e = 0.5, 0.6
    eq5 = 0.5 * (1 + c**2) * (1 - 0.75 * e**2)
    assert np.isclose(orbit_geometry(c, e, np.pi / 4), eq5)
    assert np.isclose(delta_theta(2.0, c, e, np.pi / 4), 2.0 * np.sqrt(eq5))
    # the worked example: a0 = 1, i = 60 deg, e = 0.5
    assert np.isclose(np.sqrt(orbit_geometry(0.5, 0.5, 0.0)), 0.696, atol=1e-3)
    assert np.isclose(np.sqrt(orbit_geometry(0.5, 0.5, np.pi / 2)), 0.729, atol=1e-3)


def test_orbit_geometry_is_the_time_average_over_a_real_orbit():
    # follow the star around a Kepler ellipse, project it on the sky, and measure the rms
    # distance from its mean position. Lam's omega is the standard omega minus 90 deg.
    mean_anomaly = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    for cos_i, ecc, omega in [(1.0, 0.0, 0.3), (0.2, 0.5, 0.0), (0.2, 0.5, 1.0), (0.0, 0.85, 2.0),
                              (-0.7, 0.3, 4.0)]:
        big_e = mean_anomaly.copy()
        for _ in range(200):                         # Kepler's equation
            big_e = mean_anomaly + ecc * np.sin(big_e)
        x, y = np.cos(big_e) - ecc, np.sqrt(1 - ecc**2) * np.sin(big_e)
        w = omega + np.pi / 2
        sky_x = x * np.cos(w) - y * np.sin(w)
        sky_y = (x * np.sin(w) + y * np.cos(w)) * cos_i
        rms2 = sky_x.var() + sky_y.var()
        assert np.isclose(rms2, orbit_geometry(cos_i, ecc, omega), rtol=1e-3)


def test_sigma_al_table_and_ruwe():
    assert np.isclose(sigma_al(15.0), 0.23)
    assert np.isclose(sigma_al(15.5), 0.5 * (0.23 + 0.36))
    # a wobble equal to the error of one measurement
    assert np.isclose(predicted_ruwe(0.23, 15.0), np.sqrt(2.0))
    # ruwe > 1.4 means delta_theta > 0.98 sigma_AL
    assert predicted_ruwe(0.99 * 0.23, 15.0) > 1.4 > predicted_ruwe(0.97 * 0.23, 15.0)


def _system(n, **changes):
    base = {"parallax": 2.0, "parallax_error": 0.02, "a0": 2.0, "period": 500.0, "g_mag": 15.0,
            "ecc": 0.0, "cos_i": 1.0, "omega": 0.0}
    base.update(changes)
    return {k: np.full(n, float(v)) for k, v in base.items()}


def test_ruwe_cut_keeps_high_ruwe_and_uses_the_orientation():
    cfg = dict(GAIA, ruwe_min=1.4)
    # sigma_AL(15) = 0.23: a0 = 0.27 face-on passes (delta_theta 0.27), edge-on fails (0.19)
    face_on = _system(1, a0=0.27, cos_i=1.0)
    edge_on = _system(1, a0=0.27, cos_i=0.0)
    assert detected(face_on, cfg, "DR4")[0] and not detected(edge_on, cfg, "DR4")[0]
    # the same systems without the ruwe cut both pass
    assert detected(face_on, GAIA, "DR4")[0] and detected(edge_on, GAIA, "DR4")[0]
    # an eccentric orbit also shows less motion
    assert not detected(_system(1, a0=0.27, ecc=0.9), cfg, "DR4")[0]


def test_dr3_cuts():
    cfg = dict(GAIA, cuts="dr3")
    f = np.sqrt(34 / 66)
    # parallax SNR 30: fails at P = 500 d (needs 40), passes at P = 1000 d (needs 20)
    snr30 = {"parallax_error": 1.0 / (30 * f), "parallax": 1.0, "a0": 100.0}
    assert not detected(_system(1, period=500.0, **snr30), cfg, "DR4")[0]
    assert detected(_system(1, period=1000.0, **snr30), cfg, "DR4")[0]
    # a0 SNR 6, parallax SNR 300: fails at P = 500 d (needs 158 / sqrt(500) = 7.07), passes
    # at P = 1000 d (needs 5)
    a0_low = {"parallax_error": 1.0 / (300 * f), "parallax": 1.0, "a0": 6.0 / 300}
    assert not detected(_system(1, period=500.0, **a0_low), cfg, "DR4")[0]
    assert detected(_system(1, period=1000.0, **a0_low), cfg, "DR4")[0]
    # the loose cuts pass both
    assert detected(_system(1, period=500.0, **a0_low), GAIA, "DR4")[0]


def _cut_config(cuts, ruwe_min, cap=2000):
    cfg = base_config()
    cfg["gaia"].update(cuts=cuts, ruwe_min=ruwe_min)
    cfg["gaia"]["max_period_days"]["DR4"] = cap
    cfg["selection_function"]["n_orbits"] = 40000
    return cfg


def test_exact_orbit_average_matches_random_orbits_with_every_cut():
    stars = {"parallax": np.array([2.0, 0.467, 0.1, 0.3, 0.8, 0.4]),
             "parallax_error": np.array([0.02, 0.117, 0.1, 0.07, 0.03, 0.05]),
             "m_star": np.array([1.0, 5.0, 1.0, 1.0, 2.0, 1.2]),
             "g_mag": np.array([13.0, 17.5, 17.0, 16.5, 15.0, 16.0])}
    for cuts, ruwe_min in [("loose", 1.4), ("dr3", None), ("dr3", 1.4), ("loose", None)]:
        cfg = _cut_config(cuts, ruwe_min)
        m_grid, mc = selection_function(stars, cfg, np.random.default_rng(21))
        exact = pdet_orbit_average(stars["parallax"], stars["parallax_error"], stars["m_star"],
                                   m_grid, cfg, stars["g_mag"])
        assert np.max(np.abs(exact - mc)) < 0.015, (cuts, ruwe_min)


def test_ruwe_cut_makes_detection_depend_on_mass():
    stars = {"parallax": np.array([0.4]), "parallax_error": np.array([0.05]),
             "m_star": np.array([1.2]), "g_mag": np.array([16.5])}
    m = np.array([6.0, 12.0, 30.0, 60.0])
    without = pdet_orbit_average(stars["parallax"], stars["parallax_error"], stars["m_star"], m,
                                 _cut_config("loose", None), stars["g_mag"])[0]
    with_ruwe = pdet_orbit_average(stars["parallax"], stars["parallax_error"], stars["m_star"], m,
                                   _cut_config("loose", 1.4), stars["g_mag"])[0]
    assert np.all(with_ruwe <= without)
    assert np.all(np.diff(with_ruwe) > 0)


def test_period_cap_applies_to_mock_and_selection():
    n = 3000
    rng = np.random.default_rng(22)
    stars = {"source_id": np.arange(n), "feh": rng.uniform(-2.5, 0.25, n).astype(np.float32),
             "parallax": rng.uniform(0.5, 2.0, n), "parallax_error": np.full(n, 0.03),
             "g_mag": np.full(n, 14.0), "m_star": np.full(n, 1.0)}
    cfg = _cut_config("loose", 1.4)
    cfg["catalog"]["n_detected"] = 300
    cat, _, _ = make_catalog(cfg, rng, stars)
    assert cat["period"].max() < 2000.0
    assert np.all(predicted_ruwe(delta_theta(cat["a0"], cat["cos_i"], cat["ecc"], cat["omega"]),
                                 cat["g_mag"]) > 1.4)


def test_omega_stream_leaves_the_other_draws_unchanged():
    orb = {"period_days": [100, 4000], "ecc": [0.0, 0.9]}
    rng = np.random.default_rng(23)
    o = draw_orbits(50, orb, rng)
    next_value = rng.uniform()
    # the same stream drawn by hand, without the angles
    r2 = np.random.default_rng(23)
    p = np.exp(r2.uniform(np.log(100), np.log(4000), 50))
    e = r2.uniform(0.0, 0.9, 50)
    c = r2.uniform(-1.0, 1.0, 50)
    assert np.allclose(o["period"], p) and np.allclose(o["ecc"], e) and np.allclose(o["cos_i"], c)
    assert next_value == r2.uniform()
    assert o["omega"].min() >= 0 and o["omega"].max() <= 2 * np.pi
    assert not np.allclose(o["omega"], o["Omega"])


def test_fit_can_ignore_selection_on_the_same_prior():
    cfg = _cut_config("loose", 1.4)
    cfg["selection_function"]["n_orbits"] = 50
    pool = _small_pool(np.random.default_rng(24))
    pool["g_mag"] = np.full(len(pool["feh"]), 15.0)
    table = pool_selection_table(pool, cfg)
    cat = {"feh": np.array([-1.0, 0.0]), "m_obs": np.array([20.0, 10.0]),
           "parallax": np.array([1.0, 1.0]), "parallax_error": np.array([0.05, 0.05]),
           "m_star": np.array([1.0, 1.0]), "g_mag": np.array([15.0, 15.0])}
    with_sel, _, _ = fit_data(cat, None, cfg, np.random.default_rng(25), table)
    cfg["ignore_selection"] = True
    without, _, _ = fit_data(cat, None, cfg, np.random.default_rng(25), table)
    assert without["pool"] is None and without["pdet_one"]
    assert np.allclose(without["feh_prior"], with_sel["feh_prior"])
    # the two likelihoods differ by exactly N ln epsilon
    fixed = cfg["fixed"]
    theta = np.array([1.4, 13.0, -24.0])
    ll_sel = log_likelihood(theta, with_sel, fixed["m_min"], fixed["delta_m"], 64)
    ll_no = log_likelihood(theta, without, fixed["m_min"], fixed["delta_m"], 64)
    eps = log_epsilon(theta, table, fixed["m_min"], fixed["delta_m"], 64)
    assert np.isclose(ll_sel, ll_no - 2 * eps, atol=1e-3)


def _small_pool(rng, n=60):
    feh = rng.choice([-2.0, -0.7, 0.2], n)            # three exact values: binning is exact
    return {"feh": feh, "parallax": rng.uniform(0.1, 1.5, n),
            "parallax_error": rng.uniform(0.02, 0.15, n), "m_star": rng.uniform(0.8, 3.0, n)}


def test_epsilon_matches_direct_sum_over_stars():
    # epsilon from the binned table against (1/N) sum_j ∫ p(m | Z_j) P_det(m | star j) dm
    # done star by star with adaptive quadrature
    cfg = base_config()
    pool = _small_pool(np.random.default_rng(14))
    table = pool_selection_table(pool, cfg)
    direct = []
    for j in range(len(pool["feh"])):
        def integrand(m):
            p, _ = pdf_direct(np.array([m]), pool["feh"][j], THETA)
            return p[0] * pdet_orbit_average(pool["parallax"][j:j + 1],
                                             pool["parallax_error"][j:j + 1],
                                             pool["m_star"][j:j + 1], [m], cfg)[0, 0]
        m_max = m_max_of_feh(pool["feh"][j], *THETA[1:])
        direct.append(quad(integrand, M_MIN, m_max, limit=200, points=[M_MIN + DELTA_M])[0])
    eps = np.exp(log_epsilon(THETA, table, M_MIN, DELTA_M, 64))
    assert 0.05 < np.mean(direct) < 0.95                # selection actually removes some
    assert np.isclose(eps, np.mean(direct), rtol=0.01)


def test_capped_epsilon_matches_direct_sum_over_stars():
    # as above, with a plateau that cuts the maximum mass of the metal-poor stars
    cfg = base_config()
    pool = _small_pool(np.random.default_rng(14))
    table = pool_selection_table(pool, cfg)
    theta = (THETA[0], THETA[1], THETA[2], 32.0)
    direct = []
    for j in range(len(pool["feh"])):
        def integrand(m):
            p, _ = pdf_direct(np.array([m]), pool["feh"][j], theta)
            return p[0] * pdet_orbit_average(pool["parallax"][j:j + 1],
                                             pool["parallax_error"][j:j + 1],
                                             pool["m_star"][j:j + 1], [m], cfg)[0, 0]
        m_max = m_max_of_feh(pool["feh"][j], *theta[1:])
        direct.append(quad(integrand, M_MIN, m_max, limit=200, points=[M_MIN + DELTA_M])[0])
    eps = np.exp(log_epsilon(theta, table, M_MIN, DELTA_M, 64))
    assert np.isclose(eps, np.mean(direct), rtol=0.01)


def test_epsilon_is_one_without_selection():
    cfg = base_config()
    cfg["gaia"]["selection"] = False
    table = pool_selection_table(_small_pool(np.random.default_rng(15)), cfg)
    assert abs(log_epsilon(THETA, table, M_MIN, DELTA_M, 64)) < 2e-3


def test_global_likelihood_is_per_bh_pdf_minus_n_ln_epsilon():
    cfg = base_config()
    table = pool_selection_table(_small_pool(np.random.default_rng(16)), cfg)
    feh, m = np.array([-1.5, 0.0]), np.array([20.0, 12.0])
    data = likelihood_data(feh, m, None, None, None, M_MIN, DELTA_M, pool=table)
    pdf = [pdf_direct(np.array([mi]), fi, THETA)[0][0] for mi, fi in zip(m, feh)]
    expected = np.sum(np.log(pdf)) - 2 * log_epsilon(THETA, table, M_MIN, DELTA_M, 64)
    assert np.isclose(log_likelihood(THETA, data, M_MIN, DELTA_M, 64), expected, atol=1e-6)
    # the prior now also needs the edge above the turn-on at every pool metallicity
    assert np.allclose(data["feh_prior"], [-2.0, 0.2])


def test_catalog_has_requested_detected_counts():
    cfg = base_config()
    rng = np.random.default_rng(8)
    n = 3000
    stars = {"source_id": np.arange(n), "feh": rng.uniform(-2.5, 0.25, n).astype(np.float32),
             "parallax": rng.uniform(0.05, 2.0, n), "parallax_error": np.full(n, 0.03),
             "g_mag": np.full(n, 14.0)}
    stars["feh"][:500] = np.nan                    # stars without a metallicity are skipped
    cfg["catalog"]["n_detected"] = n_det = 300
    cat, samples, tried = make_catalog(cfg, rng, stars)
    assert np.all(np.isfinite(cat["feh_true"]))
    assert len(cat["m_obs"]) == n_det
    assert np.all(detected(cat, cfg["gaia"], cfg["gaia"]["release"]))   # all pass the cuts
    assert len(np.unique(cat["source_id"])) == n_det                    # no star twice
    assert tried >= n_det
    assert samples.shape == (n_det, cfg["errors"]["n_mass_samples"])
    # the split is not forced: here detection does not depend on [M/H], so the metal-poor
    # share follows the pool's, (-1 + 2.5) / 2.75 = 0.55
    assert 0.45 < (cat["feh_true"] <= -1).mean() < 0.65


def test_prior_rejects_edge_inside_turn_on():
    feh = np.array([-2.5, 0.3])
    assert log_prior(THETA, BOUNDS, feh, M_MIN, DELTA_M) == 0.0
    # beta so steep that the edge drops below m_min + delta_m = 10 at [M/H] = +0.3
    assert log_prior((3.4, 25.0, -60.0), BOUNDS, feh, M_MIN, DELTA_M) == -np.inf
    assert log_prior((3.4, 120.0, -10.0), BOUNDS, feh, M_MIN, DELTA_M) == -np.inf
