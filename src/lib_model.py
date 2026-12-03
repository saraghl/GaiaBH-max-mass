"""Helper module (not run directly): the population model and the fit.

    p(m | Z) ∝ m^(-alpha) S(m; m_min, delta_m) Theta(m_max(Z) - m)
    m_max(Z) = min(m0 + beta * [M/H], m_cap)                       (smooth_n = 0)
             = [(m0 + beta [M/H])^(-n) + m_cap^(-n)]^(-1/n)          (smooth_n = n > 0)

The maximum mass rises linearly with decreasing metallicity until it reaches a plateau
m_cap (the pair-instability limit), below which it stays constant. Physical picture: Vink
et al. (2021, MNRAS 504, 146), Fig. 3; the functional form is our own parametrization.

Fitted: theta = (alpha, m0, beta, m_cap). Fixed: m_min, delta_m. A 3-element theta
(alpha, m0, beta) means m_cap = infinity, i.e. the straight-line model of the peak_mass
project; a 5-element theta (alpha, m0, beta, m_cap, alpha1) lets the slope run with
metallicity, alpha(Z) = alpha + alpha1 [M/H] (alpha is the slope at [M/H] = 0; alpha1 = 0
otherwise). Every function below accepts all three lengths.

Priors: flat inside the bounds of cfg["priors"]; optional Gaussian factors from
cfg["gauss_priors"] = {name: [mean, sigma]} (e.g. a GW-informed prior on m_cap). Not used
unless that key is present in the config.

S is the smooth turn-on at the low-mass end (Talbot & Thrane 2018). With m' = m - m_min:
    S = 0                         for m < m_min
    S = 1 / (1 + exp(f)),         f = delta_m / m' + delta_m / (m' - delta_m),
                                  for m_min < m < m_min + delta_m
    S = 1                         for m >= m_min + delta_m

Normalisation: each BH's p(m | Z) is divided by its own integral over m, because
m_max is different at every metallicity. Above the turn-on the integral is a power
law with a closed form, so only the turn-on needs a numerical grid.

Likelihood of one BH, with the selection function:

    L_i = [ mean over mass samples of p(m_s | Z_i) / pi(m_s) ]
          / ∫ p(m | Z_i) P_det(m | star i) dm

The mass samples come from 02 (made with pi(m) ∝ 1/m); with exact masses the single
"sample" is the mass itself. P_det(m | star i) comes from lib_mock.selection_function.

log_likelihood / log_prior / log_posterior take one parameter vector (P,) or a stack
(W, P), P = 3 or 4, so emcee can evaluate all walkers in one call (vectorize=True).

Contents: population model | likelihood (with selection) and prior | drawing masses |
the fit (emcee)
"""

import emcee
import numpy as np
from scipy.optimize import minimize

PARAM_NAMES = ("alpha", "m0", "beta", "m_cap")
PARAM_NAMES_LINE = ("alpha", "m0", "beta")          # the peak_mass model (m_cap = infinity)
PARAM_NAMES_SLOPE = PARAM_NAMES + ("alpha1",)       # alpha(Z) = alpha + alpha1 [M/H]


# ---------------------------------------------------------------- population model

# Sharpness n of the smooth join between L = m0 + beta [M/H] and m_cap (m_max_of_feh);
# 0 = hard min (the limit n -> infinity). Fixed, calibrated on COSMIC (00c_cosmic_calibrate.py
# n=<value>). Set from cfg["fixed"]["smooth_n"] by set_smooth_n (lib_mock.load_config and
# the fit workers call it), so the mock and the fit always use the same value.
SMOOTH_N = 0.0


def set_smooth_n(n):
    global SMOOTH_N
    SMOOTH_N = float(n or 0.0)


def m_max_of_feh(feh, m0, beta, m_cap=np.inf, n=None):
    """Maximum BH mass at metallicity [M/H]. With L = m0 + beta [M/H]:

        n = 0:  m_max = min(L, m_cap)
        n > 0:  m_max = [L^(-n) + m_cap^(-n)]^(-1/n)

    The second form is the smoothly broken power law of Beuermann et al. (1999, A&A 352,
    L26). It is below both L and m_cap everywhere, tends to L where L << m_cap and to m_cap
    where L >> m_cap, equals 2^(-1/n) m_cap where L = m_cap, and becomes the hard min as
    n -> infinity. Without a cap (m_cap = infinity) it is L exactly, the peak_mass model.
    Computed as a [1 + (a/b)^n]^(-1/n) with a = min(L, m_cap), b = max(L, m_cap), which
    cannot overflow. Where L <= 0 (possible only for trial parameters far from the truth)
    L is returned unchanged; log_prior rejects any m_max below m_min + delta_m."""
    n = SMOOTH_N if n is None else n
    feh = np.asarray(feh, dtype=float)
    line = m0 + beta * feh
    hard = np.minimum(line, m_cap)
    if n <= 0:
        return hard
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = hard / np.maximum(line, m_cap)              # in (0, 1]; 0 without a cap
        soft = hard * (1.0 + ratio ** n) ** (-1.0 / n)
    return np.where(line > 0, soft, line)


def smoothing(m, m_min, delta_m):
    """S(m; m_min, delta_m): 0 below m_min, 1 above m_min + delta_m, smooth in between."""
    mp = np.asarray(m) - m_min
    inside = (mp > 0) & (mp < delta_m)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        f = delta_m / mp + delta_m / (mp - delta_m)
        rise = 1.0 / (np.exp(np.clip(f, -700, 700)) + 1.0)
    return np.where(inside, rise, np.where(mp >= delta_m, 1.0, 0.0))


def shape(m, alpha, m_min, delta_m):
    """Un-normalised p(m | Z) below the edge: m^(-alpha) * S(m); exactly 0 where S = 0."""
    m = np.asarray(m, dtype=float)
    s = smoothing(m, m_min, delta_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, m ** (-alpha) * s, 0.0)


def trapz_last(y, step):
    """Trapezoid rule along the last axis with a given spacing (broadcast)."""
    return step * (y.sum(axis=-1) - 0.5 * (y[..., 0] + y[..., -1]))


def norm_below(m_max, alpha, m_min, delta_m, n_smooth=200):
    """∫ m^(-alpha) S(m) dm from m_min to m_max, for m_max >= m_min + delta_m.
    alpha may be (W, 1) against m_max (W, N)."""
    alpha = np.asarray(alpha, dtype=float)
    m_top = m_min + delta_m
    ms = m_min + delta_m * np.linspace(0.0, 1.0, n_smooth)
    turn_on = trapz_last(shape(ms, alpha[..., None], m_min, delta_m), delta_m / (n_smooth - 1))
    one_minus = 1.0 - alpha
    near_one = np.abs(one_minus) < 1e-8
    safe = np.where(near_one, 1.0, one_minus)
    with np.errstate(divide="ignore", invalid="ignore"):
        power = np.where(near_one, np.log(m_max / m_top), (m_max**safe - m_top**safe) / safe)
    return turn_on + power


# ----------------------------------------------- likelihood (with selection) and prior

def _columns(theta):
    """Split (P,) or (W, P) into P columns of shape (W, 1); also report if input was 1-D."""
    th = np.asarray(theta, dtype=float)
    single = th.ndim == 1
    th = np.atleast_2d(th)
    return [th[:, j:j + 1] for j in range(th.shape[1])], single


def _unpack(theta):
    """(alpha, m0, beta, m_cap, alpha1) as (W, 1) columns; m_cap = infinity for a 3-element
    theta, alpha1 = 0 for a 3- or 4-element one. Also report if input was 1-D."""
    cols, single = _columns(theta)
    if len(cols) == 3:
        cols.append(np.full_like(cols[0], np.inf))
    if len(cols) == 4:
        cols.append(np.zeros_like(cols[0]))
    return cols, single


def alpha_of_feh(alpha, alpha1, feh):
    """The slope at metallicity feh: alpha + alpha1 [M/H] (broadcast)."""
    return alpha + alpha1 * feh


def likelihood_data(feh, m_obs, samples, m_grid, pdet, m_min, delta_m, pool=None,
                    feh_samples=None, feh_weights=None):
    """Everything the likelihood needs that does not depend on the parameters, computed
    once before sampling. samples=None means exact masses (one 'sample' per BH, the mass
    itself, with weight 1).

    Selection, one of two forms:
      per star (pool=None): m_grid, pdet from lib_mock.selection_function
      Jay's epsilon (pool = lib_mock.pool_selection_table): m_grid, pdet are not used

    [M/H] errors (not used; kept from peak_mass): feh_samples (N, S) are samples of each
    star's true [M/H] for a flat prior, paired one-to-one with the mass samples, and
    feh_weights (N, S) the pool density p_pool at each (lib_mock.pool_density)."""
    if samples is None:
        pts = np.asarray(m_obs, dtype=float)[:, None]
        weight = np.ones_like(pts)
        if feh_samples is not None:      # exact masses, uncertain [M/H]: repeat each mass
            pts = np.repeat(pts, np.shape(feh_samples)[1], axis=1)
            weight = np.ones_like(pts)
    else:
        pts = np.asarray(samples, dtype=float)
        weight = pts                    # 1 / pi(m): the samples were made with pi(m) ∝ 1/m
    feh = np.asarray(feh, dtype=float)
    # with P_det = 1 the denominator depends on the BH only through [M/H]: computed once
    # per distinct value
    feh_unique, feh_index = np.unique(feh, return_inverse=True)
    data = {"feh": feh, "feh_unique": feh_unique, "feh_index": feh_index,
            "pts": pts, "ln_pts": np.log(pts),
            "base": smoothing(pts, m_min, delta_m) * weight, "pool": pool}
    if pool is None:
        pdet = np.asarray(pdet, dtype=float)
        data.update({"ln_m_grid": np.log(m_grid), "pdet": pdet,
                     # P_det = 1 at every mass: the denominator is the normalisation
                     "pdet_one": bool(np.all(pdet == 1.0))})
    else:
        # p(m | Z) must exist at every pool metallicity, not only the detected ones:
        # the prior checks the edge at the lowest and highest (the capped line is monotonic)
        data["feh_prior"] = np.array([min(feh.min(), pool["feh"].min()),
                                      max(feh.max(), pool["feh"].max())])
    if feh_samples is not None:
        if pool is None:
            raise ValueError("[M/H] samples need the epsilon form (pool table)")
        if np.shape(feh_samples) != pts.shape:
            raise ValueError("[M/H] samples must pair one-to-one with the mass samples")
        lo, hi = pool["feh"].min(), pool["feh"].max()
        data["feh_s"] = np.clip(np.asarray(feh_samples, dtype=float), lo, hi)
        data["feh_w"] = np.asarray(feh_weights, dtype=float)
        data["feh_prior"] = np.array([lo, hi])
    return data


def interp_pdet(data, ln_m):
    """P_det(m | star i) at ln_m of shape (W, N, K): linear in ln m on the precomputed
    grid (uniform in ln m), held at the end values outside it."""
    g, table = data["ln_m_grid"], data["pdet"]
    x = np.clip((ln_m - g[0]) / (g[1] - g[0]), 0.0, len(g) - 1 - 1e-9)
    i0 = x.astype(int)
    f = x - i0
    rows = np.arange(table.shape[0])[None, :, None]
    return table[rows, i0] * (1.0 - f) + table[rows, i0 + 1] * f


def log_likelihood(theta, data, m_min, delta_m, n_grid):
    """ln L = sum_i ln[ numerator_i / denominator_i ]

    numerator_i   = mean over BH i's mass samples of  m^(-alpha) S(m) / pi(m),
                    counting only samples below the maximum mass m_max(Z_i)
    denominator_i = integral from m_min to m_max(Z_i) of  m^(-alpha) S(m) P_det(m | star i)

    Both should be divided by the normalisation of p(m | Z_i); it is the same number
    on top and bottom, so it cancels. P_det appears only in the denominator."""
    (alpha, m0, beta, m_cap, alpha1), single = _unpack(theta)
    if "feh_s" in data:
        # [M/H] errors (Mandel, Farr & Gair 2019 Eq. 10 with theta = (m, [M/H]))
        fs = data["feh_s"][None]                                                  # (1, N, S)
        m_max_s = m_max_of_feh(fs, m0[..., None], beta[..., None], m_cap[..., None])  # (W, N, S)
        a = alpha_of_feh(alpha[..., None], alpha1[..., None], fs)                # (W, N, S)
        terms = data["base"][None] * np.exp(-a * data["ln_pts"][None])
        with np.errstate(divide="ignore", invalid="ignore"):
            per_sample = terms * data["feh_w"][None] / norm_below(m_max_s, a, m_min, delta_m)
            numerator = np.mean(np.where(data["pts"][None] <= m_max_s, per_sample, 0.0), axis=-1)
            ll = np.sum(np.log(numerator), axis=1) - len(data["feh"]) * log_epsilon(
                theta, data["pool"], m_min, delta_m, n_grid)
        ll = np.where(np.isfinite(ll), ll, -np.inf)
        return ll[0] if single else ll

    m_max = m_max_of_feh(data["feh"][None, :], m0, beta, m_cap)          # (W, N)
    a_i = alpha_of_feh(alpha, alpha1, data["feh"][None, :])               # (W, N)

    below = data["pts"][None, :, :] <= m_max[..., None]                   # (W, N, S)
    terms = data["base"][None] * np.exp(-a_i[..., None] * data["ln_pts"][None])
    numerator = np.mean(np.where(below, terms, 0.0), axis=-1)

    if data["pool"] is not None or data.get("pdet_one"):
        # nothing is missed: the denominator is just the normalisation of p(m | Z)
        fu = data["feh_unique"][None, :]
        denominator = norm_below(m_max_of_feh(fu, m0, beta, m_cap),
                                 alpha_of_feh(alpha, alpha1, fu),
                                 m_min, delta_m)[:, data["feh_index"]]
    else:
        # on a grid uniform in ln m that ends exactly at each maximum mass;
        # m^(-alpha) dm = exp((1 - alpha) ln m) d(ln m)
        ln_lo = np.log(m_min)
        span = np.log(m_max) - ln_lo                 # > 0: the prior keeps m_max above m_min
        ln_m = ln_lo + span[..., None] * np.linspace(0.0, 1.0, n_grid)   # (W, N, K)
        integrand = (smoothing(np.exp(ln_m), m_min, delta_m)
                     * np.exp((1.0 - a_i[..., None]) * ln_m) * interp_pdet(data, ln_m))
        denominator = trapz_last(integrand, span / (n_grid - 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.sum(np.log(numerator) - np.log(denominator), axis=1)
        if data["pool"] is not None:
            # Jay's form: normalised p(m | Z_i) for each BH, times epsilon^(-N_det)
            ll = ll - len(data["feh"]) * log_epsilon(theta, data["pool"], m_min, delta_m,
                                                     n_grid)
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    return ll[0] if single else ll


def log_epsilon(theta, pool, m_min, delta_m, n_grid):
    """ln epsilon(Lambda): the fraction of ALL companion-pool stars that would host a
    detected BH if each had one drawn from p(m | Z):

        epsilon = (1 / N_star) sum_j ∫ p(m | Z_j) P_det(m | star j) dm

    with p(m | Z) normalised at each Z. The stars come pre-summed in [M/H] bins
    (lib_mock.pool_selection_table), so the sum runs over bins. Integral and
    normalisation use the same ln m grid (so grid errors cancel in the ratio); above the
    P_det grid P_det is held at its last value."""
    (alpha, m0, beta, m_cap, alpha1), single = _unpack(theta)
    x = pool["feh"][None, :]
    a_b = alpha_of_feh(alpha, alpha1, x)                                  # (W, B)
    m_max = m_max_of_feh(x, m0, beta, m_cap)                              # (W, B)
    ln_lo = np.log(m_min)
    span = np.log(m_max) - ln_lo
    ln_m = ln_lo + span[..., None] * np.linspace(0.0, 1.0, n_grid)       # (W, B, K)
    table = {"ln_m_grid": np.log(pool["m_grid"]), "pdet": pool["pdet_sum"]}
    weight = smoothing(np.exp(ln_m), m_min, delta_m) * np.exp((1.0 - a_b[..., None]) * ln_m)
    with np.errstate(divide="ignore", invalid="ignore"):   # m_max below m_min: the prior
        detected = (trapz_last(weight * interp_pdet(table, ln_m), 1.0)   # rejects these
                    / trapz_last(weight, 1.0))                 # same spacing top and bottom
        ln_eps = np.log(detected.sum(axis=1) / pool["n_stars"])
    return ln_eps[0] if single else ln_eps


def log_prior(theta, bounds, feh, m_min, delta_m, gauss=()):
    """Flat prior inside the bounds, times optional Gaussian factors; the maximum mass must
    lie above the turn-on (m_min + delta_m) at every metallicity in `feh`.
    gauss: sequence of (column index, mean, sigma)."""
    cols, single = _columns(theta)
    th = np.hstack(cols)
    (_, m0, beta, m_cap, _), _ = _unpack(theta)
    lows, highs = np.array(bounds, dtype=float).T
    inside = np.all((th >= lows) & (th <= highs), axis=1)
    edge_ok = np.all(m_max_of_feh(np.asarray(feh)[None, :], m0, beta, m_cap) > m_min + delta_m,
                     axis=1)
    lp = np.where(inside & edge_ok, 0.0, -np.inf)
    for j, mean, sigma in gauss:
        lp = lp - 0.5 * ((th[:, j] - mean) / sigma) ** 2
    return lp[0] if single else lp


def log_posterior(theta, data, m_min, delta_m, bounds, n_grid, gauss=()):
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    lp = log_prior(th, bounds, data.get("feh_prior", data["feh"]), m_min, delta_m, gauss)
    out = np.full(len(th), -np.inf)
    good = np.isfinite(lp)
    if good.any():
        out[good] = lp[good] + log_likelihood(th[good], data, m_min, delta_m, n_grid)
    return out[0] if np.ndim(theta) == 1 else out


def gauss_terms(cfg, names):
    """Gaussian prior factors from cfg["gauss_priors"] = {name: [mean, sigma]}, as
    (column index, mean, sigma) for the parameters in `names`."""
    return tuple((names.index(p), float(ms[0]), float(ms[1]))
                 for p, ms in (cfg.get("gauss_priors") or {}).items() if p in names)


# --------------------------------------------------------------- drawing masses

def sample_masses(feh, theta, m_min, delta_m, rng, n_fine=4000):
    """Draw one true mass per metallicity from p(m | Z) by inverse-CDF on a fine grid."""
    (alpha, m0, beta, m_cap, alpha1), _ = _unpack(theta)
    m_max = m_max_of_feh(feh, m0[0, 0], beta[0, 0], m_cap[0, 0])
    a = alpha_of_feh(alpha[0, 0], alpha1[0, 0], np.asarray(feh, dtype=float))
    m = m_min + np.linspace(0.0, 1.0, n_fine)[None, :] * (m_max - m_min)[:, None]
    pdf = shape(m, a[:, None], m_min, delta_m)
    cdf = np.concatenate([np.zeros((len(feh), 1)),
                          np.cumsum(0.5 * (pdf[:, 1:] + pdf[:, :-1]) * np.diff(m, axis=1),
                                    axis=1)], axis=1)
    cdf /= cdf[:, -1:]
    u = rng.uniform(size=len(feh))
    return np.array([np.interp(ui, ci, mi) for ui, ci, mi in zip(u, cdf, m)])


# ---------------------------------------------------------------- the fit (emcee)

def run_sampler(data, cfg, smp, rng, names=PARAM_NAMES):
    """Run emcee on one catalog (prepared with likelihood_data); returns
    (sampler, max-posterior point). names: PARAM_NAMES or PARAM_NAMES_LINE, each with a
    prior in cfg["priors"]; optional Gaussian factors from cfg["gauss_priors"]."""
    bounds = [tuple(cfg["priors"][p]) for p in names]
    fixed = cfg["fixed"]
    gauss = gauss_terms(cfg, names)
    args = (data, fixed["m_min"], fixed["delta_m"], bounds, cfg["n_grid"], gauss)

    # Starting point: maximum of the posterior, found from a neutral guess (no
    # metallicity dependence, maximum mass just above the heaviest BH, no active cap),
    # not from the truth
    m0_hi = cfg["priors"]["m0"][1]
    heaviest = np.median(data["pts"], axis=1).max()
    start = {"alpha": 2.0, "m0": min(1.2 * heaviest, 0.9 * m0_hi), "beta": 0.0, "alpha1": 0.0}
    if "m_cap" in names:
        start["m_cap"] = 0.9 * cfg["priors"]["m_cap"][1]
    guess = np.array([start[p] for p in names])
    best = minimize(lambda th: -log_posterior(th, *args), guess, method="Nelder-Mead",
                    options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-4}).x

    # Walkers in a small ball around it. With exact masses the best point sits right
    # where the maximum mass touches the heaviest BH, so redraw any walker that lands
    # outside; raising m0 (and m_cap) lifts the maximum mass at every metallicity.
    n_w = smp["n_walkers"]
    scale = 1e-2 * np.maximum(np.abs(best), 0.1)
    p0 = best + scale * rng.standard_normal((n_w, len(best)))
    lift = np.zeros(len(best))
    for p in ("m0", "m_cap"):
        if p in names:
            lift[names.index(p)] = 3 * scale[names.index(p)]
    for _ in range(1000):
        bad = ~np.isfinite(log_posterior(p0, *args))
        if not bad.any():
            break
        p0[bad] = best + lift + scale * rng.standard_normal((bad.sum(), len(best)))
    else:
        raise RuntimeError("could not place all walkers inside the posterior")
    # vectorize: all walkers are evaluated in one call
    sampler = emcee.EnsembleSampler(n_w, len(best), log_posterior, args=args, vectorize=True)
    sampler.run_mcmc(p0, smp["n_steps"], progress=False)
    return sampler, best


LOGL_FLOOR = -1e300          # dynesty needs a finite log-likelihood; used where p = 0


def prior_transform_for(cfg, names):
    """Map the unit cube to the prior: flat on [lo, hi] for each parameter, or a Gaussian
    truncated to [lo, hi] for the parameters listed in cfg["gauss_priors"]."""
    from scipy.stats import truncnorm
    lows, highs = np.array([cfg["priors"][p] for p in names], dtype=float).T
    gauss = {j: (mean, sigma) for j, mean, sigma in gauss_terms(cfg, names)}

    def transform(u):
        x = lows + u * (highs - lows)
        for j, (mean, sigma) in gauss.items():
            a, b = (lows[j] - mean) / sigma, (highs[j] - mean) / sigma
            x[j] = truncnorm.ppf(u[j], a, b, loc=mean, scale=sigma)
        return x
    return transform


def uncenter(theta_c, pivot, names=PARAM_NAMES):
    """Centred parameters -> the usual ones. In the centred fit the line is written
    m0c + beta ([M/H] - pivot), so m0c is the maximum mass at [M/H] = pivot; the same line
    has m0 = m0c - beta * pivot at [M/H] = 0. Works on one point or on rows of samples."""
    th = np.array(theta_c, dtype=float, copy=True)
    i_m0, i_b = names.index("m0"), names.index("beta")
    th[..., i_m0] = th[..., i_m0] - th[..., i_b] * pivot
    return th


def run_nested(data, cfg, rng, names=PARAM_NAMES, nlive=500, dlogz=0.1, pivot=None):
    """Nested sampling (dynesty) on one catalog prepared with likelihood_data. The prior is
    in the transform (flat, or truncated Gaussian from cfg["gauss_priors"]); the condition
    that the maximum mass lies above m_min + delta_m at every metallicity enters as zero
    likelihood. Returns (equal-weight posterior samples, ln evidence, its error, results).

    pivot (a [M/H] value, e.g. the catalog's mean): sample the centred intercept m0c, the
    maximum mass at [M/H] = pivot, with the flat prior cfg["priors"]["m0c"] in place of the
    prior on m0 (Jay, 2026-11-26: removes most of the m0-beta correlation). The returned
    samples are converted back to m0 at [M/H] = 0 (uncenter), so every summary and plot is
    unchanged; res["samples"] stays in the centred parameters."""
    import dynesty
    from dynesty.utils import resample_equal
    fixed = cfg["fixed"]
    m_min, delta_m, n_grid = fixed["m_min"], fixed["delta_m"], cfg["n_grid"]
    feh_prior = data.get("feh_prior", data["feh"])
    prior_cfg = cfg
    if pivot is None:
        bounds = [tuple(cfg["priors"][p]) for p in names]
    else:
        # bounds checked on the centred parameters by the transform; in log_prior only the
        # "maximum mass above m_min + delta_m everywhere" condition remains for m0
        prior_cfg = {**cfg, "priors": {**cfg["priors"], "m0": cfg["priors"]["m0c"]}}
        bounds = [(-np.inf, np.inf) if p == "m0" else tuple(cfg["priors"][p]) for p in names]

    def loglike(theta):
        th = theta if pivot is None else uncenter(theta, pivot, names)
        if not np.isfinite(log_prior(th, bounds, feh_prior, m_min, delta_m)):
            return LOGL_FLOOR
        ll = log_likelihood(th, data, m_min, delta_m, n_grid)
        return float(ll) if np.isfinite(ll) else LOGL_FLOOR

    # rslice: slice sampling, robust for posteriors with sharp edges (the maximum mass cannot
    # lie below any BH); bootstrap=0: no bootstrap enlargement of the bounding ellipsoids
    sampler = dynesty.NestedSampler(loglike, prior_transform_for(prior_cfg, names), len(names),
                                    nlive=nlive, rstate=rng, sample="rslice", bootstrap=0)
    sampler.run_nested(dlogz=dlogz, print_progress=False)
    res = sampler.results
    samples = resample_equal(res["samples"], res.importance_weights(), rstate=rng)
    if pivot is not None:
        samples = uncenter(samples, pivot, names)
    return samples, float(res["logz"][-1]), float(res["logzerr"][-1]), res


def load_chain(path):
    """Return the post-burn-in samples flattened to (n_samples, n_params), plus the raw file."""
    f = np.load(path)
    return f["chain"][int(f["n_burn"]):].reshape(-1, f["chain"].shape[-1]), f
