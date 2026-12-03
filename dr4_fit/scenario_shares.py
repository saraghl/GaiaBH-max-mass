"""Pool shares s for the metal-poor scenarios (config runs *_f10 ... *_f50): a share f of the
DETECTED hosts below [M/H] = poor_cut needs s = f p_rich / (f p_rich + (1 - f) p_poor), with p the
mean detection probability of pool stars below / above the cut for the reference population.

    python dr4_fit/scenario_shares.py [old] [const]      from the repository root
    old:   the previous period caps (DR4 2000 d, DR5 4000 d; periods 100-4000 d)
    const: constant alpha (truth without alpha1)
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lib_mock import load_config, load_stars, pool_selection_table, thin_pool, truth_vector  # noqa: E402
from lib_model import PARAM_NAMES_SLOPE, m_max_of_feh, shape  # noqa: E402

OLD, CONST = "old" in sys.argv[1:], "const" in sys.argv[1:]
for release in ("DR4", "DR5"):
    cfg = load_config(run=release.lower())
    cfg["companions"]["poor_fraction"] = None
    if OLD:
        cfg["gaia"]["max_period_days"] = {"DR3": 1000, "DR4": 2000, "DR5": 4000}
        cfg["orbits"]["period_days"] = [100, 4000]
    alpha, m0, beta, m_cap, alpha1 = truth_vector(cfg, PARAM_NAMES_SLOPE)
    if CONST:
        alpha1 = 0.0
    fx = cfg["fixed"]
    tab = pool_selection_table(thin_pool(load_stars(cfg["companions"]["extract"]), cfg), cfg)
    mg, x = tab["m_grid"], tab["feh"]
    pm = np.where(mg[None, :] < m_max_of_feh(x[:, None], m0, beta, m_cap),
                  shape(mg[None, :], (alpha + alpha1 * x)[:, None], fx["m_min"], fx["delta_m"]), 0.0)
    w = np.gradient(np.log(mg)) * mg
    pm /= (pm * w).sum(axis=1, keepdims=True)
    eps = (tab["pdet_sum"] * pm * w).sum(axis=1)
    poor = x < cfg["companions"]["poor_cut"]
    p_poor, p_rich = eps[poor].sum() / tab["count"][poor].sum(), eps[~poor].sum() / tab["count"][~poor].sum()
    shares = {f: f * p_rich / (f * p_rich + (1 - f) * p_poor) for f in (0.1, 0.2, 0.3, 0.5)}
    print(f"{release}: p_poor {p_poor:.3f}  p_rich {p_rich:.3f}   real-pool detected share below "
          f"{cfg['companions']['poor_cut']}: {eps[poor].sum() / eps.sum():.4f}   s: "
          + "  ".join(f"f{int(100 * f)}={s:.4f}" for f, s in shares.items()))
