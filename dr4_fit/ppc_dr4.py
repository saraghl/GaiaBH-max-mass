"""Predictive check of our DR4 selection: draw a large mock DR4 catalog and compare its
distributions with the 21 DR4 BHs of fit_dr4.py (two-sample KS p-values and a few shares).

    python dr4_fit/ppc_dr4.py                from the repository root

Variants: reference population (constant alpha, or the COSMIC alpha(Z) calibration), pool
(real, or the DR4-calibrated metal-poor share 0.19 below [M/H] = -1), cuts (loose, dr3) and the
mass-function cut f_M > 2 Msun. Writes dr4_fit/ppc_dr4.csv.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import copy
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lib_mock import load_config, load_stars, make_catalog, thin_pool  # noqa: E402

HERE = Path(__file__).resolve().parent
N_MOCK = 2000
# COSMIC rapid calibrations (04_calibrate.py rapid n=40 [slope], best fit)
TRUTHS = {"const": {"alpha": 1.55, "m0": 13.26, "beta": -24.31, "m_cap": 45.14, "alpha1": 0.0},
          "slope": {"alpha": 2.43, "m0": 13.20, "beta": -24.39, "m_cap": 43.76, "alpha1": 2.19}}


def dr4_sample():
    t = pd.read_csv(HERE / "dr4_sample.csv").merge(
        pd.read_csv(HERE / "dr4_bh_andrae.csv")[["name", "period_d", "mh_table", "mh_xgboost"]],
        on="name")
    t = t[(t.host == "star") & t.type.isin(["O", "A"]) & (t.period_d > 100) & (t.period_d < 4400)]
    return {"feh": t.mh_xgboost.fillna(t.mh_table).clip(upper=0.25).to_numpy(float),
            "parallax": t.parallax.to_numpy(float), "g_mag": t.g_mag.to_numpy(float),
            "period": t.period_d.to_numpy(float), "m_star": t.m_star.to_numpy(float),
            "m_obs": t.m_bh.to_numpy(float)}


def one(job):
    name, truth, f, cuts, fm = job
    cfg = load_config(run="dr4")
    cfg["truth"] = dict(TRUTHS[truth])
    cfg["companions"]["poor_fraction"] = f
    cfg["gaia"]["cuts"] = cuts
    if fm:
        cfg["gaia"]["min_mass_function"] = fm
    cfg["catalog"]["n_detected"] = N_MOCK
    stars = thin_pool(load_stars(cfg["companions"]["extract"]), cfg)
    cat, _, tried = make_catalog(cfg, np.random.default_rng(11), stars)
    return name, truth, f, cuts, fm, cat, tried


def main():
    obs = dr4_sample()
    jobs = [(f"{t}|f={f}|{c}|fm={fm}", t, f, c, fm)
            for t in TRUTHS for f in (None, 0.19) for c in ("loose", "dr3") for fm in (None, 2.0)]
    with Pool(min(len(jobs), 16)) as pool:
        out = pool.map(one, jobs, chunksize=1)
    rows = []
    for name, truth, f, cuts, fm, cat, tried in out:
        r = {"truth": truth, "pool_f": f, "cuts": cuts, "fm": fm,
             "det_per_1e5_tried": 1e5 * len(cat["feh"]) / tried}
        for k, lab in (("parallax", "plx"), ("g_mag", "G"), ("period", "P"), ("m_star", "mstar"),
                       ("m_obs", "mbh"), ("feh", "feh")):
            r[f"KS_{lab}"] = ks_2samp(obs[k], cat[k]).pvalue
        r["share_feh<-1"] = np.mean(cat["feh"] < -1)
        r["share_m>20"] = np.mean(cat["m_obs"] > 20)
        r["share_P>2000"] = np.mean(cat["period"] > 2000)
        r["median_plx"] = np.median(cat["parallax"])
        rows.append(r)
    df = pd.DataFrame(rows)
    ref = {"truth": "DR4", "share_feh<-1": np.mean(obs["feh"] < -1),
           "share_m>20": np.mean(obs["m_obs"] > 20), "share_P>2000": np.mean(obs["period"] > 2000),
           "median_plx": np.median(obs["parallax"])}
    df = pd.concat([df, pd.DataFrame([ref])], ignore_index=True)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    df.to_csv(HERE / "ppc_dr4.csv", index=False)


if __name__ == "__main__":
    main()
