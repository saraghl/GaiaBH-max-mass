"""Step 5: the forecast scans. For one run of config.yaml (environment variable PISN_RUN), build
scan.n_mocks mock catalogs at every N in scan.n_detected, fit each with nested sampling
(dynesty) and save the posteriors to the run's paths.scan file.

    PISN_RUN=dr5 python scripts/05_scans.py          (Linux / macOS)
    $env:PISN_RUN="dr5"; python scripts/05_scans.py  (Windows PowerShell)

Catalogs are built in the main process (the pool is loaded once); the fits run in parallel on
SLURM_CPUS_PER_TASK processes on a cluster, else config n_processes. Each catalog has its own
seed (scan_seeds), so a catalog can be rebuilt exactly without refitting.

Saved per catalog: N, the number of hosts below [M/H] = -1 (n_poor), 4000 posterior samples of
(alpha, m0, beta, m_cap), percentiles, the fraction of the posterior below the truth, ln Z.
"""

import os

# One BLAS thread per worker: the parallelism is across fits. Must be set before numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lib_mock import (HERE, fit_data, fit_names, load_config, load_pool,  # noqa: E402
                      make_catalog, pool_selection_table, truth_vector)
from lib_model import run_nested, set_smooth_n  # noqa: E402

QUANTILES = (2.5, 16, 50, 84, 97.5)
N_KEEP = 4000          # posterior samples kept per fit
CATALOG_KEEP = ("source_id", "feh", "feh_err", "m_obs", "parallax", "parallax_error", "m_star",
                "g_mag")


def n_processes(cfg):
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or cfg.get("n_processes") or os.cpu_count())


def fit_one(job):
    """One catalog: selection table + hierarchical likelihood, nested sampling."""
    cfg, cat, samples, seed, table = job
    set_smooth_n(cfg["fixed"].get("smooth_n", 0.0))       # worker processes start at the default
    data, _, _ = fit_data(cat, samples, cfg, np.random.default_rng(seed + 10), table)
    # fit.center = catalog: the line is sampled at this catalog's mean [M/H]
    pivot = (float(np.mean(cat["feh"])) if cfg.get("fit", {}).get("center") == "catalog"
             else None)
    t0 = time.time()
    flat, logz, logzerr, res = run_nested(data, cfg, np.random.default_rng(seed + 20),
                                          names=fit_names(cfg), pivot=pivot)
    truth = truth_vector(cfg)
    keep = np.random.default_rng(seed + 30).choice(len(flat), N_KEEP, replace=len(flat) < N_KEEP)
    return {"q": np.percentile(flat, QUANTILES, axis=0).T,
            "samples": flat[keep].astype(np.float32),
            "below_truth": (flat < truth).mean(axis=0),
            "logz": logz, "logzerr": logzerr,
            "pivot": np.nan if pivot is None else pivot,
            "seconds": time.time() - t0, "converged": True}       # dynesty's own stopping rule


def scan_seeds(cfg):
    """Catalog seeds, one block per N."""
    sc = cfg["scan"]
    n_mocks = int(os.environ["PISN_N_MOCKS"]) if os.environ.get("PISN_N_MOCKS") else sc["n_mocks"]
    counts = list(n_mocks) if isinstance(n_mocks, list) else [n_mocks] * len(sc["n_detected"])
    seeds = np.random.SeedSequence([cfg["seed"], 1]).generate_state(sum(counts)).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)])
    return [seeds[starts[k]:starts[k + 1]] for k in range(len(counts))], seeds


def build_catalogs(cfg, stars):
    """(N, seed, catalog, mass samples) for every catalog of the scan."""
    blocks, _ = scan_seeds(cfg)
    out = []
    for k, n in enumerate(cfg["scan"]["n_detected"]):
        run_cfg = copy.deepcopy(cfg)
        run_cfg["catalog"]["n_detected"] = n
        for seed in blocks[k]:
            cat, samples, _ = make_catalog(run_cfg, np.random.default_rng(int(seed)), stars)
            out.append((n, int(seed), run_cfg, cat, samples))
    return out


def main():
    cfg = load_config()
    stars = load_pool(cfg)
    table = pool_selection_table(stars, cfg)
    _, seeds = scan_seeds(cfg)
    built = build_catalogs(cfg, stars)
    del stars
    jobs = [(run_cfg, {c: cat[c] for c in CATALOG_KEEP}, samples, seed, table)
            for _, seed, run_cfg, cat, samples in built]
    n_det = [n for n, *_ in built]
    n_poor = [int((cat["feh"] <= -1).sum()) for _, _, _, cat, _ in built]
    feh_min = [float(cat["feh"].min()) for _, _, _, cat, _ in built]
    print(f"{len(jobs)} catalogs, N = {cfg['scan']['n_detected']}; metal-poor per catalog: {n_poor}",
          flush=True)

    order = np.argsort(n_det)[::-1]          # biggest catalogs (slowest fits) first
    t0 = time.time()
    with Pool(n_processes(cfg)) as pool:
        res_sorted = pool.map(fit_one, [jobs[i] for i in order], chunksize=1)
    res = [None] * len(jobs)
    for i, r in zip(order, res_sorted):
        res[i] = r
    print(f"  done in {(time.time() - t0) / 60:.1f} min")

    out = HERE / cfg["paths"]["scan"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_detected=np.array(n_det), n_poor=np.array(n_poor),
             feh_min=np.array(feh_min), q=np.array([r["q"] for r in res]), quantiles=QUANTILES,
             samples=np.array([r["samples"] for r in res]),
             below_truth=np.array([r["below_truth"] for r in res]),
             converged=np.array([r["converged"] for r in res]), seeds=seeds,
             logz=np.array([r["logz"] for r in res]),
             logzerr=np.array([r["logzerr"] for r in res]),
             seconds=np.array([r["seconds"] for r in res]),
             pivot=np.array([r["pivot"] for r in res]),
             truth=truth_vector(cfg), names=fit_names(cfg), release=cfg["gaia"]["release"])
    print(f"Saved {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
