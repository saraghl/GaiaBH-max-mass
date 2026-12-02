"""Step 1: the companion pool (host stars of the mock BHs).

A random subset of Gaia DR3 stars with XP spectra, matched by source_id to the XP metallicities
of Andrae, Rix & Chandra (2023, table 1), keeping stars with a DR3 FLAME mass and [M/H] <= 0.25.
Result: data/dr3_flame_pool.npz (505,816 stars in the paper).

    python scripts/01_pool.py query     DR3 stars with XP spectra and random_index < 10^7, from the
                                        ESA Gaia archive (in windows below its row cap; finished
                                        windows are kept, so a rerun resumes)
    python scripts/01_pool.py match     keep the Andrae table 1 metallicities of those stars
    python scripts/01_pool.py pool      the pool: FLAME mass, [M/H] <= 0.25, raw DR3 parallaxes

Needs data/andrae2023/table_1_catwise.csv.gz (Andrae et al. 2023, table 1, from their Zenodo
record) before `match`. Everything is written under data/.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DR3_FILE = DATA / "gaia_dr3" / "dr3_random_xp.csv"
WINDOW_DIR = DATA / "gaia_dr3" / "windows"
ANDRAE_T1 = DATA / "andrae2023" / "table_1_catwise.csv.gz"
MATCHED_FILE = DATA / "gaia_dr3" / "companions_dr3_andrae.csv"
POOL_FILE = DATA / "dr3_flame_pool.npz"

RANDOM_INDEX_LIMIT = 10_000_000
QUERY = """
SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.phot_g_mean_mag,
       g.bp_rp, g.random_index, ap.mass_flame
FROM gaiadr3.gaia_source AS g
LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON g.source_id = ap.source_id
WHERE g.has_xp_continuous = 'True'
  AND g.random_index >= {lo} AND g.random_index < {hi}
"""
ARCHIVE_ROW_CAP = 50_000      # rows per query for anonymous users
WINDOW = 350_000              # random_index range per query: ~42,400 rows with XP spectra
MIN_ROWS = 38_000             # a full window gives 42,100-42,700 rows; fewer = cut off
T1_COLUMNS = ["source_id", "mh_xgboost", "teff_xgboost", "logg_xgboost"]
FEH_MAX = 0.25                # upper limit on [M/H] (COSMIC's Z range ends at +0.33)


def query_window(gaia, lo, hi, tries=5, pause=60):
    """One random_index window, retried if the archive fails or returns a cut-off result."""
    for attempt in range(1, tries + 1):
        try:
            df = gaia.launch_job_async(QUERY.format(lo=lo, hi=hi)).get_results().to_pandas()
        except Exception as e:                       # archive errors (e.g. HTTP 500)
            print(f"    attempt {attempt}: {type(e).__name__}, retrying in {pause} s", flush=True)
        else:
            if len(df) >= ARCHIVE_ROW_CAP:
                raise SystemExit(f"window {lo:,}-{hi:,} hit the archive cap of "
                                 f"{ARCHIVE_ROW_CAP:,} rows: make WINDOW smaller")
            if hi - lo < WINDOW or len(df) >= MIN_ROWS:   # last window may be shorter
                return df
            print(f"    attempt {attempt}: only {len(df):,} rows (cut off), retrying in "
                  f"{pause} s", flush=True)
        time.sleep(pause)
    raise SystemExit(f"window {lo:,}-{hi:,} failed {tries} times: rerun later; finished "
                     "windows are kept and will be skipped")


def run_query(limit=RANDOM_INDEX_LIMIT):
    from astroquery.gaia import Gaia

    Gaia.ROW_LIMIT = -1
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    t0, parts = time.time(), []
    edges = list(range(0, int(limit), WINDOW)) + [int(limit)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        path = WINDOW_DIR / f"ri_{lo:010d}_{hi:010d}.csv"
        if path.exists():
            df = pd.read_csv(path, dtype={"source_id": "int64", "SOURCE_ID": "int64"})
        else:
            df = query_window(Gaia, lo, hi)
            df.to_csv(path, index=False)
        parts.append(df)
        print(f"  random_index {lo:>10,d} - {hi:>10,d}: {len(df):6,d} rows", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.columns = [c.lower() for c in df.columns]
    df["source_id"] = df["source_id"].astype("int64")    # never as float: IDs reach ~7e18
    df.to_csv(DR3_FILE, index=False)
    print(f"{len(df):,} DR3 stars with XP spectra in {time.time() - t0:.0f} s -> {DR3_FILE}")


def run_match(chunksize=5_000_000):
    """Keep the table 1 rows whose source_id is in our DR3 subset (exact integer match)."""
    dr3 = pd.read_csv(DR3_FILE, dtype={"source_id": "int64"})
    assert dr3["source_id"].is_unique, "duplicate source_id in the DR3 subset"
    wanted = set(dr3["source_id"].to_numpy().tolist())
    kept, n_read = [], 0
    for chunk in pd.read_csv(ANDRAE_T1, usecols=T1_COLUMNS, dtype={"source_id": "int64"},
                             chunksize=chunksize):
        n_read += len(chunk)
        kept.append(chunk[chunk["source_id"].isin(wanted)])
        print(f"  read {n_read:>12,d} rows, matched so far {sum(len(k) for k in kept):,}", flush=True)
    t1 = pd.concat(kept, ignore_index=True)
    assert t1["source_id"].is_unique
    pool = dr3.merge(t1, on="source_id", how="inner", validate="one_to_one")
    pool = pool.rename(columns={"mh_xgboost": "mh", "teff_xgboost": "teff", "logg_xgboost": "logg"})
    pool.to_csv(MATCHED_FILE, index=False)
    print(f"matched: {len(pool):,} of {len(dr3):,} DR3 stars -> {MATCHED_FILE}")


def galactic_latitude(ra, dec):
    """Galactic latitude b [deg] from ICRS ra, dec [deg]."""
    ra, dec = np.radians(ra), np.radians(dec)
    ra_p, dec_p = np.radians(192.85948), np.radians(27.12825)
    sin_b = np.sin(dec) * np.sin(dec_p) + np.cos(dec) * np.cos(dec_p) * np.cos(ra - ra_p)
    return np.degrees(np.arcsin(np.clip(sin_b, -1, 1)))


def run_pool():
    """Stars with a FLAME mass and [M/H] <= FEH_MAX; raw DR3 parallaxes (no zero-point shift)."""
    p = pd.read_csv(MATCHED_FILE, dtype={"source_id": "int64"})
    n0 = len(p)
    p = p[p["mass_flame"].notna() & (p["mh"] <= FEH_MAX)]
    pool = {
        "source_id": p["source_id"].to_numpy(),
        "feh": p["mh"].to_numpy(np.float32),
        "parallax": p["parallax"].to_numpy(np.float32),
        "parallax_error": p["parallax_error"].to_numpy(np.float32),
        "g_mag": p["phot_g_mean_mag"].to_numpy(np.float32),
        "teff": p["teff"].to_numpy(np.float32),
        "logg": p["logg"].to_numpy(np.float32),
        "m_star": p["mass_flame"].to_numpy(np.float32),
        "ra": p["ra"].to_numpy(), "dec": p["dec"].to_numpy(),
    }
    pool["b"] = galactic_latitude(pool["ra"], pool["dec"]).astype(np.float32)
    assert len(np.unique(pool["source_id"])) == len(pool["source_id"])
    np.savez(POOL_FILE, **pool)
    mp = pool["feh"] <= -1
    print(f"{len(p):,} of {n0:,} matched stars have a FLAME mass and [M/H] <= {FEH_MAX} -> {POOL_FILE}")
    print(f"  metal-poor ([M/H] <= -1): {mp.sum():,} ({mp.mean():.2%})")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"query": run_query, "match": run_match, "pool": run_pool}.get(
        mode, lambda: print(__doc__))()
