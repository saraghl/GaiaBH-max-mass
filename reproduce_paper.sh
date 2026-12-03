#!/usr/bin/env bash
# Rebuild every data file behind the paper's figures, then the figures. The data files live in
# data/ and results/, which git does not track (they are large); this script makes them.
#
#   ./reproduce_paper.sh               every step, skipping those whose output already exists
#   ./reproduce_paper.sh figures       only the figures (needs the outputs of steps 1-5)
#   FORCE=1 ./reproduce_paper.sh       redo every step
#
# Environments (see README): PY runs the main environment (environment.yml), PY_COSMIC the COSMIC
# one (environment-cosmic.yml, steps 2 and 3), e.g.
#   PY=../envs/gaia-bh-maxmass/bin/python PY_COSMIC=../envs/cosmic/bin/python ./reproduce_paper.sh
#
# Before step 1, download table 1 of Andrae, Rix & Chandra (2023) from their Zenodo record to
# data/andrae2023/table_1_catwise.csv.gz. Step 1 queries the ESA Gaia archive.
#
# The scans use 4 catalogs per N_BH (PISN_N_MOCKS=4), as in the paper; config.yaml's scan.n_mocks
# (10) would give other catalogs, since the catalog seeds are drawn in one block per N.
# Every step is seeded, so a rerun gives the same files for the same package versions.
#
# Times on 4 cores: step 4 about 45 minutes, step 5 about 1.5 hours, the figures a minute.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
PY_COSMIC=${PY_COSMIC:-$PY}
export PISN_N_MOCKS=4
mkdir -p results/logs

# run <output> <log name> <command...>: run the command unless <output> exists
run() {
    local out=$1 log=$2; shift 2
    if [[ -e $out && ${FORCE:-0} != 1 ]]; then
        echo "  have $out"
        return
    fi
    echo "  making $out (log: results/logs/$log.log)"
    "$@" > "results/logs/$log.log" 2>&1
}

if [[ ${1:-} != figures ]]; then
    echo "1. host pool: real Gaia DR3 stars with XP metallicities and FLAME masses"
    if [[ ! -e data/dr3_flame_pool.npz || ${FORCE:-0} == 1 ]]; then
        [[ -e data/andrae2023/table_1_catwise.csv.gz ]] || {
            echo "  missing data/andrae2023/table_1_catwise.csv.gz (Andrae+23 table 1, Zenodo)"; exit 1; }
        run data/gaia_dr3/dr3_random_xp.csv pool_query "$PY" -u scripts/01_pool.py query
        run data/gaia_dr3/companions_dr3_andrae.csv pool_match "$PY" -u scripts/01_pool.py match
    fi
    run data/dr3_flame_pool.npz pool "$PY" -u scripts/01_pool.py pool

    echo "2. COSMIC single stars for the calibration (fig_calibration, Table I)"
    run results/cosmic_andrae_rapid.npz cosmic_sample "$PY_COSMIC" -u scripts/02_cosmic_sample.py rapid

    echo "3. heaviest COSMIC BH per [M/H] for every prescription (fig_cosmic_prescriptions, fig_mpi, fig_calibration)"
    run results/cosmic_curves.npz cosmic_curves "$PY_COSMIC" -u scripts/03_cosmic_curves.py

    echo "4. calibration of the model to COSMIC at [M/H] < 0 (Table I, fig_calibration)"
    run results/cosmic_calibration_rapid_cap_n40_slope_feh0.npz calib_slope \
        "$PY" -u scripts/04_calibrate.py rapid n=40 slope
    run results/cosmic_calibration_rapid_cap_n40_feh0.npz calib_const \
        "$PY" -u scripts/04_calibrate.py rapid n=40

    echo "5. fit of the 19 DR4 BHs, and the DR5 scans (fig_dr4_mmax, fig_corner, fig_cosmic_prescriptions, fig_mpi)"
    run dr4_fit/fit_dr4_fNone_slope_per_star.npz dr4_slope "$PY" -u dr4_fit/fit_dr4.py None slope per_star
    run dr4_fit/fit_dr4_fNone_per_star.npz dr4_const "$PY" -u dr4_fit/fit_dr4.py None per_star
    for r in dr5 dr5_f10 dr5_f20 dr5_f30 dr5_f50 dr5_fitconst dr5_f20_fitconst; do
        run "results/$r.npz" "$r" env PISN_RUN="$r" "$PY" -u scripts/05_scans.py
    done
fi

echo "figures (written to ../paper/jay_plots if it exists, else figures/; PISN_FIGDIR overrides)"
for f in fig_dr4_mmax fig_corner fig_cosmic_prescriptions fig_mpi fig_calibration fig_selection; do
    "$PY" "dr4_fit/$f.py" 2>&1 | grep -E "Saved|Error" || { echo "  $f failed"; exit 1; }
done
