# GaiaBH-max-mass

Code for *From stellar winds to pair instability: the metallicity-dependent maximum black-hole
mass from Gaia DR4 and DR5* by S. Gholamhoseinian and D. Wadekar ([arXiv](https://arxiv.org/abs/2612.10168)).

Gaia finds dormant black holes (BHs) in binaries with a luminous star. The spectrum of that star
gives the metallicity of the system. We use these systems to measure how the maximum BH mass
changes with metallicity. The code fits the 19 Gaia DR4 BHs and forecasts what DR5 will measure
from mock catalogs.

## Model

At metallicity [M/H] the BH masses follow

$$p(m \mid [\mathrm{M/H}]) \propto m^{-\alpha([\mathrm{M/H}])}\, S(m; m_\mathrm{min}, \delta_m)\, \Theta\left[m_\mathrm{max}([\mathrm{M/H}]) - m\right]$$

$$m_\mathrm{max} = \left[L^{-n} + m_\mathrm{PI}^{-n}\right]^{-1/n}, \qquad L = m_0 + \beta\,[\mathrm{M/H}], \qquad \alpha([\mathrm{M/H}]) = \alpha + \alpha_1 [\mathrm{M/H}]$$

The maximum BH mass follows the line L and levels off at the pair-instability mass m_PI. The free
parameters are α, α1, m0, β and m_PI. We fix m_min, δm and n = 40. The code and `config.yaml`
call m_PI `m_cap`.

The reference values of the parameters come from a fit to the BHs that COSMIC v4.3.2 forms at
[M/H] ≤ 0. The hosts of the mock BHs are real Gaia DR3 stars with XP metallicities and FLAME
masses. The fits are hierarchical Bayesian analyses that include the Gaia selection. We sample
the posteriors with dynesty.

## Contents

| Path | What it holds |
|---|---|
| `config.yaml` | all settings (reference values, Gaia cuts, priors, scans) and the list of runs |
| `src/lib_model.py` | population model, likelihood with selection effects, nested sampling |
| `src/lib_mock.py` | mock binaries, orbits, Gaia detection cuts and measurement errors |
| `src/plotting.py` | figure style |
| `scripts/01_pool.py` … `05_scans.py` | host pool, COSMIC runs, calibration and DR5 scans |
| `dr4_fit/dr4_sample.csv` | the 19 fitted DR4 BHs, from Table 1 of the Gaia DR4 BH paper |
| `dr4_fit/fit_dr4.py` | fit of the DR4 BHs |
| `dr4_fit/fig_*.py` | the figures of the paper |
| `reproduce_paper.sh` | runs everything in order |
| `cluster/run_scans_slurm.sh` | the scans on a Slurm cluster |
| `tests/` | checks of the model, likelihood, selection and mocks (`python -m pytest tests`) |

`data/` and `results/` are made by the scripts. They are large and not tracked.
`scripts/06_paper_figures.py` makes the figures of an earlier version of the analysis.

## Setup

Two conda environments are needed. COSMIC runs on Linux or macOS (use WSL on Windows).

```
conda env create -f environment.yml          # everything except COSMIC
conda env create -f environment-cosmic.yml   # steps 2 and 3
```

Download table 1 of Andrae, Rix & Chandra (2023) from their Zenodo record. Save it as
`data/andrae2023/table_1_catwise.csv.gz`. Step 1 also queries the ESA Gaia archive.

## Reproducing the paper

```
./reproduce_paper.sh             # every step, skips outputs that already exist
./reproduce_paper.sh figures     # only the figures
FORCE=1 ./reproduce_paper.sh     # redo every step
```

Set `PY` and `PY_COSMIC` to the Python of each environment if they are not on your path. Run
from the repository root. The script does the following.

1. Builds the host pool from Gaia DR3.
2. Draws the COSMIC single stars used for the calibration.
3. Finds the heaviest COSMIC BH at each metallicity for every prescription.
4. Fits the model to COSMIC (Table I).
5. Fits the DR4 BHs and runs the DR5 scans.
6. Makes the figures.

On 4 cores step 4 takes about 45 minutes and step 5 about 1.5 hours. Every step is seeded. A
rerun with the same package versions gives the same files.

The DR5 scans are the runs below. Each has 4 mock catalogs at N = 30, 45, 100 and 300 BHs.

| Run | Hosts |
|---|---|
| `dr5` | the unaltered pool |
| `dr5_f10` … `dr5_f50` | 10, 20, 30 or 50% of the detected hosts below [M/H] = -1.31 |
| `dr5_fitconst`, `dr5_f20_fitconst` | as `dr5` and `dr5_f20`, fitted with a constant α |

One run can be done alone with `PISN_RUN=dr5_f20 PISN_N_MOCKS=4 python scripts/05_scans.py`.

| Figure | Script |
|---|---|
| Fig. 1 | `dr4_fit/fig_dr4_mmax.py` |
| Fig. 2 | `dr4_fit/fig_corner.py` |
| Fig. 3 | `dr4_fit/fig_cosmic_prescriptions.py` |
| Fig. 4 | `dr4_fit/fig_mpi.py` |
| Appendix A | `dr4_fit/fig_calibration.py` |
| Appendix C | `dr4_fit/fig_selection.py` |

The figures go to `figures/` unless `PISN_FIGDIR` is set.

## Citation

If you use this code, please cite the paper: ([arXiv](https://arxiv.org/abs/2612.10168))
