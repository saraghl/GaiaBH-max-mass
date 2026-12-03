# Forecast: the maximum black-hole mass against metallicity from Gaia DR4 and DR5

Code to reproduce the results of *[paper title, authors, arXiv id]*.

We forecast how precisely the black-hole (BH) binaries expected from Gaia DR4 and DR5 can measure
the maximum BH mass as a function of metallicity, and the ceiling set by pair instability. Mock
catalogs pair real Gaia DR3 stars with BHs drawn from a population model calibrated to the
population-synthesis code COSMIC, apply the Gaia detection cuts, and are fitted with a
hierarchical Bayesian analysis that includes the selection effects.

**Model.** At metallicity [M/H], BH masses follow
`p(m | [M/H]) ∝ m^-α S(m; m_min, δm) Θ(m_max - m)`, with
`m_max = [L^-n + m_PI^-n]^(-1/n)` and `L = m0 + β [M/H]`, where m_PI is the ceiling set by
pair instability. The free parameters are α, m0, β and m_PI. m_min, δm and n = 40 are fixed.
In the code and in `config.yaml`, m_PI is called `m_cap`.

## Layout

| Path | Content |
|---|---|
| `config.yaml` | every setting of the paper: reference values, detection cuts, priors, scans; `runs` lists the six scans |
| `src/lib_model.py` | population model, likelihood with selection effects, nested sampling (dynesty) |
| `src/lib_mock.py` | mock binaries, orbits, Gaia detection cuts, measurement errors, selection function |
| `src/plotting.py` | figure style |
| `scripts/01_pool.py` … `06_paper_figures.py` | the pipeline, in order (below) |
| `cluster/run_scans_slurm.sh` | step 5 on a Slurm cluster |
| `tests/` | checks of the model, likelihood, selection and mocks (`python -m pytest tests`) |
| `cosmic_Params.ini` | COSMIC settings (its defaults; the scripts change one flag at a time) |

`data/`, `results/` and `figures/` are created by the scripts and are not tracked.

## Environments

```
conda env create -f environment.yml          # steps 1 and 4-6, tests
conda env create -f environment-cosmic.yml   # steps 2-3 (COSMIC; Linux or macOS, WSL on Windows)
```

## Reproducing the paper

**Current figures (branch `alpha-slope`, analysis at [M/H] <= 0).** `./reproduce_paper.sh` makes
every data file behind the five figures of `dr4_fit/fig_*.py` (host pool, COSMIC samples and
curves, calibration, DR4 fit, DR5 scans) and then the figures. It skips each step whose output
already exists, so after a clone it runs the whole pipeline and afterwards only what is missing;
`./reproduce_paper.sh figures` remakes only the figures. The data files are not tracked. See the
script's header for the environments and the one manual download. The steps below describe the
earlier version of the analysis.


Run every command from the repository root.

**1. Companion pool** (`data/dr3_flame_pool.npz`, 505,816 stars). First download table 1 of
Andrae, Rix & Chandra (2023) from their Zenodo record to `data/andrae2023/table_1_catwise.csv.gz`.
```
python scripts/01_pool.py query     # Gaia DR3 stars with XP spectra, random_index < 10^7 (ESA archive)
python scripts/01_pool.py match     # their XP metallicities
python scripts/01_pool.py pool      # FLAME mass and [M/H] <= 0.25
```

**2. COSMIC single stars for the calibration** (COSMIC environment):
```
python scripts/02_cosmic_sample.py rapid
python scripts/02_cosmic_sample.py delayed
```

**3. COSMIC maximum BH mass for every prescription** (COSMIC environment):
```
python scripts/03_cosmic_curves.py
```

**4. Reference values (Table I).** These are already in `config.yaml`. This step reproduces them.
```
python scripts/04_calibrate.py rapid line     # alpha, m0, beta
python scripts/04_calibrate.py rapid n=40     # m_cap
python scripts/04_calibrate.py delayed line   # delayed row
```

**5. Scans.** For each run (`dr4`, `dr5`, `dr5_poor30`, `dr5_poor50`, `dr5_poor70`,
`dr5_poor90`), there are 10 catalogs at each N = 3 … 100, each fitted with dynesty. This takes
about 10 minutes per run on 32 cores.
```
PISN_RUN=dr5 python scripts/05_scans.py                  # one run, writes results/dr5.npz
sbatch -A <account> cluster/run_scans_slurm.sh           # all six on a Slurm cluster
```

**6. Figures and table** (`figures/`):
```
python scripts/06_paper_figures.py
```

| Output | Runs used |
|---|---|
| `population_corner` | `dr4`, `dr5` settings (simulated systems, no scan) |
| `posteriors_sigma_vs_n`, `corner_dr4_n30_dr5_n45`, `edge_vs_cosmic`, `rapid_vs_delayed` | `dr4`, `dr5` |
| `mcap_metal_poor.tex`, `mcap_metal_poor_posteriors` | `dr5`, `dr5_poor30` … `dr5_poor90` |
| `pisn_lowz` | `dr5`, `dr5_poor30`, `dr5_poor90` |

Every catalog has its own seed (`seed` in `config.yaml`), so all results are reproducible. A
catalog can be rebuilt without refitting, as in `python scripts/06_paper_figures.py count-lowz`.

## Citation

If you use this code, please cite *[paper reference]*.
