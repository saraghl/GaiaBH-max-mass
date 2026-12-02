#!/bin/bash
# Step 5 on a Slurm cluster: the scans of one or more config.yaml runs, one after another, each
# with 32 parallel fits (about 10 minutes per run on ASU Sol). Submit from the repository root:
#
#     sbatch -A <account> cluster/run_scans_slurm.sh                         (all six runs)
#     sbatch -A <account> --export=ALL,RUNS="dr4 dr5" cluster/run_scans_slurm.sh
#
# Each run writes results/<run>.npz and results/logs/<run>.log. Partition, QOS and the
# environment line below are those of ASU Sol: adapt them to your cluster.
#SBATCH --job-name=bh_maxmass_scans
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=0-06:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out

module load mamba/latest
source activate gaia-bh-maxmass
export PATH="$CONDA_PREFIX/bin:$PATH"
set -euo pipefail

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONIOENCODING=utf-8
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/logs
RUNS="${RUNS:-dr4 dr5 dr5_poor30 dr5_poor50 dr5_poor70 dr5_poor90}"
for run in $RUNS; do
    echo "$(date)  starting $run"
    PISN_RUN="$run" python -u scripts/05_scans.py > "results/logs/${run}.log" 2>&1 \
        && echo "$(date)  finished $run" || echo "$(date)  FAILED $run (see results/logs/${run}.log)"
done
