#!/bin/bash
# Set job requirements

#SBATCH -J Cluster04
#SBATCH -t 16:00:00
#SBATCH -o o_%j.%x
#SBATCH -e e_%j.%x
#SBATCH -p batch
#SBATCH --ntasks-per-node=11
#SBATCH --mem=100G
#SBATCH --mail-type=END
#SBATCH --mail-user=henrydayhall@pm.me
#============================ PBS part ends =====================

source activate myenv


cd $SLURM_SUBMIT_DIR
echo "running $SLURM_JOB_NAME"
echo "~~~~~~~~~~~~~~~~~~~~~~~"
cat scripts/iridis_job_script.sh
echo "~~~~~~~~~~~~~~~~~~~~~~~"


# in theory this prevents the core files from being created
ulimit -c 0  

megaignore="/scratch/hadh1g17/jets/megaIgnore"

#ipython3 scripts/preprocess.py $megaignore/heavyHiggs/events_07.hepmc $megaignore/10000_pileup_events.parquet
#ipython3 scripts/run_scan_score.py 19 $megaignore/lightHiggs/00_01_signal_pileup.parquet 15 0.2
ipython3 scripts/run_scan_score.py 15 $megaignore/lightHiggs/00_04_signal.parquet 15


