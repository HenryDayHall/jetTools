#!/bin/bash
# Set job requirements

#SBATCH -J ClusterTest
#SBATCH -t 10:00:00
#SBATCH -o o_%j.%x
#SBATCH -e e_%j.%x
#SBATCH -p batch
#SBATCH --ntasks-per-node=11
#SBATCH --mem=220G
#SBATCH --mail-type=END
#SBATCH --mail-user=henrydayhall@pm.me
#============================ PBS part ends =====================

source activate myenv


cd $SLURM_SUBMIT_DIR
echo "running $SLURM_JOB_NAME"

# in theory this prevents the core files from being created
ulimit -c 0  

megaignore="/scratch/hadh1g17/jets/megaIgnore"

#ipython3 scripts/preprocess.py $megaignore/lightHiggs/events_07.hepmc $megaignore/10000_pileup_events.parquet
ipython3 scripts/run_scan_score.py 9 $megaignore/lightHiggs/477_signal_events_pileup.parquet 1
#ipython3 scripts/run_scan_score.py 9 $megaignore/lightHiggs/test.parquet 1


