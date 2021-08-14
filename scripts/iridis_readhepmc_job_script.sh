#!/bin/bash
# Set job requirements

#SBATCH -J ReadHepmc
#SBATCH -t 2:30:00
#SBATCH -o o_%j.%x
#SBATCH -e e_%j.%x
#SBATCH -p batch
#SBATCH --ntasks-per-node=1
#SBATCH --mem=40G
#SBATCH --mail-type=END
#SBATCH --mail-user=henrydayhall@pm.me
#============================ PBS part ends =====================

source activate myenv


cd $SLURM_SUBMIT_DIR
echo "running $SLURM_JOB_NAME"
echo "~~~~~~~~~~~~~~~~~~~~~~~"
cat scripts/iridis_readhepmc_job_script.sh
echo "~~~~~~~~~~~~~~~~~~~~~~~"

# in theory this prevents the core files from being created
ulimit -c 0  

megaignore="/scratch/hadh1g17/jets/megaIgnore"

ipython3 scripts/preprocess.py $megaignore/lightHiggs/events_10.hepmc $megaignore/10000_pileup_events.parquet


