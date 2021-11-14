#!/bin/bash
# Set job requirements

#SBATCH -J Spectral
#SBATCH -t 20:00:00
#SBATCH -o o_%j.%x
#SBATCH -e e_%j.%x
#SBATCH -p batch
#SBATCH --ntasks-per-node=10
#SBATCH --mem=300G
#SBATCH --mail-type=END
#SBATCH --mail-user=henrydayhall@pm.me
#============================ slurm part ends =====================

# If you want to change the wall time, also change the DURATION
# The job starts lookign for a graceful exit point when there is 1h left,
# as indicated by DURATION.
# If it exits gracefully, then it should pick up where it left off if it is rerun.

# Lowering the number of tasks per node is probably a bad idea
# the job starts off on a single thread, then spawns 9 more threads,
# I don't know if requesting less than 10 tasks would make the job run slowly
# or just annoy the iridis supprot staff, becuase the job used more
# resources than requested.

# Lowering the memory requirments is also dicey,
# at first it should just reduce the performance,
# but below say 100G, I think the job would either crash
# or use more resources than requested.

echo "Running $SLURM_JOB_NAME"
echo "Loading singularity module"
module load singularity

echo "Moving to shared folder with singularity container"
cd /scratch/hadh1g17/container2

echo "Preventing the creation of core files"
# this use up file storage quotas too fast
ulimit -c 0  

echo "Setting duration"
# if you change the job wall time, change this to match
export DURATION=20

echo "Running container"
singularity run --env USER=$USER --env DURATION=$DURATION pileup.sif


