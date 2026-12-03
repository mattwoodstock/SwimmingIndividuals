#!/bin/bash
#SBATCH --job-name=si_calib
#SBATCH --array=1-{{NJOBS}}%{{MAXPAR}}
#SBATCH --cpus-per-task={{THREADS}}
#SBATCH --time=24:00:00
#SBATCH --output={{LOGDIR}}/task_%a.out
# Add partition / account / GPU lines for your cluster here, e.g.
# #SBATCH --partition=gpu
# #SBATCH --gres=gpu:1
RUN_DIR=$(sed -n "${SLURM_ARRAY_TASK_ID}p" {{JOBLIST}})
julia --project={{ROOT}} -t {{THREADS}} -e 'using SwimmingIndividuals; SwimmingIndividuals.Calibration.evaluate_run(ARGS[1], ARGS[2])' {{CONFIG}} "$RUN_DIR"
