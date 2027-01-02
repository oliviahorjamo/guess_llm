#!/bin/bash
#SBATCH --job-name=train_mag_reg
#SBATCH --account=project_2021610
#SBATCH --partition=gpumedium
#SBATCH --time=01:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=/scratch/project_2021610/oliviahorjamo/logs/%x_%j.out


# TODO:
# 1. source the settings and activate the environment including the venv env
# 2. train the probe but set the nr of epochs to a smaller one so that I can just quickly check that the loop works

set -eo pipefail

source /projappl/project_2021610/oliviahorjamo/masters-thesis/roihu/settings.sh


module purge
module load "$PYTORCH_MODULE"

source "/projappl/project_2021610/oliviahorjamo/guess_llm/venv-env/bin/activate"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK HF_HOME=$ROIHU_HF_HOME THESIS_RESULTS_DIR=$RESULTS_DIR THESIS_DATA_DIR=$THESIS_DATA_DIR THESIS_SAVED_MODELS_DIR=$THESIS_SAVED_MODELS_DIR WANDB_MODE=offline

cd /projappl/project_2021610/oliviahorjamo/guess_llm

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "git commit: $(git rev-parse --short HEAD)"
git status --short src scripts configs | grep -q . && echo "WARNING: uncommitted changes in src/, scripts/ or configs/ (the run uses them)"
nvidia-smi --query-gpu=name,memory.total --format=csv

SCALE=${1:?give the scale: 1.0, 10.0, 1000.0 or 10000.0}
TARGET=${2:?give the target: greedy, mean or median}
shift 2                       # now "$@" holds only the extra overrides

srun python -u src/guess_llm/probe/train.py --config-name="multi_func_${SCALE}" model=mag_reg "++model.target=${TARGET}" "$@"
# srun python -m guess_llm.probe.train --config-name=multi_func_1.0 model=mag_reg ++model.target=greedy

echo "Job finished $(date)"
