#!/bin/bash
#SBATCH -A coc
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:50:00
#SBATCH --time-min=02:00:00
#SBATCH -o logs/%x_%j.out
# usage sbatch ogb_one.sbatch ENV LAMBDA SEED
C=$HOME/scratch/tdl/cache  # keep caches off the home quota
export WANDB_DIR=$C WANDB_CACHE_DIR=$C/wandb WANDB_CONFIG_DIR=$C/wandb_cfg WANDB_DATA_DIR=$C/wandb_data XDG_CACHE_HOME=$C MPLCONFIGDIR=$C/mpl TMPDIR=${TMPDIR:-/tmp}
nvidia-smi --query-gpu=name --format=csv,noheader
cd ~/scratch/td-lambda-crl/ogbench_tdl/ogbench/impls
~/scratch/tdl-env/bin/python ../../launch.py --env "$1" --lams "$2" --seed_list "$3" --parallel 1 \
  --save_dir $HOME/scratch/tdl/exp/ --log_dir $HOME/scratch/tdl/run_logs
