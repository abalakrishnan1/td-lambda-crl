#!/bin/bash
#SBATCH -A coc
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 5
#SBATCH --mem=16G
#SBATCH -t 10:00:00
#SBATCH -o logs/%x_%j.out
# usage sbatch spiral_job.sbatch LAMBDA
cd ~/scratch/td-lambda-crl/spiral
~/scratch/tdl-env/bin/python crl_spiral.py --sweep --lams "$1" --seeds 5 --workers 5 --out results_spiral/runs
