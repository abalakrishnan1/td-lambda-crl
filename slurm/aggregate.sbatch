#!/bin/bash
#SBATCH -A coc
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# build OGBench tables and figures after all jobs end
OUT=$HOME/scratch/td-lambda-crl/final_results; mkdir -p $OUT
cd ~/scratch/td-lambda-crl/ogbench_tdl/ogbench/impls
~/scratch/tdl-env/bin/python ../../aggregate.py --save_dir $HOME/scratch/tdl/exp/ --out $OUT/ogbench | tee $OUT/ogbench_summary.txt
