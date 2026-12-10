#!/bin/bash
# submit OGBench runs one per job on fast GPUs only
cd ~/scratch/td-lambda-crl/slurm && mkdir -p logs
SLOW=$(scontrol show hostnames $(sinfo -p coc-gpu,ice-gpu -h -o "%N %G" | grep -E "mi210|r9700|v100|rtx_6000" | awk '{print $1}' | paste -sd, -) | paste -sd, -)
n=0
sub() { sbatch --parsable --exclude="$SLOW" -J "$1_l$2_s$3" ogb_one.sbatch "$1" "$2" "$3" >/dev/null && n=$((n+1)); }
S=pointmaze-medium-stitch-v0
for s in 0 1 2 3 4 5 6 7; do for l in 1.0 0.99 0.9 0.0; do sub $S $l $s; done; done
echo "submitted $n jobs"
