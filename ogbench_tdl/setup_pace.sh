#!/bin/bash
# one time PACE setup run from ogbench_tdl
set -e
OGB_COMMIT=6eda27402c69681cfe584cc9f3a3fe2a24ec9163  # tested OGBench commit
module load anaconda3 2>/dev/null || module load anaconda3/2023.03
ENV=~/scratch/tdl-env
[ -d $ENV ] || conda create -y -p $ENV python=3.11
eval "$(conda shell.bash hook)" && conda activate $ENV
pip install -q "jax[cuda12]==0.4.30" "flax==0.8.5" "distrax==0.1.5" "tensorflow-probability==0.24.0" \
  "optax==0.2.3" "chex==0.1.86" "orbax-checkpoint==0.5.20" "ml_collections==1.0.0" "numpy==1.26.4" \
  "wandb==0.17.9" "ogbench==1.2.2" matplotlib moviepy
[ -d ogbench ] || git clone https://github.com/seohongpark/ogbench.git
cd ogbench && git checkout -q $OGB_COMMIT && python ../make_crl_tdl.py
python -c "import jax; print('JAX devices:', jax.devices())"
