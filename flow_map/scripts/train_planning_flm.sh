#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

python -u -m main \
  loader.global_batch_size=4 \
  loader.batch_size=1 \
  loader.eval_batch_size=1 \
  data=planning_32 \
  data.cache_dir=$DATA_DIR \
  wandb.project=planning \
  wandb.name=planning_flm_pos \
  model=small_planner \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=1 \
  sampling.solver=euler \
  sampling.steps=[1024] \
  trainer.max_steps=1500000 \
  trainer.precision=bf16-mixed \
  optim.lr=3e-4 \
  trainer.val_check_interval=999999 \
  algo.double_temb=False \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
