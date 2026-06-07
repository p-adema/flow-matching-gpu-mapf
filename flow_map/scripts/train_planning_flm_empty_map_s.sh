#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

python -u -m main \
  loader.global_batch_size=24 \
  loader.batch_size=24 \
  loader.eval_batch_size=24 \
  data=planning_empty_map \
  data.cache_dir=$DATA_DIR \
  wandb.project=planning \
  wandb.name=planning_empty_map_s \
  model=planner_empty_map_s \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=1 \
  sampling.solver=euler \
  sampling.steps=[1024] \
  trainer.max_steps=150000 \
  trainer.precision=bf16-mixed \
  optim.lr=3e-4 \
  algo.double_temb=False \
  trainer.val_check_interval=10 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  loader.num_workers=4 \

