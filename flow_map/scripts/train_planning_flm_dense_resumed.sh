#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

python -u -m main \
  loader.global_batch_size=64 \
  loader.batch_size=2 \
  loader.eval_batch_size=2 \
  data=planning_dense \
  data.cache_dir=$DATA_DIR \
  wandb.project=planning \
  wandb.name=planning_dense_med \
  model=planner_dense \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=1 \
  sampling.solver=euler \
  sampling.steps=[1024] \
  trainer.max_steps=1500000 \
  trainer.precision=bf16-mixed \
  optim.lr=3e-4 \
  algo.double_temb=False \
  trainer.val_check_interval=1000 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=1000 \
  loader.num_workers=4 \
  checkpointing.resume_from_ckpt=True \
  checkpointing.resume_ckpt_path=/home/peter/uva/plan-proj/flow_map/outputs/planning-dense-train/2026.06.01/063437/checkpoints/0-64760.ckpt \


