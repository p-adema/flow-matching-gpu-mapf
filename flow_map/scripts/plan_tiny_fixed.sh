#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

python -u -m main \
  mode=plan \
  loader.global_batch_size=1 \
  loader.batch_size=1 \
  loader.eval_batch_size=1 \
  data=planning_8_fixed \
  data.cache_dir=$DATA_DIR \
  model=tiny_planner \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=1 \
  sampling.solver=euler \
  sampling.steps=[32] \
  trainer.max_steps=150000 \
  trainer.precision=bf16-mixed \
  algo.double_temb=False \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  loader.num_workers=16 \
  checkpointing.resume_ckpt_path=/home/peter/uva/plan-proj/flow_map/outputs/planning8-fixed-train/2026.05.13/003708/checkpoints/95-75000.ckpt
