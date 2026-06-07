#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

python -u -m main \
  mode=plan \
  loader.global_batch_size=1 \
  loader.batch_size=1 \
  loader.eval_batch_size=1 \
  data=planning_empty \
  data.cache_dir=$DATA_DIR \
  model=planner_empty \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=8 \
  sampling.solver=euler \
  sampling.steps=[4] \
  algo.double_temb=False \
  loader.num_workers=16 \
  checkpointing.resume_ckpt_path=/home/peter/uva/plan-proj/flow_map/outputs/planning-empty-train/2026.05.25/212606/checkpoints/1-95000.ckpt
