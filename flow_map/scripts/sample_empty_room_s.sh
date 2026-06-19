#!/bin/bash

DATA_DIR="/home/peter/uva/plan-proj/flow-map/data"

USE_COMPILE=True python -u -m main \
  mode=save_traj_heurs \
  loader.global_batch_size=1 \
  loader.batch_size=1 \
  loader.eval_batch_size=1 \
  data=planning_empty_room \
  data.cache_dir=$DATA_DIR \
  model=planner_empty_room_s \
  algo=flm_planner \
  model.length=1024 \
  sampling.num_sample_batches=8 \
  sampling.solver=euler \
  sampling.steps="[1, 2, 4, 8, 16]" \
  algo.double_temb=False \
  loader.num_workers=2 \
  checkpointing.resume_ckpt_path=/home/peter/uva/plan-proj/flow_map/checkpoints/empty_room_s.ckpt
