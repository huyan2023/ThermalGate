#!/usr/bin/env bash
set -e
cd /mnt/workspace/thermal_gate_project/OpenTherm
sed -i 's/RESUME_EVERY = 10/RESUME_EVERY = 1/' exp/exp_operator.py
PYTHONPATH=. python run.py --model UFNO --data level4 --task train --root_path .. --checkpoints ../checkpoints_ufno_s1 --seed 1 --epochs 100 --batch_size 20 --device cuda 2>&1 | tee ../train_ufno_s1.log
PYTHONPATH=. python run.py --model UFNO --data level4 --task train --root_path .. --checkpoints ../checkpoints_ufno_s2 --seed 2 --epochs 100 --batch_size 20 --device cuda 2>&1 | tee ../train_ufno_s2.log
