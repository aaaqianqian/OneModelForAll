#!/bin/bash

set -e

accelerate launch train.py \
  --pretrained_model_name_or_path diffusers/stable-diffusion-xl-1.0-inpainting-0.1 \
  --data_dir dataset/ \
  --output_dir output/omfa_mix \
  --width 768 \
  --height 1024 \
  --train_batch_size 8 \
  --test_batch_size 8 \
  --learning_rate 5e-6 \
  --num_train_epochs 60 \
  --logging_steps 5000 \
  --checkpointing_epoch 10 \
  --mixed_precision fp16
