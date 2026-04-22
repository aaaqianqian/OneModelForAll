#!/bin/bash

set -e

# VITON-HD try-on
accelerate launch inference.py \
  --dataset "vitonhd" \
  --pretrained_model_name_or_path "liujx233/OneModelForAll" \
  --width 768 \
  --height 1024 \
  --num_inference_steps 30 \
  --output_dir "result_vitonhd_tryon" \
  --data_dir "dataset/" \
  --seed 42 \
  --test_batch_size 2 \
  --guidance_scale 2.0 \
  --task_type "tryon"

# VITON-HD try-off
accelerate launch inference.py \
  --dataset "vitonhd" \
  --pretrained_model_name_or_path "liujx233/OneModelForAll" \
  --width 768 \
  --height 1024 \
  --num_inference_steps 30 \
  --output_dir "result_vitonhd_tryoff" \
  --data_dir "dataset/" \
  --seed 42 \
  --test_batch_size 2 \
  --guidance_scale 2.0 \
  --task_type "tryoff"

# DeepFashion try-on
accelerate launch inference.py \
  --dataset "deepfashion" \
  --pretrained_model_name_or_path "liujx233/OneModelForAll" \
  --width 768 \
  --height 1024 \
  --num_inference_steps 30 \
  --output_dir "result_df_tryon" \
  --data_dir "dataset/" \
  --test_json "" \
  --seed 42 \
  --test_batch_size 2 \
  --guidance_scale 2.0 \
  --task_type "tryon"

# DeepFashion try-off
accelerate launch inference.py \
  --dataset "deepfashion" \
  --pretrained_model_name_or_path "liujx233/OneModelForAll" \
  --width 768 \
  --height 1024 \
  --num_inference_steps 30 \
  --output_dir "result_df_tryoff" \
  --data_dir "dataset/" \
  --test_json "" \
  --seed 42 \
  --test_batch_size 2 \
  --guidance_scale 2.0 \
  --task_type "tryoff"
