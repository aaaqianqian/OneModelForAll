<div align="center">
<h1>One Model For All : Unified Try-On and Try-Off in Any Pose via LLM-Inspired Bidirectional Tweedie Diffusion</h1>

<a href='https://onemodelforall.github.io/'><img src='https://img.shields.io/badge/Project-Page-green'></a>
<a href='https://arxiv.org/abs/2508.04559'><img src='https://img.shields.io/badge/Paper-Arxiv-red'></a>
<a href='https://huggingface.co/liujx233/OneModelForAll'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue'></a>


</div>

This is the official implementation of the paper ["One Model For All: Unified Try-On and Try-Off in Any Pose via LLM-Inspired Bidirectional Tweedie Diffusion"](https://arxiv.org/pdf/2508.04559).

Our project supports virtual try-on, virtual try-off, and arbitrary-pose try-on in a unified framework, enabling flexible outfit transfer from only a single portrait and a target garment.

Star ⭐ us if you like it!

---


![teaser](assets/teaser.png)&nbsp;


## Requirements

```
git clone https://github.com/aaaqianqian/OneModelForAll.git
cd OneModelForAll

conda env create -f environment.yml
conda activate omfa
```

## Data preparation

### SMPL map preprocessing

We use [4D-Humans](https://github.com/shubham-goel/4D-Humans) to estimate SMPL body information and generate the `image-smpl` maps used by this project. Please clone the official 4D-Humans repository under `preprocess/` first:

```bash
cd preprocess/
git clone https://github.com/shubham-goel/4D-Humans.git 
```

Then follow the official 4D-Humans installation instructions and run our preprocessing wrapper:

```bash
python preprocess/demo.py \
  --img_folder datasets/VITON-HD/train/image \
  --out_folder datasets/VITON-HD/train/image-smpl \
  --person_select largest \
  --no_save_npz
```

The wrapper reuses the official 4D-Humans `hmr2` pipeline and pretrained models. We do not redistribute 4D-Humans code or model weights in this repository.

### VITON-HD
You can download VITON-HD dataset from [VITON-HD](https://github.com/shadow2496/VITON-HD).
Our preprocessed supplementary data can be downloaded from [here]().

After preprocessing the SMPL map and head segmented image, the dataset directory should be organized as follows.

```
train
|-- image
|-- cloth
|-- image-smpl
|-- head
|-- ...

test
|-- image
|-- cloth
|-- image-smpl
|-- head
|-- ...

```

### DeepFashion-Multimodal

You can download the preprocessed DeepFashion-Multimodal dataset from [DeepFashion-MultiModal-Parts2Whole](https://huggingface.co/datasets/huanngzh/DeepFashion-MultiModal-Parts2Whole).
Our preprocessed supplementary data can be downloaded from [here](https://huggingface.co/datasets/liujx233/OneModelForAll_Preprocessed_Tryon_Data).




```
DeepFashion-MultiModal-Parts2Whole
|-- images
|-- images-smpl
|-- images-head
|-- cloth
|-- train_set.jsonl
|-- test_set.jsonl
|-- ...
```




## Inference

Inference is provided through the unified entry script [`inference.py`](inference.py). You can choose the dataset with `--dataset {vitonhd,deepfashion}` and the generation mode with `--task_type {tryon,tryoff}`. The main required arguments are the pretrained checkpoint path, dataset root, output directory, and image resolution.

```bash
# VITON-HD try-on
accelerate launch inference.py \
  --dataset vitonhd \
  --pretrained_model_name_or_path liujx233/OneModelForAll \
  --data_dir dataset/ \
  --output_dir result_vitonhd_tryon \
  --width 768 \
  --height 1024 \
  --num_inference_steps 30 \
  --test_batch_size 2 \
  --guidance_scale 2.0 \
  --task_type tryon
```

For convenience, example commands for `VITON-HD` / `DeepFashion` and `tryon` / `tryoff` are also provided in [`inference.sh`](inference.sh).

## Train

Training is provided through [`train.py`](train.py), which performs mixed training on both `VITON-HD` and `DeepFashion-MultiModal` in a unified setting.

```bash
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
```

For convenience, the same launch command is also provided in [`train.sh`](train.sh).


## Acknowledgements

Thanks [4D-Humans](https://github.com/shubham-goel/4D-Humans) for human body / SMPL estimation.

Thanks [VITON-HD](https://github.com/shadow2496/VITON-HD) for providing the dataset.

Thanks [DeepFashion-MultiModal](https://github.com/yumingj/DeepFashion-MultiModal) and [Parts2Whole](https://github.com/huanngzh/Parts2Whole) for providing and processing the DeepFashion-Multimodal dataset used in this project.
