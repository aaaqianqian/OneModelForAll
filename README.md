<div align="center">
<h1>One Model For All : Unified Try-On and Try-Off in Any Pose via LLM-Inspired Bidirectional Tweedie Diffusion</h1>

<a href='https://onemodelforall.github.io/'><img src='https://img.shields.io/badge/Project-Page-green'></a>
<a href='https://arxiv.org/abs/2508.04559'><img src='https://img.shields.io/badge/Paper-Arxiv-red'></a>
<a href=''><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue'></a>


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

conda env create -f environment.yaml
conda activate omfa
```

## Data preparation

### VITON-HD
You can download VITON-HD dataset from [VITON-HD](https://github.com/shadow2496/VITON-HD).

Structure of the Dataset directory should be as follows.

```

train
|-- image
|-- image-densepose
|-- agnostic-mask
|-- cloth
|-- image-smpl
|-- head

test
|-- image
|-- image-densepose
|-- agnostic-mask
|-- cloth
|-- image-smpl
|-- head

```

### DeepFashion-Multimodal


## Inference

## Train


## Acknowledgements


## Citation
```
@misc{liu2026modelallunifiedtryon,
      title={One Model for All: Unified Try-On and Try-Off in Any Pose via LLM-Inspired Bidirectional Tweedie Diffusion}, 
      author={Jinxi Liu and Zijian He and Guangrun Wang and Guanbin Li and Liang Lin},
      year={2026},
      eprint={2508.04559},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.04559}, 
}
```