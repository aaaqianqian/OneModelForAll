# coding=utf-8
from typing import List, Literal, Tuple

import argparse
import json
import os

import diffusers
import numpy as np
import torch
import torch.utils.data as data
import torchvision
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from packaging import version
from PIL import Image
from torchvision import transforms

from diffusers import AutoencoderKL, DDPMScheduler
from diffusers.utils.import_utils import is_xformers_available
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection

from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
from src.unet_hacked_tryon import UNet2DConditionModel


logger = get_logger(__name__, log_level="INFO")


def parse_args():
    parser = argparse.ArgumentParser(description="DeepFashion inference script.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="/home/ljx/0925-data3/liujx/0730/CFG-VTON/ckpt/stable-diffusion-xl-1.0-inpainting-0.1", required=False)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="result_df")
    parser.add_argument("--data_dir", type=str, default="/home/omnious/workspace/yisol/Dataset/zalando")
    parser.add_argument("--test_json", type=str, default="data/test_woman_set.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_batch_size", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--task_type", type=str, default="tryon", choices=["tryon", "tryoff"])
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers.")
    return parser.parse_args()


def pil_to_tensor(images):
    images = np.array(images).astype(np.float32) / 255.0
    images = torch.from_numpy(images.transpose(2, 0, 1))
    return images


class DeepFashionDataset(data.Dataset):
    def __init__(
        self,
        dataroot_path: str,
        phase: Literal["train", "test"],
        test_json: str,
        size: Tuple[int, int] = (1024, 768),
    ):
        super().__init__()
        self.dataroot = os.path.join(dataroot_path, "DeepFashion-MultiModal-Parts2Whole")
        self.phase = phase
        self.height = size[0]
        self.width = size[1]

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        with open(test_json, "r") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __getitem__(self, index):
        sample = self.data[index]
        cloth_annotation = ""
        c_name = None
        head = None

        for key, value in sample["appearance"].items():
            if key == "upper body clothes":
                c_name = value.split("/")[-1]
                cloth = Image.open(os.path.join(self.dataroot, "cloth", c_name)).resize((self.width, self.height))
            elif key == "hair or headwear":
                head_name = value.split("/")[-1].replace("_rgb.jpg", ".png")
                head = Image.open(os.path.join(self.dataroot, "images-head", head_name)).resize((self.width, self.height))

        if c_name is None:
            raise ValueError(f"Missing upper body clothes entry for sample: {sample}")
        if head is None:
            raise ValueError(f"Missing hair or headwear entry for sample: {sample}")

        cloth_bg = np.full(np.array(cloth).shape, 255, dtype=np.uint8)
        cloth_bg = Image.fromarray(cloth_bg)

        im_name = sample["target_id"] + ".jpg"
        ref_name = sample["reference_id"]
        image = Image.open(os.path.join(self.dataroot, "images", im_name)).resize((self.width, self.height))
        smpl_map = Image.open(os.path.join(self.dataroot, "images-smpl", sample["target_id"] + ".png")).resize((self.width, self.height))

        return {
            "c_name": c_name,
            "ref_name": ref_name,
            "im_name": im_name,
            "image": self.transform(image),
            "cloth_pure": self.transform(cloth),
            "caption": "model is wearing " + cloth_annotation,
            "caption_smpl": "a rendering map from the 3D parametric SMPL human model",
            "annotation": cloth_annotation,
            "pose_img": self.transform(smpl_map),
            "head": self.transform(head),
            "cloth_bg": self.transform(cloth_bg),
        }

    def __len__(self):
        return len(self.data)


def main():
    args = parse_args()
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)

    weight_dtype = torch.float16

    tokenizer_one = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=None,
        use_fast=False,
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer_2",
        revision=None,
        use_fast=False,
    )

    noise_scheduler = DDPMScheduler.from_pretrained("/home/ljx/0925-data3/liujx/IDM-VTON/result_ckpt_large5/checkpoint-45000step/scheduler")
    unet = UNet2DConditionModel.from_pretrained("/home/ljx/0925-data3/liujx/IDM-VTON/result_ckpt_large_df/checkpoint-120000step/unet")
    vae = AutoencoderKL.from_pretrained("/home/ljx/0925-data3/liujx/IDM-VTON/result_ckpt_large5/checkpoint-45000step/vae")
    text_encoder_one = CLIPTextModel.from_pretrained("/home/ljx/0925-data3/liujx/IDM-VTON/result_ckpt_large5/checkpoint-45000step/text_encoder")
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained("/home/ljx/0925-data3/liujx/IDM-VTON/result_ckpt_large5/checkpoint-45000step/text_encoder_2")

    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)

    vae.to(accelerator.device, weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)
    unet.eval()

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    test_dataset = DeepFashionDataset(
        dataroot_path=args.data_dir,
        phase="test",
        test_json=args.test_json,
        size=(args.height, args.width),
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=4,
        shuffle=False,
    )

    pipe = TryonPipeline.from_pretrained(
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        unet=unet,
        vae=vae,
        feature_extractor=CLIPImageProcessor(),
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        scheduler=noise_scheduler,
        torch_dtype=torch.float16,
    ).to(accelerator.device)

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for idx, sample in enumerate(test_dataloader):
                print(idx)

                prompt = sample["caption"]
                num_prompts = sample["cloth_pure"].shape[0]
                negative_prompt = "monochrome, lowres, bad anatomy, worst quality, low quality"

                if not isinstance(prompt, list):
                    prompt = [prompt] * num_prompts
                if not isinstance(negative_prompt, list):
                    negative_prompt = [negative_prompt] * num_prompts

                with torch.inference_mode():
                    (
                        prompt_embeds,
                        negative_prompt_embeds,
                        pooled_prompt_embeds,
                        negative_pooled_prompt_embeds,
                    ) = pipe.encode_prompt(
                        prompt,
                        num_images_per_prompt=1,
                        do_classifier_free_guidance=True,
                        negative_prompt=negative_prompt,
                    )

                    generator = torch.Generator(pipe.device).manual_seed(args.seed) if args.seed is not None else None
                    images = pipe(
                        prompt_embeds=prompt_embeds,
                        negative_prompt_embeds=negative_prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                        num_inference_steps=args.num_inference_steps,
                        generator=generator,
                        strength=1.0,
                        pose_img=sample["pose_img"].to(accelerator.device),
                        head=sample["head"].to(accelerator.device),
                        cloth=sample["cloth_pure"].to(accelerator.device),
                        image=sample["image"].to(accelerator.device),
                        cloth_bg=sample["cloth_bg"].to(accelerator.device),
                        height=args.height,
                        width=args.width,
                        guidance_scale=args.guidance_scale,
                        task_type=args.task_type,
                    )[0]

                cloth = sample["cloth_pure"].to(accelerator.device) * 0.5 + 0.5
                pose_img = ((sample["pose_img"] + 1.0) / 2.0).to(accelerator.device)
                ori_image = ((sample["image"] + 1.0) / 2.0).to(accelerator.device)
                head = ((sample["head"] + 1.0) / 2.0).to(accelerator.device)

                for i in range(len(images)):
                    x_sample = pil_to_tensor(images[i]).to(accelerator.device)
                    result = torch.cat((ori_image[i], head[i], cloth[i], pose_img[i], x_sample), dim=2)
                    base_name = sample["im_name"][i].replace(".jpg", "")
                    save_name = f"{base_name}_{sample['c_name'][i]}"
                    torchvision.utils.save_image(result, os.path.join(args.output_dir, save_name))
                    torchvision.utils.save_image(x_sample, os.path.join(args.output_dir, "sample", save_name))


if __name__ == "__main__":
    main()
