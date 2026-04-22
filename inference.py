# coding=utf-8
from typing import Literal, Tuple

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
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTextModelWithProjection,
)

from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
from src.unet_hacked_tryon import UNet2DConditionModel


logger = get_logger(__name__, log_level="INFO")

NEGATIVE_PROMPT = "monochrome, lowres, bad anatomy, worst quality, low quality"


def parse_args():
    parser = argparse.ArgumentParser(description="Unified inference script for VITON-HD and DeepFashion.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="liujx233/OneModelForAll",
        required=False,
    )
    parser.add_argument("--dataset", type=str, default="vitonhd", choices=["vitonhd", "deepfashion"])
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="result")
    parser.add_argument("--unpaired", action="store_true")
    parser.add_argument("--data_dir", type=str, default="dataset/")
    parser.add_argument("--test_json", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_batch_size", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--task_type", type=str, default="tryon", choices=["tryon", "tryoff"])
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention",
        action="store_true",
        help="Whether or not to use xformers.",
    )
    return parser.parse_args()


def pil_to_tensor(images):
    images = np.array(images).astype(np.float32) / 255.0
    images = torch.from_numpy(images.transpose(2, 0, 1))
    return images


class VitonHDDataset(data.Dataset):
    def __init__(
        self,
        dataroot_path: str,
        phase: Literal["train", "test"],
        order: Literal["paired", "unpaired"] = "paired",
        size: Tuple[int, int] = (512, 384),
    ):
        super().__init__()
        self.dataroot = os.path.join(dataroot_path, "VITON-HD")
        self.phase = phase
        self.height = size[0]
        self.width = size[1]

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        with open(os.path.join(self.dataroot, phase, f"vitonhd_{phase}_tagged.json"), "r") as file1:
            data1 = json.load(file1)

        annotation_list = ["sleeveLength", "neckLine", "item"]
        self.annotation_pair = {}
        for _, value in data1.items():
            for elem in value:
                annotation_str = ""
                for template in annotation_list:
                    for tag in elem["tag_info"]:
                        if tag["tag_name"] == template and tag["tag_category"] is not None:
                            annotation_str += tag["tag_category"]
                            annotation_str += " "
                self.annotation_pair[elem["file_name"]] = annotation_str.strip()

        self.im_names = []
        self.c_names = []
        filename = os.path.join(self.dataroot, f"{phase}_pairs.txt")
        with open(filename, "r") as file1:
            for line in file1.readlines():
                if phase == "train":
                    im_name, _ = line.strip().split()
                    c_name = im_name
                elif order == "paired":
                    im_name, _ = line.strip().split()
                    c_name = im_name
                else:
                    im_name, c_name = line.strip().split()

                self.im_names.append(im_name)
                self.c_names.append(c_name)

    def __getitem__(self, index):
        c_name = self.c_names[index]
        im_name = self.im_names[index]
        cloth_annotation = self.annotation_pair.get(c_name, "shirts")

        cloth = Image.open(os.path.join(self.dataroot, self.phase, "cloth", c_name)).resize((self.width, self.height))
        cloth_bg = Image.fromarray(np.full(np.array(cloth).shape, 246, dtype=np.uint8))
        head = Image.open(os.path.join(self.dataroot, self.phase, "head", im_name)).resize((self.width, self.height))
        image = Image.open(os.path.join(self.dataroot, self.phase, "image", im_name)).resize((self.width, self.height))

        smpl_name = im_name.replace(".jpg", ".png")
        smpl_map = Image.open(os.path.join(self.dataroot, self.phase, "image-smpl", smpl_name)).resize((self.width, self.height))

        return {
            "c_name": c_name,
            "im_name": im_name,
            "image": self.transform(image),
            "cloth_pure": self.transform(cloth),
            "caption": "model is wearing " + cloth_annotation,
            "annotation": cloth_annotation,
            "caption_smpl": "a rendering map from the 3D parametric SMPL human model",
            "pose_img": self.transform(smpl_map),
            "head": self.transform(head),
            "cloth_bg": self.transform(cloth_bg),
        }

    def __len__(self):
        return len(self.im_names)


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

        with open(test_json, "r") as file1:
            self.data = [json.loads(line) for line in file1 if line.strip()]

    def __getitem__(self, index):
        sample = self.data[index]
        cloth_annotation = ""
        c_name = None
        head = None
        cloth = None

        for key, value in sample["appearance"].items():
            if key == "upper body clothes":
                c_name = value.split("/")[-1]
                cloth = Image.open(os.path.join(self.dataroot, "cloth", c_name)).resize((self.width, self.height))
            elif key == "hair or headwear":
                head_name = value.split("/")[-1].replace("_rgb.jpg", ".png")
                head = Image.open(os.path.join(self.dataroot, "images-head", head_name)).resize((self.width, self.height))

        if c_name is None or cloth is None:
            raise ValueError(f"Missing upper body clothes entry for sample: {sample}")
        if head is None:
            raise ValueError(f"Missing hair or headwear entry for sample: {sample}")

        cloth_bg = Image.fromarray(np.full(np.array(cloth).shape, 255, dtype=np.uint8))
        im_name = sample["target_id"] + ".jpg"
        ref_name = sample["reference_id"]
        image = Image.open(os.path.join(self.dataroot, "images", im_name)).resize((self.width, self.height))
        smpl_map = Image.open(
            os.path.join(self.dataroot, "images-smpl", sample["target_id"] + ".png")
        ).resize((self.width, self.height))

        return {
            "c_name": c_name,
            "ref_name": ref_name,
            "im_name": im_name,
            "image": self.transform(image),
            "cloth_pure": self.transform(cloth),
            "caption": "model is wearing " + cloth_annotation,
            "annotation": cloth_annotation,
            "caption_smpl": "a rendering map from the 3D parametric SMPL human model",
            "pose_img": self.transform(smpl_map),
            "head": self.transform(head),
            "cloth_bg": self.transform(cloth_bg),
        }

    def __len__(self):
        return len(self.data)


def build_dataset(args):
    if args.dataset == "vitonhd":
        return VitonHDDataset(
            dataroot_path=args.data_dir,
            phase="test",
            order="unpaired" if args.unpaired else "paired",
            size=(args.height, args.width),
        )

    if not args.test_json:
        raise ValueError("--test_json is required when --dataset deepfashion")

    return DeepFashionDataset(
        dataroot_path=args.data_dir,
        phase="test",
        test_json=args.test_json,
        size=(args.height, args.width),
    )


def load_components(args):
    component_root = args.dataset

    tokenizer_one = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/tokenizer",
        revision=None,
        use_fast=False,
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/tokenizer_2",
        revision=None,
        use_fast=False,
    )
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/scheduler",
    )
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/unet",
        torch_dtype=torch.float16,
    )
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/vae",
        torch_dtype=torch.float16,
    )
    text_encoder_one = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/text_encoder",
        torch_dtype=torch.float16,
    )
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder=f"{component_root}/text_encoder_2",
        torch_dtype=torch.float16,
    )

    return tokenizer_one, tokenizer_two, noise_scheduler, unet, vae, text_encoder_one, text_encoder_two


def maybe_enable_xformers(args, unet):
    if not args.enable_xformers_memory_efficient_attention:
        return

    if not is_xformers_available():
        raise ValueError("xformers is not available. Make sure it is installed correctly")

    import xformers

    xformers_version = version.parse(xformers.__version__)
    if xformers_version == version.parse("0.0.16"):
        logger.warning(
            "xFormers 0.0.16 cannot be used for training in some GPUs. "
            "If you observe problems during training, please update xFormers to at least 0.0.17."
        )
    unet.enable_xformers_memory_efficient_attention()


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
    (
        tokenizer_one,
        tokenizer_two,
        noise_scheduler,
        unet,
        vae,
        text_encoder_one,
        text_encoder_two,
    ) = load_components(args)

    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)

    vae.to(accelerator.device, weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)
    unet.eval()

    maybe_enable_xformers(args, unet)

    test_dataset = build_dataset(args)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=4,
        shuffle=False,
    )

    # The published weights are stored as per-dataset component folders rather than a full
    # diffusers pipeline repo, so there is no top-level model_index.json to load from.
    pipe = TryonPipeline(
        unet=unet,
        vae=vae,
        feature_extractor=CLIPImageProcessor(),
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        scheduler=noise_scheduler,
    ).to(accelerator.device)

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for idx, sample in enumerate(test_dataloader):
                logger.info(f"Running batch {idx}")

                prompt = sample["caption"]
                num_prompts = sample["cloth_pure"].shape[0]
                if not isinstance(prompt, list):
                    prompt = [prompt] * num_prompts
                negative_prompt = [NEGATIVE_PROMPT] * num_prompts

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
                    save_name = f"{sample['im_name'][i].replace('.jpg', '')}_{sample['c_name'][i]}"
                    torchvision.utils.save_image(result, os.path.join(args.output_dir, save_name))
                    torchvision.utils.save_image(x_sample, os.path.join(args.output_dir, "sample", save_name))


if __name__ == "__main__":
    main()
