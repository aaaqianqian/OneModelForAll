from pathlib import Path
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm


FOURDHUMANS_DIR = Path(__file__).resolve().parent / "4D-Humans"
if not FOURDHUMANS_DIR.exists():
    raise FileNotFoundError(
        "4D-Humans is not found. Please clone it with:\n"
        "git clone https://github.com/shubham-goel/4D-Humans.git preprocess/4D-Humans"
    )
sys.path.insert(0, str(FOURDHUMANS_DIR))

from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import DEFAULT_CHECKPOINT, download_models, load_hmr2
from hmr2.utils import recursive_to
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.utils.renderer import Renderer, cam_crop_to_full


LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)


def select_single_person(boxes, scores, image_shape, strategy="largest"):
    if len(boxes) == 0:
        return None

    if strategy == "highest_score":
        return int(np.argmax(scores))

    if strategy == "center":
        centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
        height, width = image_shape[:2]
        image_center = np.array([[width / 2.0, height / 2.0]], dtype=np.float32)
        distances = np.linalg.norm(centers - image_center, axis=1)
        return int(np.argmin(distances))

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return int(np.argmax(areas))


def build_detector(args):
    from hmr2.utils.utils_detectron2 import DefaultPredictor_Lazy

    if args.detector == "vitdet":
        from detectron2.config import LazyConfig
        import hmr2

        cfg_path = Path(hmr2.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = args.detector_checkpoint
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = args.det_score_thresh
        return DefaultPredictor_Lazy(detectron2_cfg)

    from detectron2 import model_zoo

    detectron2_cfg = model_zoo.get_config(
        "new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py",
        trained=True,
    )
    detectron2_cfg.model.roi_heads.box_predictor.test_score_thresh = args.det_score_thresh
    detectron2_cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
    return DefaultPredictor_Lazy(detectron2_cfg)


def render_result_on_image(renderer, img_cv2, result):
    misc_args = dict(
        mesh_base_color=LIGHT_BLUE,
        scene_bg_color=(1, 1, 1),
        focal_length=result["focal_length"],
    )
    render_res = tuple(result["img_size"].astype(np.int32))
    cam_view = renderer.render_rgba_multiple(
        [result["pred_vertices"]],
        cam_t=[result["pred_cam_t_full"]],
        render_res=render_res,
        **misc_args,
    )

    input_img = img_cv2.astype(np.float32)[:, :, ::-1] / 255.0
    input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)
    input_img_overlay = input_img[:, :, :3] * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]
    return 255 * input_img_overlay[:, :, ::-1]


def run_hmr2_on_image(img_path, model, model_cfg, detector, device, args):
    img_cv2 = cv2.imread(str(img_path))
    if img_cv2 is None:
        print(f"Skipping unreadable image: {img_path}")
        return None, None

    det_out = detector(img_cv2)
    det_instances = det_out["instances"]
    valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > args.det_score_thresh)
    boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
    scores = det_instances.scores[valid_idx].cpu().numpy()
    selected_idx = select_single_person(boxes, scores, img_cv2.shape, args.person_select)

    if selected_idx is None:
        print(f"No person detected: {img_path}")
        return img_cv2, None

    selected_box = boxes[selected_idx : selected_idx + 1]
    selected_score = scores[selected_idx]
    dataset = ViTDetDataset(model_cfg, img_cv2, selected_box)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        pred_cam = out["pred_cam"]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        pred_cam_t_full = cam_crop_to_full(
            pred_cam,
            box_center,
            box_size,
            img_size,
            scaled_focal_length,
        ).detach().cpu().numpy()

        return img_cv2, {
            "image_path": str(img_path),
            "bbox": selected_box[0],
            "detection_score": selected_score,
            "pred_cam": pred_cam[0].detach().cpu().numpy(),
            "pred_cam_t": out["pred_cam_t"][0].detach().cpu().numpy(),
            "pred_cam_t_full": pred_cam_t_full[0],
            "pred_vertices": out["pred_vertices"][0].detach().cpu().numpy(),
            "pred_smpl_params": {
                key: value[0].detach().cpu().numpy()
                for key, value in out["pred_smpl_params"].items()
            },
            "focal_length": float(scaled_focal_length.detach().cpu()),
            "img_size": img_size[0].detach().cpu().numpy(),
        }

    return img_cv2, None


def save_result(img_cv2, result, renderer, image_out_path, args):
    image_out_path = Path(image_out_path)
    image_out_path.parent.mkdir(parents=True, exist_ok=True)

    rendered = render_result_on_image(renderer, img_cv2, result)
    cv2.imwrite(str(image_out_path), rendered)

    if args.save_mesh:
        tmesh = renderer.vertices_to_trimesh(
            result["pred_vertices"],
            result["pred_cam_t_full"].copy(),
            LIGHT_BLUE,
        )
        tmesh.export(image_out_path.with_suffix(".obj"))

    if args.save_npz:
        np.savez_compressed(image_out_path.with_suffix(".npz"), **result)


def collect_image_paths(img_folder, file_types):
    return sorted({img for pattern in file_types for img in Path(img_folder).glob(pattern)})


def parse_args():
    parser = argparse.ArgumentParser(description="Single-person 4DHumans preprocessing")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to pretrained HMR2 checkpoint")
    parser.add_argument("--img_path", type=str, default=None, help="Path to a single input image")
    parser.add_argument("--img_folder", type=str, default=None, help="Folder with input images")
    parser.add_argument("--out_path", type=str, default=None, help="Output PNG path for single-image mode")
    parser.add_argument("--out_folder", type=str, default="preprocess/outputs", help="Output folder for folder mode")
    parser.add_argument("--save_mesh", action="store_true", default=False, help="Save selected-person mesh")
    parser.add_argument("--save_npz", action="store_true", default=True, help="Save selected-person SMPL/HMR outputs")
    parser.add_argument("--no_save_npz", dest="save_npz", action="store_false", help="Do not save selected-person SMPL/HMR outputs")
    parser.add_argument("--detector", type=str, default="vitdet", choices=["vitdet", "regnety"], help="Human detector")
    parser.add_argument(
        "--detector_checkpoint",
        type=str,
        default="https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl",
        help="Detectron2 checkpoint path or URL for vitdet",
    )
    parser.add_argument("--det_score_thresh", type=float, default=0.5, help="Person detection score threshold")
    parser.add_argument(
        "--person_select",
        type=str,
        default="largest",
        choices=["largest", "highest_score", "center"],
        help="Rule used when multiple people are detected",
    )
    parser.add_argument("--file_type", nargs="+", default=["*.jpg", "*.jpeg", "*.png"], help="Image filename patterns")
    args = parser.parse_args()

    if args.img_path is None and args.img_folder is None:
        parser.error("Please provide either --img_path for one image or --img_folder for a folder.")
    if args.img_path is not None and args.img_folder is not None:
        parser.error("Please provide only one of --img_path or --img_folder.")
    if args.img_path is not None and args.out_path is None:
        parser.error("Please provide --out_path for single-image mode.")

    return args


def main():
    args = parse_args()

    download_models(CACHE_DIR_4DHUMANS)
    model, model_cfg = load_hmr2(args.checkpoint)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model.eval()

    detector = build_detector(args)
    renderer = Renderer(model_cfg, faces=model.smpl.faces)

    if args.img_path is not None:
        img_paths = [Path(args.img_path)]
    else:
        img_paths = collect_image_paths(args.img_folder, args.file_type)
        os.makedirs(args.out_folder, exist_ok=True)

    e2e_ms_list = []
    for img_path in tqdm(img_paths, desc="Processing images"):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        img_cv2, result = run_hmr2_on_image(img_path, model, model_cfg, detector, device, args)
        if result is None:
            continue

        if args.img_path is not None:
            image_out_path = Path(args.out_path)
        else:
            image_out_path = Path(args.out_folder) / f"{Path(img_path).stem}.png"
        save_result(img_cv2, result, renderer, image_out_path, args)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_ms_list.append((time.perf_counter() - start) * 1000.0)

    if len(e2e_ms_list) > 0:
        arr = np.array(e2e_ms_list, dtype=np.float64)
        print(f"\nProcessed {len(arr)} images")
        print(f"E2E mean: {arr.mean():.2f} ms/img")


if __name__ == "__main__":
    main()
