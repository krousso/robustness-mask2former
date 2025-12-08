#!/usr/bin/env python
"""
eval_cityscapes_blocked_view.py

Evaluate Mask2Former robustness to a partially blocked camera view by
applying a random black rectangular occlusion online during evaluation.
"""

import argparse
import random
import cv2
import torch

from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.data import detection_utils as utils
from detectron2.evaluation import (
    CityscapesSemSegEvaluator,
    inference_on_dataset,
)
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config

from mask2former import add_maskformer2_config  # from Mask2Former repo


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Mask2Former on Cityscapes with random block occlusion"
    )
    parser.add_argument(
        "--config-file",
        required=True,
        help="Path to Mask2Former config (e.g. maskformer2_R101_bs16_90k.yaml)",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Path to model weights (e.g. model_final_257ce8.pkl)",
    )
    parser.add_argument(
        "--min-frac",
        type=float,
        default=0.2,
        help="Minimum fraction of image width/height for the occluding block",
    )
    parser.add_argument(
        "--max-frac",
        type=float,
        default=0.5,
        help="Maximum fraction of image width/height for the occluding block",
    )
    return parser.parse_args()


def make_block_occlusion_mapper(min_frac: float, max_frac: float):
    """
    Returns a mapper that:
      - reads the image
      - applies a random rectangular black block (occlusion)
      - attaches 'image' and 'sem_seg' tensors to the dict
    """

    def mapper(dataset_dict):
        dataset_dict = dataset_dict.copy()

        # Load image in BGR format
        image = utils.read_image(dataset_dict["file_name"], format="BGR")
        h, w = image.shape[:2]

        # Sample block size as a fraction of image size
        frac_w = random.uniform(min_frac, max_frac)
        frac_h = random.uniform(min_frac, max_frac)

        block_w = max(1, min(int(frac_w * w), w))
        block_h = max(1, min(int(frac_h * h), h))

        # Random top-left corner so block fits inside the image
        x0 = random.randint(0, w - block_w)
        y0 = random.randint(0, h - block_h)

        # Apply occlusion (set block region to black)
        img_blocked = image.copy()
        img_blocked[y0:y0 + block_h, x0:x0 + block_w, :] = 0

        # Convert to CHW float32 tensor
        tensor_img = torch.as_tensor(
            img_blocked.transpose(2, 0, 1).astype("float32")
        )
        dataset_dict["image"] = tensor_img

        # Load semantic labels (unchanged)
        if "sem_seg_file_name" in dataset_dict:
            sem_seg = utils.read_image(
                dataset_dict["sem_seg_file_name"], "L"
            )
            dataset_dict["sem_seg"] = torch.as_tensor(
                sem_seg.astype("long")
            )

        return dataset_dict

    return mapper


def main():
    args = parse_args()

    # Build config
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.DEVICE = "cuda"  
    cfg.freeze()

    # Build model & load weights
    model = build_model(cfg)
    checkpointer = DetectionCheckpointer(model)
    checkpointer.load(cfg.MODEL.WEIGHTS)
    model.eval()

    # Build test loader with online random occlusion 
    dataset_name = "cityscapes_fine_sem_seg_val"
    mapper = make_block_occlusion_mapper(args.min_frac, args.max_frac)
    data_loader = build_detection_test_loader(
        cfg, dataset_name, mapper=mapper
    )

    # Evaluator 
    evaluator = CityscapesSemSegEvaluator(dataset_name)

    print(
        f"Running blocked-view eval: "
        f"min_frac={args.min_frac}, max_frac={args.max_frac}"
    )
    results = inference_on_dataset(model, data_loader, evaluator)
    print("Blocked-view evaluation results:", results)


if __name__ == "__main__":
    main()
