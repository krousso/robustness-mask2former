import argparse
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

from mask2former import add_maskformer2_config
from detectron2.projects.deeplab import add_deeplab_config
from mask2former import add_maskformer2_config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Mask2Former on Cityscapes with Gaussian blur"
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
        "--sigma",
        type=float,
        default=3.0,
        help="Gaussian blur sigma (standard deviation)",
    )
    parser.add_argument(
        "--kernel",
        type=int,
        default=0,
        help="Odd kernel size; 0 lets OpenCV choose based on sigma",
         )
    return parser.parse_args()


def make_gaussian_blur_mapper(sigma: float, kernel: int):
    """
    Returns a mapper that:
      - reads the image
      - applies Gaussian blur
      - attaches 'image' and 'sem_seg' tensors to the dict
    """
    def mapper(dataset_dict):
        dataset_dict = dataset_dict.copy()

        # Load image in BGR (the format Detectron2/Mask2Former expects)
        image = utils.read_image(dataset_dict["file_name"], format="BGR")

        # Decide kernel size
        if kernel > 0:
            ksize = (kernel, kernel)
        else:
            # Let OpenCV infer from sigma (ksize=(0,0))
            ksize = (0, 0)

        # Apply Gaussian blur
        image = cv2.GaussianBlur(image, ksize, sigmaX=sigma)

        # Convert to CHW float32 tensor
        image = torch.as_tensor(
            image.transpose(2, 0, 1).astype("float32")
        )
        dataset_dict["image"] = image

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
    cfg.MODEL.DEVICE = "cuda"  # or "cpu" if needed
    cfg.freeze()

    # Build model & load weights
    model = build_model(cfg)
    checkpointer = DetectionCheckpointer(model)
    checkpointer.load(cfg.MODEL.WEIGHTS)
    model.eval()

    # Build blurred test loader
    dataset_name = "cityscapes_fine_sem_seg_val"
    mapper = make_gaussian_blur_mapper(args.sigma, args.kernel)
    data_loader = build_detection_test_loader(
        cfg, dataset_name, mapper=mapper
    )

    # Evaluator
    evaluator = CityscapesSemSegEvaluator(dataset_name)

    print(f"Running Gaussian blur eval: sigma={args.sigma}, kernel={args.kernel>
    results = inference_on_dataset(model, data_loader, evaluator)
    print("Blurred evaluation results:", results)


if __name__ == "__main__":
    main()