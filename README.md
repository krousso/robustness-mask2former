# robustness-mask2former

Robustness Evaluation for Mask2Former on Cityscapes

This document describes how to run test-time robustness experiments for Mask2Former on the Cityscapes semantic segmentation task, focusing on:
    -Gaussian blur (simulated degraded optics / motion blur)
    -Random occlusion / cropping (simulated partially blocked camera view)

All experiments use the pretrained Cityscapes semantic segmentation R101 model from the Mask2Former model zoo.

0. Requirements

OS: Linux, macOS, or WSL
(Native Windows is not supported for running the model.)

GPU with CUDA support (recommended)

Python 3.x

Conda (recommended) or virtualenv



1. Set up Mask2Former (environment + repo)

Follow the official Mask2Former GitHub instructions to set up the project.

Basic outline:

Clone the repo:

git clone https://github.com/facebookresearch/Mask2Former.git

cd Mask2Former

Create and activate a virtual environment (example with conda):

conda create -n mask2former python=3.10
conda activate mask2former

Install Mask2Former dependencies as described in the official README
(PyTorch, timm, etc.).

Refer to the official Mask2Former repository for detailed and up-to-date setup steps.

2. Download and set up Cityscapes

Register and download the Cityscapes dataset from:
https://www.cityscapes-dataset.com

Place the dataset inside your Mask2Former repo (or an appropriate data folder), e.g.:

/path/to/Mask2Former/
└── datasets/
└── cityscapes/
├── leftImg8bit/
└── gtFine/

Make sure Cityscapes is registered as expected by Detectron2 / Mask2Former.
The robustness scripts assume the semantic validation dataset name:

cityscapes_fine_sem_seg_val

3. Install and set up Detectron2

Inside your activated mask2former environment:

python -m pip install "git+https://github.com/facebookresearch/detectron2.git"


Check that Detectron2 imports successfully:

python -c "import detectron2; print('detectron2 OK')"


(Use the versions recommended by the Mask2Former README.)

4. CUDA and OS notes

Make sure your PyTorch build matches your CUDA version. For example:

python -c "import torch; print(torch.version, torch.cuda.is_available())"

Run everything on:

Linux

macOS

WSL (Ubuntu or similar)

Native Windows is not supported for training/evaluation.

5. Add robustness scripts to Mask2Former

In the root of your Mask2Former repo, add the following files (from this robustness GitHub "robustness-mask2ormer"):

eval_cityscapes_gaussian_blur.py
Evaluates Mask2Former with online Gaussian blur applied to the Cityscapes validation images.

eval_cityscapes_cropping.py
Evaluates Mask2Former with online random block occlusion applied to the validation images (simulating a partially blocked camera).

Place them alongside train_net.py, e.g.:

/path/to/Mask2Former/  
  ├── train_net.py  
  ├── eval_cityscapes_gaussian_blur.py  
  ├── eval_cityscapes_cropping.py  
  └── ...


Both scripts:

Load the Mask2Former config

Build the model and load pretrained weights

Build a custom test data loader with an online augmentation mapper

Run CityscapesSemSegEvaluator on the corrupted images

6. Download pretrained Cityscapes semantic R101 model

From the Mask2Former Cityscapes semantic segmentation model zoo:

Config:
configs/cityscapes/semantic-segmentation/maskformer2_R101_bs16_90k.yaml

Weights:
model_final_257ce8.pkl

Example (inside Mask2Former):

mkdir -p pretrained  
cd pretrained  

wget https://dl.fbaipublicfiles.com/maskformer/mask2former/cityscapes/semantic/maskformer2_R101_bs16_90k/model_final_257ce8.pkl  

cd ..

7. Example commands

Assume:

You are in: /path/to/Mask2Former

Your conda env is active: conda activate mask2former

Weights are at: pretrained/model_final_257ce8.pkl

7.1 Baseline evaluation (clean Cityscapes)

Evaluate the pretrained model on the clean Cityscapes validation set:

python train_net.py \
  --config-file configs/cityscapes/semantic-segmentation/maskformer2_R101_bs16_90k.yaml \
  --eval-only \
  MODEL.WEIGHTS pretrained/model_final_257ce8.pkl


This produces baseline metrics (IoU, iIoU, IoU_sup, iIoU_sup) for the semantic segmentation task.

7.2 Gaussian blur robustness (online corruption)

Evaluate robustness to Gaussian blur applied online during inference:

python eval_cityscapes_gaussian_blur.py \
  --config-file configs/cityscapes/semantic-segmentation/maskformer2_R101_bs16_90k.yaml \
  --weights pretrained/model_final_257ce8.pkl \
  --sigma 3.0 \
  --kernel 0


Arguments:

--sigma: standard deviation of the Gaussian blur
(e.g. 1.0, 2.0, 3.0, 5.0, 7.0)

--kernel: odd kernel size; 0 lets OpenCV choose based on sigma

To sweep multiple blur levels, run the script with different --sigma values and log the resulting IoU metrics.

7.3 Cropping / blocked-view robustness (online occlusion)

Evaluate robustness to a partially blocked camera view using a random black rectangular occlusion:

python eval_cityscapes_cropping.py \
  --config-file configs/cityscapes/semantic-segmentation/maskformer2_R101_bs16_90k.yaml \
  --weights pretrained/model_final_257ce8.pkl \
  --min-frac 0.20 \
  --max-frac 0.50


Arguments:

--min-frac: minimum fraction of image width/height for the occluding block

--max-frac: maximum fraction of image width/height for the occluding block

Example 5-level severity sweep:

Level 1 – small occlusion
--min-frac 0.10 --max-frac 0.20

Level 2 – mild occlusion
--min-frac 0.20 --max-frac 0.30

Level 3 – moderate occlusion
--min-frac 0.30 --max-frac 0.40

Level 4 – large occlusion
--min-frac 0.40 --max-frac 0.50

Level 5 – extreme occlusion
--min-frac 0.50 --max-frac 0.70

Each run outputs Cityscapes semantic segmentation metrics for the corrupted images, which you can directly compare against:

The clean baseline

Gaussian blur robustness results

Blocked-view (cropping) robustness results