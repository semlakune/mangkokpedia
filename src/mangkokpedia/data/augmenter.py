"""Dataset_Curator augmenter — Albumentations pipelines used by the
training data module and by inference preprocessing.

The two transforms returned here are the *single source of truth* for
how RGB image arrays are converted into the input tensors fed to the
Classifier. Both pipelines normalize with ImageNet statistics so
weights initialized from torchvision pretrained models receive
in-distribution inputs.

The ``build_train_transform`` pipeline matches the design's
"Augmentation pipeline (Albumentations, training only)" section
verbatim:

* HorizontalFlip (p=0.5)
* RandomBrightnessContrast (p=0.5)
* ShiftScaleRotate(shift=0.05, scale=0.1, rotate=10, p=0.5)
* ColorJitter(saturation=0.2, hue=0.0, p=0.5)
* Resize(256, 256) → RandomCrop(224, 224)
* Normalize(ImageNet)
* ToTensorV2

The ``build_inference_transform`` pipeline drops every random op:

* Resize(256, 256)
* CenterCrop(224, 224)
* Normalize(ImageNet)
* ToTensorV2

This module imports Albumentations eagerly. It is offline / training
tooling; the runtime API performs preprocessing inside
:mod:`mangkokpedia.model.predictor` instead.
"""

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

__all__ = (
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "RESIZE_SIZE",
    "CROP_SIZE",
    "build_train_transform",
    "build_inference_transform",
)


# ImageNet normalization statistics. These match torchvision's
# pretrained model expectations and are shared by both pipelines so
# train-time and inference-time preprocessing produce comparable
# tensors.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Square resize size before cropping. 256 is the standard "resize then
# 224 crop" recipe for ImageNet-pretrained backbones.
RESIZE_SIZE: int = 256
# Final crop size handed to the model.
CROP_SIZE: int = 224


def build_train_transform() -> A.Compose:
    """Albumentations pipeline for training-time data loading.

    Includes geometric and photometric augmentations followed by the
    deterministic resize → crop → normalize → tensorize tail. Returns
    an :class:`albumentations.Compose` that expects ``image=ndarray``
    keyword input and produces ``image=torch.Tensor`` of shape
    ``(3, 224, 224)``.
    """

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=10,
                p=0.5,
            ),
            A.ColorJitter(saturation=0.2, hue=0.0, p=0.5),
            A.Resize(RESIZE_SIZE, RESIZE_SIZE),
            A.RandomCrop(CROP_SIZE, CROP_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_inference_transform() -> A.Compose:
    """Albumentations pipeline for inference-time preprocessing.

    Strictly deterministic: Resize(256) → CenterCrop(224) →
    Normalize(ImageNet) → ToTensorV2. Returns the same kind of
    :class:`albumentations.Compose` object as
    :func:`build_train_transform`.
    """

    return A.Compose(
        [
            A.Resize(RESIZE_SIZE, RESIZE_SIZE),
            A.CenterCrop(CROP_SIZE, CROP_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
