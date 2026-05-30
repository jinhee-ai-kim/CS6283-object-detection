"""
augmentations.py — Data augmentation settings for Faster R-CNN training.

Uses torchvision.transforms.v2 which automatically transforms bounding boxes
together with the image, so no extra box coordinate correction is needed.
"""

import torch
from torchvision.transforms import v2


def get_transforms(setting: str):
    """
    Return (train_transform, val_transform) for the given augmentation setting.

    Augmentation(setting) summary:
        no_aug    : ToImage -> ToDtype  (baseline, no augmentation)
        full_aug  : ToImage -> RandomHorizontalFlip -> ColorJitter
                    -> ClampBoundingBoxes -> SanitizeBoundingBoxes -> ToDtype
    """

    # Validation: only convert to tensor, no augmentation.
    val_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )

    if setting == "no_aug":
        train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    elif setting == "full_aug":
        # Augmentations matched to YOLO's built-in options for fair comparison.
        # ClampBoundingBoxes + SanitizeBoundingBoxes remove invalid boxes after spatial transforms.
        train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.RandomHorizontalFlip(p=0.5),
                v2.ColorJitter(
                    brightness=0.4,
                    saturation=0.4,
                    hue=0.015,
                ),
                v2.ClampBoundingBoxes(),
                v2.SanitizeBoundingBoxes(min_size=1.0),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    else:
        raise ValueError(
            f"Unknown augmentation setting '{setting}'. "
            f"Valid options: {['no_aug', 'full_aug']}"
        )

    return train_transform, val_transform
