"""
dataset.py — Open Images dataset loader for object detection.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import tv_tensors
import torchvision.transforms.functional as F


class OpenImagesDetectionDataset(Dataset):
    """
    Loads Open Images data from per-class folders.

    Label format (.txt, one object per line):
        class_name  x_min  y_min  x_max  y_max  (absolute pixel coords)
    """

    def __init__(self, root_dir, class_to_idx, transforms=None, max_samples=None):
        """
        Args:
        root_dir     : path to 'train' or 'validation' split folder.
        class_to_idx : class name -> int label (1-indexed, 0 = background).
        transforms   : transform applied to (PIL image, target dict).
        max_samples  : max images per class. None = use all.

        """
        self.root_dir = root_dir
        self.class_to_idx = class_to_idx
        self.transforms = transforms
        self.samples = (
            []
        )  # list of (img_path, txt_path) : ("train/chair/abc.jpg", "train/chair/labels/abc.txt")

        # max_samples caps per-class so all classes are equally represented.
        for cls in sorted(os.listdir(root_dir)):
            if cls not in class_to_idx:
                continue

            cls_path = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_path):
                continue

            label_dir = os.path.join(cls_path, "labels")
            if not os.path.exists(label_dir):
                continue

            cls_count = 0
            for txt_file in sorted(os.listdir(label_dir)):
                if not txt_file.endswith(".txt"):
                    continue
                if max_samples is not None and cls_count >= max_samples:
                    break

                txt_path = os.path.join(label_dir, txt_file)
                base_name = os.path.splitext(txt_file)[0]
                img_path = os.path.join(cls_path, base_name + ".jpg")

                if os.path.exists(img_path):
                    self.samples.append((img_path, txt_path))
                    cls_count += 1

        print(f"Loaded {len(self.samples)} samples from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, txt_path = self.samples[idx]

        img = Image.open(img_path).convert("RGB")
        w, h = img.size  # PIL: (width, height)

        boxes, labels = [], []

        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if (
                    len(parts) != 5
                ):  # ignore lines with incorrect format (class_name x_min y_min x_max y_max)
                    continue

                class_name = parts[0]
                if class_name not in self.class_to_idx:
                    continue

                x_min, y_min, x_max, y_max = map(float, parts[1:])

                # Clamp to image bounds
                x_min = max(0.0, x_min)
                y_min = max(0.0, y_min)
                x_max = min(float(w), x_max)
                y_max = min(float(h), y_max)

                if x_max <= x_min or y_max <= y_min:
                    continue

                boxes.append([x_min, y_min, x_max, y_max])
                labels.append(self.class_to_idx[class_name])

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
        else:  # if no valid boxes, return empty tensors with correct shape and dtype
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        if self.transforms is not None:
            # Wrap boxes in BoundingBoxes so v2 transforms update them automatically.
            tv_boxes = tv_tensors.BoundingBoxes(
                boxes_t,
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(h, w),
            )
            tv_target = {"boxes": tv_boxes, "labels": labels_t}
            img, tv_target = self.transforms(img, tv_target)

            boxes_t = torch.as_tensor(tv_target["boxes"], dtype=torch.float32)
            labels_t = tv_target["labels"].to(torch.int64)
        else:
            img = F.to_tensor(img)

        area = (
            (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
            if len(boxes_t) > 0
            else torch.zeros(0, dtype=torch.float32)
        )

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros(len(labels_t), dtype=torch.int64),
        }

        return img, target


def collate_fn(batch):
    """Collate images and targets of different sizes into tuples."""
    return tuple(zip(*batch))


def get_dataloader(
    root_dir,
    class_to_idx,
    transforms=None,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    max_samples=None,
    pin_memory=True,
):
    """Create dataset and return a DataLoader."""
    dataset = OpenImagesDetectionDataset(
        root_dir=root_dir,
        class_to_idx=class_to_idx,
        transforms=transforms,
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
