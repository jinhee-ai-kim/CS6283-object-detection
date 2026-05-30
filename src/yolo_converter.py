"""
yolo_converter.py — Convert Open Images dataset to Ultralytics YOLO format.

Input label format (absolute pixel coords):
    class_name  x_min  y_min  x_max  y_max

Output label format (normalized center coords, 0-1):
    class_index  x_center  y_center  width  height

Class index is 0-based (unlike Faster R-CNN's 1-based).
Images with no valid annotations are skipped.
"""

import os
import shutil
from PIL import Image


def convert_split(
    src_root: str,
    dst_root: str,
    class_to_idx: dict,
    split_name: str = "train",
    max_samples: int = None,
) -> int:
    """
    Convert one split of Open Images format to YOLO format.

    Args:
        src_root    : path to Open Images split folder.
                      Structure: {src_root}/{class_name}/*.jpg + {class_name}/labels/*.txt
        dst_root    : YOLO output root.
                      Output: {dst_root}/{split_name}/images/ + /labels/
        class_to_idx: class name -> 1-based int (from config.py CLASS_TO_IDX).
                      Converted to 0-based YOLO index by subtracting 1.
        split_name  : output folder name, 'train' or 'val'.
        max_samples : max images per class. Must match dataset.py for fair comparison.

    Returns:
        Number of successfully converted images.
    """
    img_out = os.path.join(dst_root, split_name, "images")
    lbl_out = os.path.join(dst_root, split_name, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    converted = 0
    skipped = 0

    for cls_name in sorted(os.listdir(src_root)):
        if cls_name not in class_to_idx:
            continue
        cls_path = os.path.join(src_root, cls_name)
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

            src_txt = os.path.join(label_dir, txt_file)
            base = os.path.splitext(txt_file)[0]
            src_img = os.path.join(cls_path, base + ".jpg")

            if not os.path.exists(src_img):
                continue

            try:
                img_w, img_h = Image.open(src_img).size
            except Exception:
                skipped += 1
                continue

            yolo_lines = []

            with open(src_txt, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    cls_nm = parts[0]
                    if cls_nm not in class_to_idx:
                        continue

                    # config.py uses 1-based; YOLO needs 0-based
                    yolo_cls = class_to_idx[cls_nm] - 1

                    x_min, y_min, x_max, y_max = map(float, parts[1:])

                    # Clamp to image bounds (OID data can have out-of-range coords)
                    x_min = max(0.0, x_min)
                    y_min = max(0.0, y_min)
                    x_max = min(float(img_w), x_max)
                    y_max = min(float(img_h), y_max)

                    if x_max <= x_min or y_max <= y_min:
                        continue

                    # Convert absolute xyxy to normalized center xywh
                    x_c = (x_min + x_max) / 2.0 / img_w
                    y_c = (y_min + y_max) / 2.0 / img_h
                    bw = (x_max - x_min) / img_w
                    bh = (y_max - y_min) / img_h

                    yolo_lines.append(
                        f"{yolo_cls} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}"
                    )

            if not yolo_lines:
                skipped += 1
                continue

            # Prefix filename with class name to avoid name collisions across classes
            unique = f"{cls_name}__{base}"
            shutil.copy2(src_img, os.path.join(img_out, unique + ".jpg"))

            with open(os.path.join(lbl_out, unique + ".txt"), "w") as f:
                f.write("\n".join(yolo_lines) + "\n")

            converted += 1
            cls_count += 1

    print(f"[{split_name}] Converted: {converted}  |  Skipped: {skipped}")
    return converted


def write_data_yaml(dst_root: str, classes: list, yaml_path: str = None) -> str:
    """
    Write the data.yaml file required by Ultralytics YOLO training.

    Args:
        dst_root  : YOLO dataset root (contains train/ and val/ folders).
        classes   : list of class names in 0-indexed order (config.py CLASSES).
        yaml_path : save path. Defaults to dst_root/data.yaml.

    Returns:
        Absolute path of the written yaml file.
    """
    if yaml_path is None:
        yaml_path = os.path.join(dst_root, "data.yaml")

    abs_root = os.path.abspath(dst_root)
    train_abs = os.path.join(abs_root, "train", "images")
    val_abs = os.path.join(abs_root, "val", "images")

    lines = [
        f"path: {abs_root}",
        f"train: {train_abs}",
        f"val:   {val_abs}",
        f"nc: {len(classes)}",
        "names:",
    ] + [f"  - {c}" for c in classes]

    with open(yaml_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"data.yaml saved -> {yaml_path}")
    return yaml_path
