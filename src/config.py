"""
config.py - Main settings for the object detection project.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT_DIR, "data", "openimages_v7_30cls", "train")
VAL_DIR = os.path.join(ROOT_DIR, "data", "openimages_v7_30cls", "validation")
YOLO_DATA_DIR = os.path.join(ROOT_DIR, "data", "yolo_format")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ─── Classes ──────────────────────────────────────────────────────────────────
CLASSES = [
    "bed",
    "television",
    "lamp",
    "bathtub",
    "window",
    "refrigerator",
    "chair",
    "desk",
    "couch",
    "cabinetry",
]

# Full 30-class list
# CLASSES = [
#     "bed", "billiard_table", "sink", "oven", "television",
#     "microwave_oven", "gas_stove", "refrigerator", "kitchen_&_dining_room_table",
#     "washing_machine", "bathtub", "stairs", "pillow", "mirror", "shower",
#     "couch", "countertop", "coffeemaker", "dishwasher", "sofa_bed",
#     "towel", "cabinetry", "chair", "desk", "door",
#     "window", "bookcase", "lamp", "ceiling_fan", "curtain",
# ]

CLASS_TO_IDX = {
    cls: i + 1 for i, cls in enumerate(CLASSES)
}  # 1-indexed (0 = background)
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASSES) + 1  # num classes + background

# ─── Training Hyperparameters ─────────────────────────────────────────────────
TRAIN_CFG = {
    "batch_size": 4,
    "num_epochs": 50,
    "lr": 0.0025,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "lr_eta_min": 2.5e-5,
    "warmup_epochs": 3,  # linear warmup epochs (matches YOLOv8 default warmup_epochs=3)
    "early_stopping_patience": 10,
    "num_workers": 0,
    "max_samples": 500,
}

# ─── Augmentation Settings ────────────────────────────────────────────────────
# Exp 1  'no_aug'   : no augmentation (baseline)
# Exp 2  'full_aug' : same augmentation applied to all classes
AUG_SETTINGS = ["no_aug", "full_aug"]

# ─── Evaluation Settings ──────────────────────────────────────────────────────
EVAL_CFG = {
    "iou_threshold": 0.5,
    "score_threshold": 0.05,  # remove predictions below this confidence
    "nms_iou_threshold": 0.5,
}
