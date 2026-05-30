"""
Streamlit Demo
Tab layout:
  Tab 0  Experiment Overview — project background, dataset, models, results summary
  Tab 1  Performance         — mAP table, per-class AP heatmap, loss curve, speed scatter
  Tab 2  Image Comparison    — select val image → dual detection + XAI
  Tab 3  Upload Detection    — upload photo → dual inference + elapsed time
"""

import os
import sys
import json
import time

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw

plt.rcParams["axes.unicode_minus"] = False

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(APP_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import (
    CLASSES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    NUM_CLASSES,
    RESULTS_DIR,
    CHECKPOINT_DIR,
    VAL_DIR,
    TRAIN_CFG,
    SEED,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection Demo",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCORE_THRESH = 0.5


# ═══════════════════════════════════════════════════════════════════════════════
# Data loaders
# ═══════════════════════════════════════════════════════════════════════════════


def load_all_results():
    """Load all results/*.json files; convert ap_per_class keys to int."""
    results = {}
    for fname in sorted(os.listdir(RESULTS_DIR)):
        if not fname.endswith(".json") or fname == "best_aug_selection.json":
            continue
        key = fname.replace(".json", "")
        with open(os.path.join(RESULTS_DIR, fname)) as f:
            data = json.load(f)
        if "ap_per_class" in data:
            data["ap_per_class"] = {int(k): v for k, v in data["ap_per_class"].items()}
        results[key] = data

    best_aug = "no_aug"
    sel_path = os.path.join(RESULTS_DIR, "best_aug_selection.json")
    if os.path.exists(sel_path):
        with open(sel_path) as f:
            best_aug = json.load(f).get("best_aug_setting", "no_aug")

    return results, best_aug


@st.cache_data
def get_val_images():
    """Return sorted list of .jpg files per class in the val directory."""
    images = {}
    for cls in CLASSES:
        cls_dir = os.path.join(VAL_DIR, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = sorted(f for f in os.listdir(cls_dir) if f.endswith(".jpg"))
        if files:
            images[cls] = files
    return images


# ═══════════════════════════════════════════════════════════════════════════════
# Model loaders (cached as resource)
# ═══════════════════════════════════════════════════════════════════════════════


@st.cache_resource
def load_frcnn(aug_setting: str):
    try:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from src.utils import load_checkpoint

        model = fasterrcnn_resnet50_fpn(weights=None)
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_CLASSES)

        ckpt = os.path.join(CHECKPOINT_DIR, f"fasterrcnn_{aug_setting}_best.pth")
        if not os.path.exists(ckpt):
            return None, f"Checkpoint not found: {ckpt}"
        load_checkpoint(ckpt, model, device=str(DEVICE))
        model.to(DEVICE).eval()
        return model, None
    except Exception as e:
        return None, str(e)


@st.cache_resource
def load_yolo(aug_setting: str):
    try:
        from ultralytics import YOLO

        ckpt = os.path.join(RESULTS_DIR, f"yolo_{aug_setting}", "weights", "best.pt")
        if not os.path.exists(ckpt):
            return None, None, f"Checkpoint not found: {ckpt}"
        yolo = YOLO(ckpt)
        yolo_nn = yolo.model.eval().to(DEVICE)
        return yolo, yolo_nn, None
    except Exception as e:
        return None, None, str(e)


# ═══════════════════════════════════════════════════════════════════════════════
# Inference helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _to_tensor(pil_img):
    return TF.to_tensor(pil_img).unsqueeze(0).to(DEVICE)


def _pil_to_float(pil_img):
    return np.array(pil_img).astype(np.float32) / 255.0


def draw_boxes(pil_img, boxes, labels, scores, color="lime"):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    lw = max(2, min(img.size) // 200)
    for box, lbl, sc in zip(boxes, labels, scores):
        name = IDX_TO_CLASS.get(int(lbl), str(lbl))
        draw.rectangle(list(box), outline=color, width=lw)
        draw.text((box[0] + 2, max(0, box[1] - 14)), f"{name} {sc:.2f}", fill=color)
    return img


@torch.no_grad()
def infer_frcnn(model, pil_img):
    t0 = time.perf_counter()
    out = model(_to_tensor(pil_img))[0]
    t1 = time.perf_counter()
    keep = out["scores"] >= SCORE_THRESH
    return {
        "boxes": out["boxes"][keep].cpu().tolist(),
        "labels": out["labels"][keep].cpu().tolist(),
        "scores": out["scores"][keep].cpu().tolist(),
        "time_ms": (t1 - t0) * 1000,
    }


def infer_yolo(yolo, pil_img):
    t0 = time.perf_counter()
    res = yolo.predict(source=pil_img, conf=SCORE_THRESH, verbose=False)[0]
    t1 = time.perf_counter()
    return {
        "boxes": res.boxes.xyxy.cpu().tolist(),
        "labels": [int(c) + 1 for c in res.boxes.cls.cpu().tolist()],
        "scores": res.boxes.conf.cpu().tolist(),
        "time_ms": (t1 - t0) * 1000,
        "plot": res.plot()[:, :, ::-1],  # BGR → RGB
    }


# ═══════════════════════════════════════════════════════════════════════════════
# XAI helpers
# ═══════════════════════════════════════════════════════════════════════════════


def gradcam_frcnn(frcnn_model, pil_img):
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import FasterRCNNBoxScoreTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        return None, "pytorch-grad-cam package is not installed."

    input_t = _to_tensor(pil_img)
    rgb_np = _pil_to_float(pil_img)

    with torch.no_grad():
        preds = frcnn_model(input_t)
    boxes = np.array(preds[0]["boxes"].cpu().tolist())
    labels = np.array(preds[0]["labels"].cpu().tolist())
    scores = np.array(preds[0]["scores"].cpu().tolist())
    keep = scores >= SCORE_THRESH
    if keep.sum() == 0:
        return None, "No detections above threshold (cannot generate CAM)"

    targets = [
        FasterRCNNBoxScoreTarget(labels=labels[keep], bounding_boxes=boxes[keep])
    ]
    target_layer = [frcnn_model.backbone.body.layer4[-1]]
    with GradCAM(model=frcnn_model, target_layers=target_layer) as cam:
        grayscale = cam(input_tensor=input_t, targets=targets)

    cam_r = np.array(
        Image.fromarray(grayscale[0]).resize(
            (pil_img.width, pil_img.height), Image.BILINEAR
        )
    )
    return show_cam_on_image(rgb_np, cam_r, use_rgb=True), None


def eigencam_yolo(yolo_nn, pil_img, backbone_idx: int = 9):
    try:
        from pytorch_grad_cam import EigenCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        return None, "pytorch-grad-cam package is not installed."

    class _YOLOWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m

        def forward(self, x):
            out = self.model(x)
            return out[0] if isinstance(out, (tuple, list)) else out

    size = 640
    input_t = TF.to_tensor(pil_img.resize((size, size))).unsqueeze(0).to(DEVICE)
    rgb_np = _pil_to_float(pil_img.resize((size, size)))

    wrapped = _YOLOWrapper(yolo_nn)
    target_layer = [yolo_nn.model[backbone_idx]]
    with EigenCAM(model=wrapped, target_layers=target_layer) as cam:
        grayscale = cam(input_tensor=input_t)

    return show_cam_on_image(rgb_np, grayscale[0], use_rgb=True), None


# ═══════════════════════════════════════════════════════════════════════════════
# Tab 0: Experiment Overview
# ═══════════════════════════════════════════════════════════════════════════════

# Validation image counts per class (Open Images V7 original validation split)
_VAL_COUNTS = {
    "bed": 100,
    "television": 39,
    "lamp": 40,
    "bathtub": 17,
    "window": 100,
    "refrigerator": 25,
    "chair": 100,
    "desk": 100,
    "couch": 49,
    "cabinetry": 100,
}


def _fmt(val, fmt=".4f"):
    return format(val, fmt) if isinstance(val, (int, float)) else "N/A"


def render_tab0(results: dict, best_aug: str):
    import pandas as pd

    frcnn_key = f"fasterrcnn_{best_aug}"
    yolo_key = f"yolo_{best_aug}"
    rb = results.get(frcnn_key, {})
    ry = results.get(yolo_key, {})
    rn = results.get("fasterrcnn_no_aug", {})
    rf = results.get("fasterrcnn_full_aug", {})

    st.header("Experiment Overview")
    st.caption(
        "CS6283 Deep Learning  |  Indoor Object Detection  |  "
        "Faster R-CNN (ResNet-50 FPN) vs YOLOv8s  |  Open Images V7"
    )

    # ── Abstract ──────────────────────────────────────────────────────────────
    st.subheader("Abstract")
    st.markdown(f"""
This project systematically compares a **2-stage detector (Faster R-CNN)** and a **1-stage detector
(YOLOv8s)** on the task of **indoor object detection**. We selected **{len(CLASSES)} classes** of
indoor furniture and appliances from **Open Images V7**, then trained both models under identical
dataset and augmentation conditions, evaluating mAP@0.5:0.95, Precision, Recall, and inference speed.

**Key findings:** Contrary to initial expectations, YOLOv8s outperformed Faster R-CNN in **both**
accuracy and speed — mAP **{_fmt(ry.get('map'))}** vs **{_fmt(rb.get('map'))}**, and
**{_fmt(ry.get('avg_time_ms'), '.1f')} ms/img** vs **{_fmt(rb.get('avg_time_ms'), '.1f')} ms/img**.
Faster R-CNN produced more detections per image (~5 vs ~2), yielding higher recall but lower precision,
reflecting a different operating point in the precision-recall trade-off.
XAI analysis (Grad-CAM / EigenCAM) revealed that FRCNN attends to local structural regions while
YOLOv8s captures broader global context.

**Limitations:** Training was capped at {TRAIN_CFG['max_samples']} images/class; the validation set
is heavily imbalanced (17-100 images/class); and model-specific augmentation strategies were
intentionally excluded to maintain a fair controlled comparison — meaning neither model reached
its individual performance ceiling.

**Next step:** This experiment establishes a controlled baseline. Future work should apply
model-specific optimization and increase dataset size for a more realistic comparison.
        """)

    st.divider()

    # ── 1. Introduction ───────────────────────────────────────────────────────
    st.subheader("1. Introduction")

    st.markdown("""
**Domain:** Indoor Object Detection

**Core Research Question:**
> *Under identical conditions, what accuracy-speed trade-off does each architecture exhibit —
> a 2-stage detector (Faster R-CNN) vs. a 1-stage detector (YOLOv8s)?*
        """)

    arch_df = pd.DataFrame(
        {
            "": ["Approach", "Pipeline", "Characteristics", "Parameters"],
            "Faster R-CNN": [
                "2-stage",
                "Backbone → RPN → RoI Head",
                "High accuracy, slower speed",
                "~41M (ResNet-50 FPN)",
            ],
            "YOLOv8s": [
                "1-stage",
                "Backbone → Neck (FPN) → Detect Head",
                "Fast speed, single-pass detection",
                "~11.2M",
            ],
        }
    ).set_index("")
    st.table(arch_df)

    st.info(
        "**Model selection note:** Although FRCNN (~41M params) and YOLOv8s (~11.2M params) differ in "
        "parameter count, YOLOv8s is the most widely used YOLO variant and represents the canonical "
        "speed-accuracy trade-off point on the YOLO size curve."
    )

    st.markdown("**Experiment Pipeline (5 notebooks):**")
    st.markdown("""
1. **Notebook 01** — Data download, preprocessing, and format conversion
2. **Notebook 02** — Faster R-CNN augmentation ablation (`no_aug` vs `full_aug`)
3. **Notebook 03** — YOLOv8s training with the selected augmentation
4. **Notebook 04** — Side-by-side accuracy & speed comparison
5. **Notebook 05** — XAI analysis (Grad-CAM for FRCNN / EigenCAM for YOLO)
        """)

    st.divider()

    # ── 2. Dataset ────────────────────────────────────────────────────────────
    st.subheader("2. Dataset")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown(f"""
**Source:** [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (Google)

- Large-scale public dataset with high image quality and broad class coverage
- Rich indoor furniture and appliance classes — directly applicable to practical use cases
- `oidv6` CLI enables per-class download, ensuring full reproducibility
- **Training:** up to **{TRAIN_CFG['max_samples']} images / class** →
  ~{TRAIN_CFG['max_samples'] * len(CLASSES):,} images total
- **Validation:** Open Images original validation split (unmodified)
            """)
    with col_b:
        st.markdown(f"**{len(CLASSES)} Selected Classes**")
        st.code(", ".join(CLASSES), language=None)

    st.markdown("**Validation Set Size per Class (Open Images original split):**")
    val_rows = []
    for cls in CLASSES:
        count = _VAL_COUNTS.get(cls, 0)
        if count < 30:
            note = "Very few — AP reliability low"
        elif count < 60:
            note = "Somewhat few"
        else:
            note = ""
        val_rows.append({"Class": cls, "Val Images": count, "Note": note})
    val_rows.append(
        {
            "Class": "**Total**",
            "Val Images": sum(_VAL_COUNTS.values()),
            "Note": "Heavy class imbalance limits mAP reliability",
        }
    )
    st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

    st.warning(
        "The validation set uses Open Images' original split without modification. "
        "Some classes have as few as **17 images** (bathtub), making per-class AP estimates "
        "statistically less reliable. Train-val separation was preserved to prevent data leakage. "
        "Results should be interpreted as a **controlled comparison on a given split**, not a "
        "fully balanced benchmark."
    )

    st.markdown("**Label Formats:**")
    label_df = pd.DataFrame(
        {
            "": ["Coordinates", "Class index", "Conversion needed"],
            "Faster R-CNN": [
                "Absolute pixel `(x1, y1, x2, y2)`",
                "1-based  (0 = background)",
                "None — used as-is",
            ],
            "YOLOv8": [
                "Normalized `(cx, cy, w, h)` ∈ [0, 1]",
                "0-based",
                "Yes — via `src/yolo_converter.py`",
            ],
        }
    ).set_index("")
    st.table(label_df)

    with st.expander("Preprocessing details"):
        st.markdown(f"""
- Images loaded as RGB via PIL; converted to float32 tensor
- Bounding boxes clamped to image boundaries (negative / out-of-range coordinates removed)
- Boxes with `x_max ≤ x_min` or `y_max ≤ y_min` discarded
- Per-class sample cap: `max_samples = {TRAIN_CFG['max_samples']}` (class balance control)
- Reproducibility seed: `SEED = {SEED}`
            """)

    st.divider()

    # ── 3. Models & Hyperparameters ───────────────────────────────────────────
    st.subheader("3. Models & Hyperparameters")

    mtab_frcnn, mtab_yolo, mtab_aug = st.tabs(
        ["Faster R-CNN", "YOLOv8s", "Augmentation Strategy"]
    )

    with mtab_frcnn:
        st.markdown(f"""
**Backbone:** ResNet-50 + FPN (Feature Pyramid Network) — pretrained on COCO via
`fasterrcnn_resnet50_fpn(weights="DEFAULT")`

```
Input Image  (640 × 640, matched to YOLOv8 for fair speed comparison)
  ↓
[1] Backbone: ResNet-50 + FPN
      ResNet-50 (50 layers, ImageNet/COCO pretrained)
      FPN produces 5 multi-scale feature maps P2-P6
  ↓
[2] RPN (Region Proposal Network)
      Anchor-based candidate region generation
      Core of the 2-stage paradigm: "where is the object?" first
  ↓
[3] RoI Pooling → Box Head → Box Predictor  (head replaced for fine-tuning)
      FastRCNNPredictor(in_features, num_classes={NUM_CLASSES})
      {NUM_CLASSES} = {len(CLASSES)} classes + 1 background
  ↓
Output: bounding box coordinates + class labels + confidence scores
```

Fine-tuning strategy: the entire model is trained (not head-only).
Input resolution set to **640 × 640** (default: 800 × 1333) to match YOLOv8 — this yields ~40%
faster inference and enables a fair speed comparison.
            """)

        st.markdown("**Training Hyperparameters** (from `src/config.py → TRAIN_CFG`):")
        hp_rows = [
            (
                "Optimizer",
                "SGD",
                "SGD + momentum outperforms Adam for detection fine-tuning (Torchvision recommendation)",
            ),
            (
                "Learning rate",
                TRAIN_CFG["lr"],
                f"10× smaller than the standard 0.005 — preserves pretrained weights on {TRAIN_CFG['max_samples']}-img/class data",
            ),
            (
                "Momentum",
                TRAIN_CFG["momentum"],
                "Standard SGD momentum; stabilizes gradient updates",
            ),
            (
                "Weight decay",
                TRAIN_CFG["weight_decay"],
                "L2 regularization to prevent overfitting on small dataset",
            ),
            (
                "LR scheduler",
                f"CosineAnnealingLR  η_min={TRAIN_CFG['lr_eta_min']}",
                "Smooth cosine decay over all epochs; avoids abrupt LR drops",
            ),
            (
                "Batch size",
                TRAIN_CFG["batch_size"],
                "Limited by RoI computation memory overhead",
            ),
            ("Epochs", TRAIN_CFG["num_epochs"], "Same as YOLOv8 for fair comparison"),
            (
                "Early stopping patience",
                TRAIN_CFG["early_stopping_patience"],
                "Stop if mAP does not improve for this many epochs",
            ),
            (
                "AMP",
                "fp16 (torch.amp.GradScaler)",
                "Reduces GPU memory; improves throughput with numerical stability",
            ),
            (
                "Max samples/class",
                TRAIN_CFG["max_samples"],
                "Per-class cap for class balance",
            ),
            ("Seed", SEED, "Full reproducibility across runs"),
        ]
        st.dataframe(
            pd.DataFrame(hp_rows, columns=["Parameter", "Value", "Rationale"]),
            use_container_width=True,
            hide_index=True,
        )

    with mtab_yolo:
        st.markdown(f"""
**Model family:** Ultralytics YOLOv8 — 5 sizes available; **YOLOv8s** selected as the most
widely used variant offering a representative speed-accuracy trade-off point.

| Model | Params | GFLOPs | Decision |
|-------|--------|--------|----------|
| yolov8n | 3.2 M | 8.7 | Too small |
| **yolov8s** | **11.2 M** | **28.5** | **Selected** |
| yolov8m | 25.9 M | 78.9 | Fairer size but longer training |
| yolov8l | 43.7 M | 165.2 | Closest to FRCNN (~41 M) |
| yolov8x | 68.2 M | 257.8 | Too large |

**Architecture (23 layers):**
```
[0-8]  Backbone: Conv + C2f blocks (feature extraction)
[9]    SPPF (Spatial Pyramid Pooling - Fast)  ← EigenCAM target layer
[10-21] Neck + Head: Upsample + Concat + C2f + Detect
[22]   Detect: predicts boxes and classes in a single pass (1-stage)
```

**Training settings** (aligned to FRCNN where applicable):

| Parameter | Value | Note |
|-----------|-------|------|
| Epochs | {TRAIN_CFG['num_epochs']} | Same as FRCNN |
| Early stopping patience | {TRAIN_CFG['early_stopping_patience']} | Same as FRCNN |
| Image size | 640 | Same as FRCNN |
| Batch size | 16 | Ultralytics default (FRCNN uses {TRAIN_CFG['batch_size']} due to RoI memory) |
| Seed | {SEED} | Same as FRCNN |
| Mosaic augmentation | 1.0 | Ultralytics default — not applicable to FRCNN |
            """)

    with mtab_aug:
        st.markdown(f"""
Two augmentation conditions were tested. **Q1** ablation (Faster R-CNN) determines which
setting to carry into the FRCNN vs YOLO comparison.

| Experiment | Setting | Description |
|------------|---------|-------------|
| Exp 1 | `no_aug` | No augmentation — baseline / performance floor |
| Exp 2 | `full_aug` | Color Jitter + Horizontal Flip |

**Design principle:** augmentation parameters were **mirrored to YOLOv8 defaults** so both
models see statistically equivalent transformations.

| Transform | Faster R-CNN (`torchvision.transforms.v2`) | YOLOv8 (Ultralytics config) | 
|-----------|--------------------------------------------|-----------------------------|
| Horizontal flip | `RandomHorizontalFlip(p=0.5)` | `fliplr=0.5` | 
| Brightness | `ColorJitter(brightness=0.4)` | `hsv_v=0.4` |
| Saturation | `ColorJitter(saturation=0.4)` | `hsv_s=0.4` |
| Hue | `ColorJitter(hue=0.015)` | `hsv_h=0.015` | 


> **YOLOv8 mosaic** (`mosaic=1.0`) was retained as it is Ultralytics' standard default,
> but this technique is YOLO-only and cannot be applied to FRCNN — the comparison is
> therefore *approximately* controlled rather than perfectly identical.

  """)

    st.divider()

    # ── 4. Key Results ────────────────────────────────────────────────────────
    st.subheader("4. Key Results")

    with st.expander(
        "Q1 — Does data augmentation improve Faster R-CNN accuracy?", expanded=True
    ):
        if rn and rf:
            delta_map = rf.get("map", 0) - rn.get("map", 0)
            q1_rows = [
                {
                    "Experiment": "FRCNN  no_aug  (baseline)",
                    "mAP@0.5:0.95": _fmt(rn.get("map")),
                    "Precision": _fmt(rn.get("precision")),
                    "Recall": _fmt(rn.get("recall")),
                    "F1": _fmt(rn.get("f1")),
                    "Speed (ms/img)": _fmt(rn.get("avg_time_ms"), ".1f"),
                    "Best Epoch": rn.get("best_epoch", "—"),
                    "Actual Epochs": rn.get("actual_epochs", "—"),
                    "Train Time (h)": f"{rn.get('total_train_sec', 0) / 3600:.2f}",
                },
                {
                    "Experiment": "FRCNN  full_aug  ✓ selected",
                    "mAP@0.5:0.95": _fmt(rf.get("map")),
                    "Precision": _fmt(rf.get("precision")),
                    "Recall": _fmt(rf.get("recall")),
                    "F1": _fmt(rf.get("f1")),
                    "Speed (ms/img)": _fmt(rf.get("avg_time_ms"), ".1f"),
                    "Best Epoch": rf.get("best_epoch", "—"),
                    "Actual Epochs": rf.get("actual_epochs", "—"),
                    "Train Time (h)": f"{rf.get('total_train_sec', 0) / 3600:.2f}",
                },
            ]
            st.dataframe(
                pd.DataFrame(q1_rows), use_container_width=True, hide_index=True
            )
            st.success(
                f"Augmentation improved overall mAP by **+{delta_map:.4f}** "
                f"({rn.get('map', 0):.4f} → {rf.get('map', 0):.4f}). "
                "`full_aug` was selected for the FRCNN vs YOLO comparison."
            )
        else:
            st.info("Results not yet available. Run the training notebooks first.")

    with st.expander(
        "Q2 — Faster R-CNN vs YOLOv8s: accuracy-speed trade-off", expanded=True
    ):
        if rb and ry:
            q2_rows = [
                {
                    "Model": "Faster R-CNN  (ResNet-50 FPN)",
                    "mAP@0.5:0.95": _fmt(rb.get("map")),
                    "Precision": _fmt(rb.get("precision")),
                    "Recall": _fmt(rb.get("recall")),
                    "F1": _fmt(rb.get("f1")),
                    "Speed (ms/img)": _fmt(rb.get("avg_time_ms"), ".1f"),
                    "Best Epoch": rb.get("best_epoch", "—"),
                    "Train Time (h)": f"{rb.get('total_train_sec', 0) / 3600:.2f}",
                },
                {
                    "Model": "YOLOv8s",
                    "mAP@0.5:0.95": _fmt(ry.get("map")),
                    "Precision": _fmt(ry.get("precision")),
                    "Recall": _fmt(ry.get("recall")),
                    "F1": _fmt(ry.get("f1")),
                    "Speed (ms/img)": _fmt(ry.get("avg_time_ms"), ".1f"),
                    "Best Epoch": ry.get("best_epoch", "—"),
                    "Train Time (h)": f"{ry.get('total_train_sec', 0) / 3600:.2f}",
                },
            ]
            st.dataframe(
                pd.DataFrame(q2_rows), use_container_width=True, hide_index=True
            )
        else:
            st.info("Results not yet available.")

        st.markdown(f"""
**Interpretation:**

- **mAP@0.5:0.95**: YOLOv8s achieved higher overall mAP ({_fmt(ry.get('map'))} vs {_fmt(rb.get('map'))}),
  contrary to initial expectations. Both models struggled with small or deformable objects (chair,
  cabinetry), while rigid objects (bathtub, TV, refrigerator) yielded higher AP in both.
- **Precision / Recall trade-off**: YOLOv8s scored higher precision ({_fmt(ry.get('precision'))} vs
  {_fmt(rb.get('precision'))}); Faster R-CNN produced more detections per image (~5 vs ~2),
  which increased recall ({_fmt(rb.get('recall'))} vs {_fmt(ry.get('recall'))}) but reduced precision.
- **Speed**: YOLOv8s is faster ({_fmt(ry.get('avg_time_ms'), '.1f')} vs
  {_fmt(rb.get('avg_time_ms'), '.1f')} ms/img).
- **Overall**: These results suggest that performance is shaped not only by architecture but also
  by dataset size, training conditions, and model-specific optimization. YOLOv8s benefits from a
  highly optimized training pipeline, whereas Faster R-CNN may not have fully demonstrated its
  potential under the current experimental setup.
            """)

    with st.expander("Q3 — XAI: Where does each model attend?", expanded=False):
        st.markdown("""
**Methods:**
- **Faster R-CNN → Grad-CAM** on `backbone.body.layer4[-1]` (last ResNet-50 block)
- **YOLOv8s → EigenCAM** on `model[9]` (SPPF layer — first principal component of the feature map)

**Key findings:**

| Model | Observation | Interpretation |
|-------|-------------|----------------|
| FRCNN Grad-CAM | Activates on structural edges — bathtub rim, TV screen, bed texture | Attends to object-defining features → explains high mAP |
| YOLO EigenCAM | Broader activations including background | SPPF summarizes the full scene; global context is expected in a 1-stage design |

**Core insight:** Grad-CAM shows FRCNN focuses on local structural cues (edges, texture patterns)
while YOLO's EigenCAM shows scene-level activation that encompasses background — a visual
confirmation of the fundamental 2-stage vs 1-stage architectural difference.
""")

    st.divider()

    # ── 5. Conclusion ─────────────────────────────────────────────────────────
    st.subheader("5. Conclusion & Recommendations")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Summary**")
        summary_df = pd.DataFrame(
            [
                ("Accuracy (mAP@0.5:0.95)", "YOLOv8s wins"),
                ("Inference speed", "YOLOv8s wins"),
                ("Precision (conf ≥ 0.5)", "YOLOv8s higher"),
                ("Recall (conf ≥ 0.5)", "Faster R-CNN higher"),
                ("F1 score", "Comparable (FRCNN slightly higher)"),
                ("Detections per image", "Faster R-CNN more (~5 vs ~2)"),
                ("XAI attention", "FRCNN local edges; YOLO broader context"),
            ],
            columns=["Metric", "Finding"],
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("**Practical Recommendation**")
        st.success(
            "**Real-time / large-scale applications** (robotics, mobile, edge devices): "
            "**YOLOv8s** — higher mAP, faster inference, and much shorter training time."
        )
        st.info(
            "**High-recall applications** (scenarios where missing objects is costly): "
            "**Faster R-CNN** — produces more detections per image, leading to higher recall, "
            "at the cost of lower precision."
        )
        st.markdown(
            "> **Note:** Under the current experimental conditions, YOLOv8s outperformed "
            "Faster R-CNN on both accuracy and speed. However, Faster R-CNN may benefit more "
            "from model-specific tuning and larger datasets — future work should revisit this "
            "comparison with optimized settings for each model."
        )

    st.markdown("**Limitations**")
    st.markdown(f"""
1. **Data scale:** {TRAIN_CFG['max_samples']} images/class is a small training set.
   Validation is heavily imbalanced (17-100 images/class), limiting AP reliability per class.
2. **Fairness paradox:** Identical augmentation ensures a controlled comparison but prevents
   each model from reaching its individual optimum.
        """)

    st.markdown("**Future Work**")
    st.markdown("""
1. Scale training data to 2,000-5,000 images/class for more reliable mAP estimates
2. Apply model-specific optimal augmentations
        """)

    st.divider()
    st.markdown("**Tech Stack**")
    tech_df = pd.DataFrame(
        [
            ("PyTorch", "2.11.0+cu128"),
            ("Ultralytics", "8.4.36"),
            ("GPU", "NVIDIA GeForce RTX 5070 Laptop GPU"),
            ("CUDA", "12.8"),
            ("XAI library", "pytorch-grad-cam  (GradCAM, EigenCAM)"),
            ("Evaluation", "torchmetrics  MeanAveragePrecision"),
            ("Dataset", "Open Images V7, downloaded via oidv6 CLI"),
            ("Reproducibility", f"SEED={SEED}"),
        ],
        columns=["Component", "Details"],
    )
    st.dataframe(tech_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Tab 1: Performance Comparison
# ═══════════════════════════════════════════════════════════════════════════════


def render_tab1(results: dict, best_aug: str):
    st.header("Performance Comparison")

    rb = results.get(f"fasterrcnn_{best_aug}")
    ry = results.get(f"yolo_{best_aug}")

    m1, m2, m3, m4 = st.columns(4)
    if rb:
        m1.metric("FRCNN mAP@0.5:0.95", f"{rb['map']:.4f}")
        m2.metric("FRCNN Inference Speed", f"{rb['avg_time_ms']:.0f} ms/img")
    if ry:
        m3.metric("YOLO mAP@0.5:0.95", f"{ry['map']:.4f}")
        m4.metric("YOLO Inference Speed", f"{ry['avg_time_ms']:.0f} ms/img")

    st.divider()

    # ── mAP Bar chart ────────────────────────────────────────────────────────
    st.subheader("Overall mAP@0.5:0.95 Comparison")

    EXP_META = [
        ("fasterrcnn_no_aug", "FRCNN\nno_aug", "#4C72B0"),
        ("fasterrcnn_full_aug", "FRCNN\nfull_aug", "#6495C8"),
        ("yolo_no_aug", "YOLO\nno_aug", "#DD8452"),
        ("yolo_full_aug", "YOLO\nfull_aug", "#E8A87C"),
        ("fasterrcnn_color_flip", "FRCNN\ncolor_flip", "#89ABD6"),
        ("yolo_color_flip", "YOLO\ncolor_flip", "#F0B997"),
    ]
    names, vals, colors = [], [], []
    for key, label, color in EXP_META:
        if key in results:
            names.append(label)
            vals.append(results[key]["map"])
            colors.append(color)

    if vals:
        fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.4), 4))
        bars = ax.bar(names, vals, color=colors, edgecolor="white", width=0.55)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
        ax.set_ylabel("mAP@0.5:0.95")
        ax.set_title("All Experiments mAP@0.5:0.95")
        ax.set_ylim(0, max(vals) * 1.25 + 0.02)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # ── Speed vs Accuracy scatter ─────────────────────────────────────────────
    st.subheader("Speed vs Accuracy")
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, label, color in EXP_META:
        if key in results:
            r = results[key]
            ax.scatter(
                r["avg_time_ms"],
                r["map"],
                s=150,
                color=color,
                label=label.replace("\n", " "),
                zorder=5,
            )
            ax.annotate(
                label.replace("\n", " "),
                (r["avg_time_ms"], r["map"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
    ax.set_xlabel("Inference Time (ms / image)")
    ax.set_ylabel("mAP@0.5:0.95")
    ax.set_title("Speed vs Accuracy Trade-off")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # ── Per-class AP heatmap ──────────────────────────────────────────────────
    st.subheader("Per-Class AP@0.5:0.95 Heatmap")
    import pandas as pd

    ap_rows = {}
    for key, label, _ in EXP_META:
        if key in results and "ap_per_class" in results[key]:
            ap_rows[label.replace("\n", " ")] = {
                IDX_TO_CLASS.get(k, str(k)): v
                for k, v in results[key]["ap_per_class"].items()
            }

    if ap_rows:
        df = pd.DataFrame(ap_rows).T.fillna(float("nan"))
        n_rows, n_cols = df.shape
        fig, ax = plt.subplots(
            figsize=(max(6, n_cols * 1.5), max(2.5, n_rows * 0.7 + 1))
        )
        im = ax.imshow(
            df.values.astype(float), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
        )
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=10)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(df.index, fontsize=10)
        for i in range(n_rows):
            for j in range(n_cols):
                v = df.iloc[i, j]
                if v == v:  # not NaN
                    txt_color = "black" if 0.25 < v < 0.8 else "white"
                    ax.text(
                        j,
                        i,
                        f"{v:.3f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=txt_color,
                    )
        plt.colorbar(im, ax=ax, fraction=0.025, label="AP@0.5:0.95")
        ax.set_title("Per-Class AP@0.5:0.95  (rows = experiments,  columns = classes)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # ── XAI Sample Images ────────────────────────────────────────────────────
    xai_dir = os.path.join(RESULTS_DIR, "xai")
    xai_classes = ["lamp", "television", "chair", "couch"]
    xai_paths = [os.path.join(xai_dir, f"xai_{cls}.png") for cls in xai_classes]
    if any(os.path.exists(p) for p in xai_paths):
        st.subheader("XAI Sample Results (Grad-CAM / EigenCAM)")
        st.caption(
            "Detection results overlaid with XAI heatmap — "
            "Faster R-CNN Grad-CAM (left) vs YOLOv8 EigenCAM (right)"
        )
        for cls, path in zip(xai_classes, xai_paths):
            if os.path.exists(path):
                st.image(path, caption=cls.capitalize(), use_container_width=True)
                st.write("")


# ═══════════════════════════════════════════════════════════════════════════════
# Tab 2: Image Comparison
# ═══════════════════════════════════════════════════════════════════════════════


def render_tab2(best_aug: str):
    st.header("Image Comparison — Faster R-CNN vs YOLOv8")

    val_images = get_val_images()
    if not val_images:
        st.warning(f"No validation images found: {VAL_DIR}")
        return

    c1, c2 = st.columns(2)
    cls_name = c1.selectbox("Class", sorted(val_images.keys()), key="t2_cls")
    img_file = c2.selectbox("Image File", val_images[cls_name], key="t2_img")
    show_xai = st.checkbox("Show XAI (Grad-CAM / EigenCAM)", value=False, key="t2_xai")

    if not st.button("Run Inference", type="primary", key="t2_run"):
        return

    pil_img = Image.open(os.path.join(VAL_DIR, cls_name, img_file)).convert("RGB")

    with st.spinner("Loading models..."):
        frcnn, frcnn_err = load_frcnn(best_aug)
        yolo, yolo_nn, yolo_err = load_yolo(best_aug)

    n_cols = 4 if show_xai else 2
    cols = st.columns(n_cols)

    # ── Faster R-CNN ─────────────────────────────────────────────────────────
    if frcnn:
        with st.spinner("Running Faster R-CNN inference..."):
            fr = infer_frcnn(frcnn, pil_img)
        img_out = draw_boxes(
            pil_img, fr["boxes"], fr["labels"], fr["scores"], color="lime"
        )
        cols[0].image(
            img_out,
            caption=f"Faster R-CNN — {fr['time_ms']:.1f} ms | {len(fr['boxes'])} detections",
            use_container_width=True,
        )
    else:
        cols[0].error(f"FRCNN load failed: {frcnn_err}")
        fr = None

    # ── YOLOv8 ───────────────────────────────────────────────────────────────
    if yolo:
        with st.spinner("Running YOLOv8 inference..."):
            yr = infer_yolo(yolo, pil_img)
        cols[1].image(
            yr["plot"],
            caption=f"YOLOv8 — {yr['time_ms']:.1f} ms | {len(yr['boxes'])} detections",
            use_container_width=True,
        )
    else:
        cols[1].error(f"YOLO load failed: {yolo_err}")

    if not show_xai:
        return

    # ── XAI ──────────────────────────────────────────────────────────────────
    if frcnn:
        with st.spinner("Generating Grad-CAM..."):
            cam, msg = gradcam_frcnn(frcnn, pil_img)
        if cam is not None:
            cols[2].image(
                cam, caption="Faster R-CNN — Grad-CAM", use_container_width=True
            )
        else:
            cols[2].info(msg)

    if yolo_nn:
        with st.spinner("Generating EigenCAM..."):
            cam, msg = eigencam_yolo(yolo_nn, pil_img)
        if cam is not None:
            cols[3].image(cam, caption="YOLOv8 — EigenCAM", use_container_width=True)
        else:
            cols[3].info(msg)


# ═══════════════════════════════════════════════════════════════════════════════
# Tab 3: Upload Detection
# ═══════════════════════════════════════════════════════════════════════════════


def render_tab3(best_aug: str):
    st.header("Image Upload — Real-time Detection")
    st.caption(
        f"Both models use the best checkpoint trained with the `{best_aug}` setting."
    )

    uploaded = st.file_uploader(
        "Upload Image (.jpg / .png)", type=["jpg", "jpeg", "png"], key="t3_upload"
    )
    show_xai = st.checkbox("Show XAI", value=False, key="t3_xai")

    if uploaded is None:
        st.info(
            "Upload an image to see Faster R-CNN and YOLOv8 detection results side by side."
        )
        return

    pil_img = Image.open(uploaded).convert("RGB")
    st.image(pil_img, caption="Uploaded Image", width=360)

    if not st.button("Run Detection", type="primary", key="t3_run"):
        return

    with st.spinner("Loading models..."):
        frcnn, frcnn_err = load_frcnn(best_aug)
        yolo, yolo_nn, yolo_err = load_yolo(best_aug)

    n_cols = 4 if show_xai else 2
    cols = st.columns(n_cols)

    # ── Faster R-CNN ─────────────────────────────────────────────────────────
    if frcnn:
        with st.spinner("Faster R-CNN..."):
            fr = infer_frcnn(frcnn, pil_img)
        img_out = draw_boxes(
            pil_img, fr["boxes"], fr["labels"], fr["scores"], color="lime"
        )
        cols[0].image(img_out, use_container_width=True)
        cols[0].metric(
            "Faster R-CNN", f"{fr['time_ms']:.1f} ms", f"{len(fr['boxes'])} detections"
        )
    else:
        cols[0].error(f"FRCNN failed: {frcnn_err}")
        fr = None

    # ── YOLOv8 ───────────────────────────────────────────────────────────────
    if yolo:
        with st.spinner("YOLOv8..."):
            yr = infer_yolo(yolo, pil_img)
        cols[1].image(yr["plot"], use_container_width=True)
        cols[1].metric(
            "YOLOv8", f"{yr['time_ms']:.1f} ms", f"{len(yr['boxes'])} detections"
        )
    else:
        cols[1].error(f"YOLO failed: {yolo_err}")

    if not show_xai:
        return

    # ── XAI ──────────────────────────────────────────────────────────────────
    if frcnn:
        with st.spinner("Grad-CAM..."):
            cam, msg = gradcam_frcnn(frcnn, pil_img)
        if cam is not None:
            cols[2].image(cam, caption="FRCNN — Grad-CAM", use_container_width=True)
        else:
            cols[2].info(msg)

    if yolo_nn:
        with st.spinner("EigenCAM..."):
            cam, msg = eigencam_yolo(yolo_nn, pil_img)
        if cam is not None:
            cols[3].image(cam, caption="YOLO — EigenCAM", use_container_width=True)
        else:
            cols[3].info(msg)


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    st.title("Object Detection Demo")
    st.caption(
        "Faster R-CNN (ResNet-50 FPN) vs YOLOv8s  |  "
        f"Open Images V7  |  {len(CLASSES)} Indoor Classes  |  "
        f"Device: **{DEVICE}**"
    )

    results, best_aug = load_all_results()

    tab0, tab1, tab2, tab3 = st.tabs(
        [
            "📋 Experiment Overview",
            "📊 Performance",
            "🖼️ Image Comparison",
            "📤 Upload Detection",
        ]
    )

    with tab0:
        render_tab0(results, best_aug)
    with tab1:
        render_tab1(results, best_aug)
    with tab2:
        render_tab2(best_aug)
    with tab3:
        render_tab3(best_aug)


main()
