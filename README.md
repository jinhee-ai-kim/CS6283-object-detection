# CS6283 Object Detection Project

Comparing **Faster R-CNN** (2-stage detector) vs **YOLOv8s** (1-stage detector) for indoor object detection on Open Images V7 (10 classes).

---

## Overview

This project investigates the accuracy–speed trade-off between Faster R-CNN and YOLOv8s under **controlled experimental conditions** — identical dataset splits, input resolution, and augmentation settings. Model behavior is further analyzed using XAI techniques (Grad-CAM and EigenCAM).

**Key finding:** Under these controlled conditions, YOLOv8s achieved higher mAP (0.375 vs 0.350) and faster inference (17.3 ms vs 28.8 ms). However, Faster R-CNN produced significantly more detections per image (~5 vs ~2), resulting in higher recall — making it a better fit for **high-recall applications** where missing an object is costly (e.g., medical imaging, security monitoring).

> **Note on fairness:** Both models were trained under identical conditions rather than model-specific optimal settings. Faster R-CNN is known to be more sensitive to hyperparameter tuning and benefits more from larger datasets, meaning these results likely underestimate its potential. The gap in mAP reflects experimental constraints as much as architectural differences.

---

## Results

### Model Comparison (Full Augmentation)

| Model | mAP@0.5:0.95 | Precision | Recall | F1 | Inference (ms) | Det/img |
|---|---|---|---|---|---|---|
| Faster R-CNN | 0.3496 | 0.4063 | 0.4358 | 0.4205 | 28.8 | 5.06 |
| YOLOv8s | **0.3749** | **0.6024** | 0.3157 | 0.4143 | **17.3** | 1.97 |

### Effect of Data Augmentation on Faster R-CNN

| Setting | mAP@0.5:0.95 |
|---|---|
| No augmentation | 0.3377 |
| RandomHorizontalFlip + ColorJitter | **0.3496** |

### Per-Class AP@0.5:0.95

| | bed | tv | lamp | bathtub | window | fridge | chair | desk | couch | cabinetry |
|---|---|---|---|---|---|---|---|---|---|---|
| FRCNN no_aug | 0.447 | 0.589 | 0.266 | 0.589 | 0.177 | 0.611 | 0.137 | 0.140 | 0.281 | 0.140 |
| FRCNN full_aug | 0.459 | 0.589 | 0.273 | 0.651 | 0.163 | 0.644 | 0.141 | 0.146 | 0.314 | 0.116 |
| YOLO full_aug | **0.485** | 0.535 | **0.309** | **0.751** | **0.174** | **0.803** | 0.138 | 0.144 | 0.260 | **0.150** |

---

## Dataset

- **Source:** [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (Google)
- **Classes (10):** bed, television, lamp, bathtub, window, refrigerator, chair, desk, couch, cabinetry
- **Train:** ~5,000 images (up to 500/class), 16,782 annotations
- **Validation:** 670 images, 2,423 annotations (original Open Images split — kept to avoid data leakage)
- **Format:** Raw pixel coordinates for Faster R-CNN; normalized center-based coordinates for YOLOv8

---

## Models

| Model | Type | Parameters | Size |
|---|---|---|---|
| YOLOv8s | One-stage | 11.2 M | 22.5 MB |
| Faster R-CNN (ResNet-50 + FPN) | Two-stage | 41.8 M | 167 MB |

**Shared training config:**
- Input resolution: 640 × 640
- Optimizer: AdamW + cosine LR schedule
- Pretrained weights: COCO
- Augmentation: RandomHorizontalFlip + ColorJitter (Mosaic additionally applied to YOLOv8)

---

## XAI Analysis

Grad-CAM (Faster R-CNN) and EigenCAM (YOLOv8s) reveal distinct attention patterns:

- **Faster R-CNN** attends to localized, fine-grained regions → more detections per image, higher recall — suited for tasks where missing objects is costly
- **YOLOv8s** relies on broader global context → fewer, cleaner detections with higher precision — suited for real-time or resource-constrained applications

---

## Project Structure

```
.
├── src/
│   ├── config.py            # Paths, class names, hyperparameters
│   ├── dataset.py           # Open Images dataset loader (Faster R-CNN format)
│   ├── yolo_converter.py    # Converts annotations to YOLO format
│   ├── augmentations.py     # RandomHorizontalFlip, ColorJitter transforms
│   ├── metrics.py           # mAP, precision, recall, F1 computation
│   └── utils.py             # Shared utilities
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_faster_rcnn_experiments.ipynb
│   ├── 03_yolo_experiments.ipynb
│   ├── 04_comparison_and_analysis.ipynb
│   └── 05_xai_analysis.ipynb
├── app/
│   └── streamlit_app.py     # Interactive demo
├── data/                    # Not tracked by git
│   ├── openimages_v7_30cls/
│   └── yolo_format/
└── requirements.txt
```

---

## Setup

```bash
conda create -n Object_Detection python=3.10 -y
conda activate Object_Detection
pip install -r requirements.txt
python -m ipykernel install --user --name Object_Detection --display-name "Object_Detection"
```

> **CUDA 12.8 users:** `requirements.txt` may install the CPU version of PyTorch. Replace it after installation:
> ```bash
> pip uninstall torch torchvision torchaudio -y
> pip cache purge
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
> ```

---

## Run Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

---

## Notebooks

| Notebook | Description |
|---|---|
| `01_data_preprocessing` | Download & convert Open Images annotations |
| `02_faster_rcnn_experiments` | Train Faster R-CNN — baseline vs augmentation |
| `03_yolo_experiments` | Train and evaluate YOLOv8s |
| `04_comparison_and_analysis` | Side-by-side metrics comparison |
| `05_xai_analysis` | Grad-CAM / EigenCAM visualizations |