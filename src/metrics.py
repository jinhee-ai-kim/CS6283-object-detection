"""
metrics.py — mAP and related detection metrics.

Primary metric : mAP@0.5:0.95 (COCO standard).
Extra metrics  : Precision, Recall, F1  (conf >= 0.5, IoU >= 0.5).
"""

import torch
from torchmetrics.detection import MeanAveragePrecision


# ─── Public API ───────────────────────────────────────────────────────────────


def compute_map(predictions, targets, num_classes=None, iou_threshold=0.5):
    """
    Compute mAP and related metrics.
    """
    metric_coco = MeanAveragePrecision(class_metrics=True)
    metric_coco.update(predictions, targets)
    result_coco = metric_coco.compute()

    ap_arr = result_coco.get("map_per_class", torch.tensor([]))
    ap_per_class = {
        int(i + 1): float(ap_arr[i])
        for i in range(len(ap_arr))
        if float(ap_arr[i]) >= 0  # -1 means no ground truth for this class
    }

    prec, rec, f1 = _compute_prf1(predictions, targets, iou_threshold=iou_threshold)

    return {
        "map": float(result_coco["map"]),
        "ap_per_class": ap_per_class,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


# ─── P / R / F1 helper ────────────────────────────────────────────────────────


def _compute_prf1(predictions, targets, iou_threshold=0.5, conf_threshold=0.5):
    """Compute Precision, Recall, F1 at fixed confidence and IoU thresholds."""
    tp = fp = fn = 0

    for pred, gt in zip(predictions, targets):
        keep = pred["scores"] >= conf_threshold
        pred_boxes = pred["boxes"][keep]
        pred_labels = pred["labels"][keep]
        gt_boxes = gt["boxes"]
        gt_labels = gt["labels"]

        if len(pred_boxes) == 0:
            fn += len(gt_boxes)
            continue
        if len(gt_boxes) == 0:
            fp += len(pred_boxes)
            continue

        iou_matrix = _box_iou(pred_boxes, gt_boxes)  # [N, M]
        matched_gt = set()

        for i, pl in enumerate(pred_labels):
            best_iou, best_j = 0.0, -1
            for j, gl in enumerate(gt_labels):
                if j in matched_gt or gl != pl:
                    continue
                iou_val = iou_matrix[i, j].item()
                if iou_val > best_iou:
                    best_iou, best_j = iou_val, j
            if best_iou >= iou_threshold and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1

        fn += len(gt_boxes) - len(matched_gt)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(prec, 6), round(rec, 6), round(f1, 6)


def _box_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Vectorized IoU: [N,4] vs [M,4] -> [N,M]."""
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = torch.max(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = torch.max(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = torch.min(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = torch.min(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-6)
