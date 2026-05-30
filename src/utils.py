"""
utils.py — Training loop, evaluation, checkpoint, and result logging utilities.
"""

import os
import time
import torch


# ─── Training ─────────────────────────────────────────────────────────────────


def train_one_epoch(model, optimizer, loader, device, epoch, print_freq=5, scaler=None):
    """
    Train the model for one epoch and return the average loss.
    """
    model.train()
    running_loss = 0.0
    n_batches = 0
    use_amp = scaler is not None

    for i, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())

        optimizer.zero_grad()
        if use_amp:
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        batch_loss = losses.item()
        running_loss += batch_loss
        n_batches += 1

        if (i + 1) % print_freq == 0:
            avg_so_far = running_loss / n_batches
            breakdown = "  ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(
                f"  [Epoch {epoch}][{i+1}/{len(loader)}]  loss={batch_loss:.4f}  (avg={avg_so_far:.4f})  ({breakdown})"
            )

    return running_loss / max(n_batches, 1)


# ─── Evaluation ───────────────────────────────────────────────────────────────


@torch.no_grad()
def run_inference(model, loader, device, score_thresh=0.05):
    """
    Run the model in eval mode and collect predictions and ground truths.
    """
    model.eval()
    predictions = []
    gt_targets = []
    total_time = 0.0
    n_images = 0
    warmed_up = False

    for images, targets in loader:
        images_gpu = [img.to(device) for img in images]

        if not warmed_up:
            # Warmup: one untimed forward pass to initialize CUDA kernels
            _ = model(images_gpu)
            if images_gpu[0].is_cuda:
                torch.cuda.synchronize()
            warmed_up = True

        if images_gpu[0].is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = model(images_gpu)
        if images_gpu[0].is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        total_time += t1 - t0
        n_images += len(images)

        for pred, gt in zip(outs, targets):
            keep = pred["scores"] >= score_thresh
            predictions.append(
                {
                    "boxes": pred["boxes"][keep].cpu(),
                    "scores": pred["scores"][keep].cpu(),
                    "labels": pred["labels"][keep].cpu(),
                }
            )
            gt_targets.append(
                {
                    "boxes": gt["boxes"].cpu(),
                    "labels": gt["labels"].cpu(),
                }
            )

    avg_time_ms = (total_time / max(n_images, 1)) * 1000.0
    return predictions, gt_targets, avg_time_ms


# ─── Checkpoint ───────────────────────────────────────────────────────────────


def save_checkpoint(model, optimizer, epoch, path, extra=None):
    """Save model and optimizer state to a file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    torch.save(state, path)
    print(f"  Checkpoint saved -> {path}")


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    """Load model (and optionally optimizer) state from a checkpoint file."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch = ckpt.get("epoch", 0)
    print(f"  Checkpoint loaded <- {path}  (epoch {epoch})")
    return epoch


# ─── Results ──────────────────────────────────────────────────────────────────


def print_results_table(results: dict):
    """
    Print experiment results as a formatted table.
    """
    headers = [
        "Experiment",
        "mAP@0.5:0.95",
        "Speed (ms/img)",
        "Epochs (act/max)",
        "Best Epoch",
    ]
    rows = []
    for name, r in results.items():
        max_ep = r.get("epochs", "?")
        actual_ep = r.get("actual_epochs", None)
        ep_str = f"{actual_ep}/{max_ep}" if actual_ep is not None else str(max_ep)
        rows.append(
            [
                name,
                f"{r.get('map', 0.0):.4f}",
                f"{r.get('avg_time_ms', -1.0):.1f}",
                ep_str,
                str(r.get("best_epoch", "?")),
            ]
        )

    col_w = [
        max(len(headers[i]), max((len(row[i]) for row in rows), default=0))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in col_w) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in col_w) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)


def format_per_class_table(ap_dicts: dict, idx_to_class: dict) -> str:
    """
    Return a string table comparing per-class AP across multiple experiments.
    """
    exp_names = list(ap_dicts.keys())
    # Keys may be str (from JSON) or int (from memory) — normalize to int
    all_cls = sorted(set(int(c) for d in ap_dicts.values() for c in d.keys()))

    col_w_cls = max(
        len("Class"),
        max((len(idx_to_class.get(c, str(c))) for c in all_cls), default=5),
    )
    col_w_exp = max(10, max((len(n) for n in exp_names), default=10))

    header = f"{'Class':<{col_w_cls}}" + "".join(
        f"  {n:>{col_w_exp}}" for n in exp_names
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]

    for c in all_cls:
        cls_name = idx_to_class.get(c, f"cls_{c}")
        row = f"{cls_name:<{col_w_cls}}"
        for name in exp_names:
            ap = ap_dicts[name].get(c, ap_dicts[name].get(str(c), float("nan")))
            row += f"  {ap:>{col_w_exp}.4f}" if ap == ap else f"  {'N/A':>{col_w_exp}}"
        lines.append(row)

    lines.append(sep)
    return "\n".join(lines)
