"""Metrics for thin-road segmentation.

Relaxed precision/recall/F1 (a pixel is correct if within `tol` px of a
true road), exact IoU for reference, and estimated road length (km).
"""
import torch
import torch.nn.functional as F


def _dilate(x, r):
    if r <= 0:
        return x
    return F.max_pool2d(x, 2 * r + 1, 1, r)


@torch.no_grad()
def relaxed_scores(pred, target, tol=1, eps=1e-6):
    """pred/target: binary tensors (B, 1, H, W). Returns precision/recall/F1."""
    pred = pred.float()
    target = target.float()
    tp_pred = (pred * _dilate(target, tol)).sum()
    tp_true = (target * _dilate(pred, tol)).sum()
    precision = (tp_pred + eps) / (pred.sum() + eps)
    recall = (tp_true + eps) / (target.sum() + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return float(precision), float(recall), float(f1)


@torch.no_grad()
def exact_iou(pred, target, eps=1e-6):
    pred = pred.bool()
    target = target.bool()
    inter = (pred & target).sum().item()
    union = (pred | target).sum().item()
    return (inter + eps) / (union + eps)


@torch.no_grad()
def length_km(mask, res_m=10.0):
    """Rough road length from a binary mask: road pixels / width * pixel size.

    Assumes ~3 px wide roads at 10 m, i.e. each road pixel is worth about
    res_m / 3 of centreline length.
    """
    return float(mask.sum()) * res_m / 3.0 / 1000.0
