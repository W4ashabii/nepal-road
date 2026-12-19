"""Losses for thin-road segmentation.

Ladder from the working document:
  1. BCE(pos_weight) + Dice          -> first working baseline
  2. + focal term
  3. + clDice (centerline Dice)

All terms take logits (B, 1, H, W) and a binary target (B, 1, H, W).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(2, 3)) + eps
    den = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps
    return 1 - (num / den).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return loss.mean()


def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, 3, 1, 1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, n_iter=10):
    """Differentiable morphological skeleton (clDice paper, eq. 3)."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(n_iter):
        img1 = soft_open(img1)
        skel = skel + F.relu(img1 - img1 * skel)
    return skel


def cl_dice_loss(logits, target, n_iter=10, eps=1.0):
    prob = torch.sigmoid(logits)
    skel_pred = soft_skel(prob, n_iter)
    skel_true = soft_skel(target, n_iter)
    t_prec = ((skel_pred * target).sum(dim=(2, 3)) + eps) / (skel_pred.sum(dim=(2, 3)) + eps)
    t_sens = ((skel_true * prob).sum(dim=(2, 3)) + eps) / (skel_true.sum(dim=(2, 3)) + eps)
    cl = 2 * t_prec * t_sens / (t_prec + t_sens + 1e-6)
    return 1 - cl.mean()


class RoadLoss(nn.Module):
    """BCE(pos_weight) + Dice [+ Focal] [+ clDice]."""

    def __init__(self, pos_weight=5.0, w_bce=1.0, w_dice=1.0, w_focal=0.0,
                 w_cldice=0.0, cldice_iter=10):
        super().__init__()
        self.pos_weight = pos_weight
        self.w = dict(bce=w_bce, dice=w_dice, focal=w_focal, cldice=w_cldice)
        self.focal = FocalLoss()
        self.cldice_iter = cldice_iter

    def forward(self, logits, target):
        loss = 0.0
        parts = {}
        if self.w["bce"]:
            pw = torch.tensor([self.pos_weight], device=logits.device)
            parts["bce"] = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pw)
        if self.w["dice"]:
            parts["dice"] = dice_loss(logits, target)
        if self.w["focal"]:
            parts["focal"] = self.focal(logits, target)
        if self.w["cldice"]:
            parts["cldice"] = cl_dice_loss(logits, target, self.cldice_iter)
        for k, v in parts.items():
            loss = loss + self.w[k] * v
        return loss, {k: float(v.detach()) for k, v in parts.items()}
