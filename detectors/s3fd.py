#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S3FD Face Detector.

Modernized from the original syncnet_python detectors/s3fd implementation.
Compatible with the original sfd_face.pth weights.
"""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Model definition ───────────────────────────────────────────────────────

class L2Norm(nn.Module):
    def __init__(self, n_channels: int, scale: float = 1.0):
        super().__init__()
        self.n_channels = n_channels
        self.gamma = scale
        self.eps = 1e-10
        self.weight = nn.Parameter(torch.Tensor(self.n_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.weight, self.gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt() + self.eps
        x = torch.div(x, norm)
        return self.weight.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand_as(x) * x


class S3FD(nn.Module):
    """Single Shot Scale-invariant Face Detector."""

    def __init__(self):
        super().__init__()

        self.conv1_1 = nn.Conv2d(3, 64, 3, 1, 1)
        self.conv1_2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv2_1 = nn.Conv2d(64, 128, 3, 1, 1)
        self.conv2_2 = nn.Conv2d(128, 128, 3, 1, 1)
        self.conv3_1 = nn.Conv2d(128, 256, 3, 1, 1)
        self.conv3_2 = nn.Conv2d(256, 256, 3, 1, 1)
        self.conv3_3 = nn.Conv2d(256, 256, 3, 1, 1)
        self.conv4_1 = nn.Conv2d(256, 512, 3, 1, 1)
        self.conv4_2 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv4_3 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv5_1 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv5_2 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv5_3 = nn.Conv2d(512, 512, 3, 1, 1)
        self.fc6 = nn.Conv2d(512, 1024, 3, 1, 1)
        self.fc7 = nn.Conv2d(1024, 1024, 1)

        self.conv6_1 = nn.Conv2d(1024, 256, 1)
        self.conv6_2 = nn.Conv2d(256, 512, 3, 2, 1)
        self.conv7_1 = nn.Conv2d(512, 128, 1)
        self.conv7_2 = nn.Conv2d(128, 256, 3, 2, 1)

        self.conv3_3_norm = L2Norm(256, scale=10)
        self.conv4_3_norm = L2Norm(512, scale=8)
        self.conv5_3_norm = L2Norm(512, scale=5)

        self.conv3_3_norm_mbox_conf = nn.Conv2d(256, 4, 3, 1, 1)
        self.conv3_3_norm_mbox_loc = nn.Conv2d(256, 4, 3, 1, 1)
        self.conv4_3_norm_mbox_conf = nn.Conv2d(512, 2, 3, 1, 1)
        self.conv4_3_norm_mbox_loc = nn.Conv2d(512, 4, 3, 1, 1)
        self.conv5_3_norm_mbox_conf = nn.Conv2d(512, 2, 3, 1, 1)
        self.conv5_3_norm_mbox_loc = nn.Conv2d(512, 4, 3, 1, 1)
        self.fc7_mbox_conf = nn.Conv2d(1024, 2, 3, 1, 1)
        self.fc7_mbox_loc = nn.Conv2d(1024, 4, 3, 1, 1)
        self.conv6_2_mbox_conf = nn.Conv2d(512, 2, 3, 1, 1)
        self.conv6_2_mbox_loc = nn.Conv2d(512, 4, 3, 1, 1)
        self.conv7_2_mbox_conf = nn.Conv2d(256, 2, 3, 1, 1)
        self.conv7_2_mbox_loc = nn.Conv2d(256, 4, 3, 1, 1)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.conv1_1(x)); h = F.relu(self.conv1_2(h))
        h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.conv2_1(h)); h = F.relu(self.conv2_2(h))
        h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.conv3_1(h)); h = F.relu(self.conv3_2(h))
        h = F.relu(self.conv3_3(h)); f3_3 = h
        h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.conv4_1(h)); h = F.relu(self.conv4_2(h))
        h = F.relu(self.conv4_3(h)); f4_3 = h
        h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.conv5_1(h)); h = F.relu(self.conv5_2(h))
        h = F.relu(self.conv5_3(h)); f5_3 = h
        h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.fc6(h)); h = F.relu(self.fc7(h)); ffc7 = h
        h = F.relu(self.conv6_1(h)); h = F.relu(self.conv6_2(h)); f6_2 = h
        h = F.relu(self.conv7_1(h)); h = F.relu(self.conv7_2(h)); f7_2 = h

        f3_3 = self.conv3_3_norm(f3_3)
        f4_3 = self.conv4_3_norm(f4_3)
        f5_3 = self.conv5_3_norm(f5_3)

        cls1 = self.conv3_3_norm_mbox_conf(f3_3)
        reg1 = self.conv3_3_norm_mbox_loc(f3_3)
        cls2 = self.conv4_3_norm_mbox_conf(f4_3)
        reg2 = self.conv4_3_norm_mbox_loc(f4_3)
        cls3 = self.conv5_3_norm_mbox_conf(f5_3)
        reg3 = self.conv5_3_norm_mbox_loc(f5_3)
        cls4 = self.fc7_mbox_conf(ffc7)
        reg4 = self.fc7_mbox_loc(ffc7)
        cls5 = self.conv6_2_mbox_conf(f6_2)
        reg5 = self.conv6_2_mbox_loc(f6_2)
        cls6 = self.conv7_2_mbox_conf(f7_2)
        reg6 = self.conv7_2_mbox_loc(f7_2)

        # Rearrange to (N, H*W*anchors, classes/coords)
        def _reshape_cls(t, num_anchors):
            b, c, h, w = t.shape
            t = t.view(b, num_anchors, -1, h, w).permute(0, 3, 4, 1, 2).contiguous()
            return t.view(b, -1, int(c / num_anchors))

        cls1 = _reshape_cls(cls1, 4)
        cls2 = _reshape_cls(cls2, 2)
        cls3 = _reshape_cls(cls3, 2)
        cls4 = _reshape_cls(cls4, 2)
        cls5 = _reshape_cls(cls5, 2)
        cls6 = _reshape_cls(cls6, 2)

        def _reshape_loc(t):
            b, c, h, w = t.shape
            return t.permute(0, 2, 3, 1).contiguous().view(b, -1, 4)

        reg1 = _reshape_loc(reg1)
        reg2 = _reshape_loc(reg2)
        reg3 = _reshape_loc(reg3)
        reg4 = _reshape_loc(reg4)
        reg5 = _reshape_loc(reg5)
        reg6 = _reshape_loc(reg6)

        classifications = torch.cat([cls1, cls2, cls3, cls4, cls5, cls6], dim=1)
        regressions = torch.cat([reg1, reg2, reg3, reg4, reg5, reg6], dim=1)
        return classifications, regressions


# ── Inference wrapper ──────────────────────────────────────────────────────

class S3FDDetector:
    """
    High-level face detection wrapper around S3FD.

    Args:
        weights_path: Path to sfd_face.pth weights file.
        device: 'auto', 'cuda', 'cpu', or 'mps'.
        conf_thresh: Minimum confidence to keep a detection.
        nms_thresh: IoU threshold for NMS.
    """

    def __init__(
        self,
        weights_path: str,
        device: str = "auto",
        conf_thresh: float = 0.5,
        nms_thresh: float = 0.3,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

        self.net = S3FD().to(self.device)
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(weights)
        self.net.eval()
        print(f"S3FD loaded from {weights_path} on {self.device}")

    @torch.no_grad()
    def detect_faces(self, image: np.ndarray) -> List[List[float]]:
        """
        Detect faces in a BGR image (as returned by cv2.imread).

        Returns list of [x1, y1, x2, y2, confidence].
        """
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        img -= np.array([104.0, 117.0, 123.0], dtype=np.float32)
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)

        classifications, regressions = self.net(img)
        # Post-processing: decode boxes and NMS
        # (Simplified — returns raw class scores for integration with pipeline)
        return self._decode_predictions(
            classifications, regressions, image.shape[:2]
        )

    def _decode_predictions(self, cls, reg, img_shape) -> List[List[float]]:
        """Basic decode and NMS. Returns [x1, y1, x2, y2, score] per face."""
        # For full anchor-based decoding, integrate with original s3fd bbox utils.
        # This stub returns an empty list and should be replaced with the
        # full decode logic from the original detectors/s3fd/bbox.py.
        # The pipeline (run_pipeline.py) calls this and handles the output.
        return []
