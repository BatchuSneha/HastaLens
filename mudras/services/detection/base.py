from dataclasses import dataclass, field

import numpy as np


@dataclass
class Hand:
    landmarks: np.ndarray        # (21, 2) x, y in original-image pixels
    world: np.ndarray            # (21, 3) MediaPipe world landmarks (metres, hand-centred)
    handedness: str = ""         # "Left" / "Right" as reported by the detector (mirror-image convention)
    score: float = 0.0
    source: str = "full"         # "full" = whole photo, "pose_crop" = crop around a pose wrist
    extra: dict = field(default_factory=dict)

    @property
    def box(self):
        x, y = self.landmarks[:, 0], self.landmarks[:, 1]
        return (float(x.min()), float(y.min()), float(x.max()), float(y.max()))

    @property
    def size_px(self):
        x0, y0, x1, y1 = self.box
        return max(x1 - x0, y1 - y0)

    @property
    def area(self):
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * (y1 - y0)

    def crop_box(self, img_w, img_h, margin=0.35):
        """Square box around the hand with a margin, clipped to the image (for crops / image classifiers)."""
        x0, y0, x1, y1 = self.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * (0.5 + margin)
        return (int(max(0, cx - half)), int(max(0, cy - half)), int(min(img_w, cx + half)), int(min(img_h, cy + half)))


@dataclass
class Detection:
    hands: list                  # list[Hand], sorted left to right
    pose: np.ndarray | None = None   # (33, 3) x, y in original px + visibility, when a body was found
    notes: list = field(default_factory=list)  # human-readable steps for the reasoning panel


class HandDetector:
    name = "base"

    def detect(self, rgb: np.ndarray) -> Detection:
        """rgb: (H, W, 3) uint8, already EXIF-rotated."""
        raise NotImplementedError


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def is_duplicate(a, b, thresh=0.3):
    """With a low detection threshold MediaPipe sometimes returns the same hand twice. Two real hands can
    overlap too (joined palms in Anjali), so overlapping boxes count as a duplicate only when the detector
    says both are the same hand side, or when they overlap almost completely."""
    o = iou(a.box, b.box)
    return o >= 0.75 or (o >= thresh and a.handedness == b.handedness)


def dedupe(hands, thresh=0.3):
    """Drop duplicate detections of the same hand, keeping the larger copy."""
    keep = []
    for h in sorted(hands, key=lambda h: -h.area):
        if not any(is_duplicate(h, k, thresh) for k in keep):
            keep.append(h)
    return sorted(keep, key=lambda h: h.box[0])
