"""Image classifier: MobileNetV3-Large (ImageNet-pretrained, torchvision) fine-tuned on hand crops.

The crop is a square around the detected hand landmarks (Hand.crop_box), so it shares the detector with the
landmark models; only the last stage differs. torch is imported lazily: the app runs without it if this model
isn't selected.
"""
import json

import numpy as np

from .base import MudraClassifier, NotTrained

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_model(n_classes, pretrained=True):
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
    m = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def union_box(hands):
    boxes = np.array([h.box for h in hands])
    return (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())


def crop_region(rgb, box, size=SIZE, margin=0.35):
    """Square crop around a box (hand or hand pair), padded with black where it runs off the photo,
    resized to size x size."""
    import cv2
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0, 8) * (0.5 + margin)
    X0, Y0, X1, Y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    pad = max(0, -X0, -Y0, X1 - w, Y1 - h)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        X0, Y0, X1, Y1 = X0 + pad, Y0 + pad, X1 + pad, Y1 + pad
    crop = rgb[Y0:Y1, X0:X1]
    if crop.size == 0:
        crop = np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def crop_hand(rgb, hand, size=SIZE):
    return crop_region(rgb, hand.box, size)


def to_tensor_batch(crops):
    import torch
    x = (np.stack(crops).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


class MobileNetV3Classifier(MudraClassifier):
    name = "cnn_mobilenetv3"
    kind = "image"
    about = ("MobileNetV3-Large image CNN (ImageNet-pretrained, fine-tuned) on a square crop around the "
             "detected hand, or around both hands for double-hand (samyuta) gestures. Predicts single- and "
             "double-hand classes in one model.")

    def __init__(self):
        self.model = None

    def load(self):
        p = self.dir / "model.pt"
        if not p.exists():
            raise NotTrained(self.name)
        import torch
        meta = json.loads((self.dir / "meta.json").read_text())
        self.classes = meta["classes"]
        self.model = build_model(len(self.classes), pretrained=False)
        self.model.load_state_dict(torch.load(p, map_location="cpu"))
        self.model.eval()

    def predict_single(self, hands, rgb):
        """One row per hand (single-hand crops)."""
        return self.predict_regions([h.box for h in hands], rgb)

    def predict_pair(self, a, b, rgb):
        return self.predict_regions([union_box([a, b])], rgb)[0]

    def predict_regions(self, boxes, rgb):
        """One row per box; a box may cover a hand pair (samyuta)."""
        if not boxes:
            return np.zeros((0, len(self.classes)))
        import torch
        with torch.no_grad():
            logits = self.model(to_tensor_batch([crop_region(rgb, b) for b in boxes]))
            return torch.softmax(logits, 1).numpy()
