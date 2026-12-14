"""Input checks before recognition. Each failed check gives a reason shown to the user."""
import io

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps, UnidentifiedImageError

try:  # iPhone photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "BMP", "MPO", "TIFF"}


class BadImage(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def decode(data: bytes) -> np.ndarray:
    """bytes -> upright RGB array. Raises BadImage with a user-facing reason."""
    cfg = settings.MUDRA
    if not data:
        raise BadImage("The file is empty.")
    if len(data) > cfg["MAX_UPLOAD_BYTES"]:
        raise BadImage(f"The file is larger than {cfg['MAX_UPLOAD_BYTES'] // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img = ImageOps.exif_transpose(img)  # phone photos are stored sideways with a rotation tag
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise BadImage("This file isn't a readable image. Upload a JPEG, PNG, WebP or HEIC photo.")
    if fmt not in ALLOWED_FORMATS:
        raise BadImage(f"Unsupported image format ({fmt}). Upload a JPEG, PNG, WebP or HEIC photo.")
    return np.asarray(img)


def measure(rgb: np.ndarray) -> dict:
    import cv2
    h, w = rgb.shape[:2]
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = 512 / max(h, w)
    small = cv2.resize(grey, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return {
        "width": int(w), "height": int(h),
        "brightness": round(float(grey.mean()), 1),
        # stage photos have dark backgrounds, so judge exposure by the bright and dark ends, not just the mean
        "p95": round(float(np.percentile(small, 95)), 1), "p05": round(float(np.percentile(small, 5)), 1),
        "contrast": round(float(grey.std()), 1),
        # variance of the Laplacian at a fixed working size: low = few sharp edges = blurry
        "sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 1),
    }


def check(rgb: np.ndarray) -> tuple[dict, list]:
    """-> (measurements, reasons). An empty reasons list means the photo is fine to analyse."""
    cfg = settings.MUDRA
    m = measure(rgb)
    reasons = []
    if min(m["width"], m["height"]) < cfg["MIN_SHORT_SIDE"]:
        reasons.append(f"Resolution too low ({m['width']}x{m['height']} px). Use a photo at least "
                       f"{cfg['MIN_SHORT_SIDE']} px on the short side.")
    exposure_ok = False
    if m["p95"] < cfg["MIN_BRIGHTNESS"]:
        reasons.append(f"Too dark: even the brightest parts are dim (brightness {m['brightness']:.0f} of 255). "
                       "Retake it in better light.")
    elif m["p05"] > cfg["MAX_BRIGHTNESS"]:
        reasons.append(f"Overexposed: even the darkest parts are washed out (brightness {m['brightness']:.0f} of 255). "
                       "Retake it with less light.")
    elif m["contrast"] < 12:
        reasons.append("The image is almost blank (very low contrast).")
    else:
        exposure_ok = True
    if exposure_ok and m["sharpness"] < cfg["MIN_SHARPNESS"]:
        reasons.append(f"Too blurry (sharpness {m['sharpness']:.0f}, need at least {cfg['MIN_SHARPNESS']:.0f}). "
                       "Hold the camera steady and focus on the hands.")
    return m, reasons
