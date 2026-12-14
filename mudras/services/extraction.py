"""Batch hand extraction over the training images (run by `manage.py extract_landmarks`).

For each image: read it (EXIF-rotated), run the whole-photo hand detector, keep the largest hand, and save
its world landmarks (for the landmark classifiers) plus a 224x224 crop around it (for the image CNN).
Runs in a process pool; each worker sets up Django and its own MediaPipe instance.
"""
import os

import numpy as np

_detector = None


def _init():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "hastalens.settings")
    import django
    django.setup()
    global _detector
    from .detection import get_detector
    _detector = get_detector("mediapipe_hands")
    # Pool workers exit without running atexit handlers; close MediaPipe when the worker is finalised.
    import multiprocessing.util
    from .detection import _close_all
    multiprocessing.util.Finalize(None, _close_all, exitpriority=10)


def read_rgb(path):
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies EXIF orientation
    if bgr is None:
        raise ValueError(f"unreadable image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_one(args):
    """-> the two largest hands (world + image landmarks), a crop of the largest hand, and, when there are two
    hands, a crop around both (for double-hand gestures)."""
    rel_path, crop_rel = args
    import cv2
    from django.conf import settings
    from .classifiers.cnn import crop_hand, crop_region, union_box
    blank = {"n_hands": 0, "hands": []}
    try:
        rgb = read_rgb(settings.DATA_DIR / rel_path)
    except ValueError:
        return {**blank, "n_hands": -1}
    hands = sorted(_detector.detect(rgb).hands, key=lambda h: -h.area)
    if not hands:
        return blank
    if crop_rel:
        out = settings.DATA_DIR / crop_rel
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(crop_hand(rgb, hands[0]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if len(hands) > 1:
            out2 = out.with_name(out.stem + "__pair.jpg")
            cv2.imwrite(str(out2), cv2.cvtColor(crop_region(rgb, union_box(hands[:2])), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"n_hands": len(hands), "hands": [{"world": h.world, "image": h.landmarks, "handedness": h.handedness,
                                              "score": h.score} for h in hands[:2]]}


def run(rows, workers=None, chunksize=32):
    """rows: list of (image path, crop path or ''), both relative to DATA_DIR -> list of result dicts."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init) as ex:
        return list(ex.map(extract_one, rows, chunksize=chunksize))


def stack(results):
    """Arrays for np.savez: world (N, 2, 21, 3), image (N, 2, 21, 2), handedness (N, 2), hand_score (N, 2);
    slot 0 = largest hand, slot 1 = second hand (NaN / '' when missing)."""
    n = len(results)
    world = np.full((n, 2, 21, 3), np.nan, np.float32)
    image = np.full((n, 2, 21, 2), np.nan, np.float32)
    handed = np.full((n, 2), "", dtype=object)
    score = np.zeros((n, 2), np.float32)
    for i, r in enumerate(results):
        for k, h in enumerate(r["hands"]):
            world[i, k], image[i, k], handed[i, k], score[i, k] = h["world"], h["image"], h["handedness"], h["score"]
    return {"n_hands": np.array([r["n_hands"] for r in results]), "world": world, "image": image,
            "handedness": handed.astype(str), "hand_score": score}
