"""MediaPipe Hand Landmarker (and Pose Landmarker for full-body photos).

Settings were chosen in the earlier Natya_Analysis work on 500 Kaggle images:
  - shrink so the long side is at most 1280 px
  - min detection/presence confidence 0.15
  - if no hand is found, retry with a black border of 0.5 x long side (the palm detector misses hands that
    fill the frame; the border fixes ~95% of those misses)
"""
import threading

import cv2
import numpy as np
from django.conf import settings

from .base import Detection, Hand, HandDetector, dedupe

MAX_SIDE = 1280
PADS = (0.0, 0.5)
MIN_CONF = 0.15
MAX_HANDS = 4
# Pose landmark ids: wrist, pinky knuckle, index knuckle, thumb for each side
POSE_HAND = {"left": (15, 17, 19, 21), "right": (16, 18, 20, 22)}


def _model_path(name):
    return str(settings.DATA_DIR / "models" / "mediapipe" / name)


class MediaPipeHands(HandDetector):
    name = "mediapipe_hands"

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        self._lock = threading.Lock()  # MediaPipe task objects are not thread-safe; runserver is threaded
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path("hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_hands=MAX_HANDS,
            min_hand_detection_confidence=MIN_CONF, min_hand_presence_confidence=MIN_CONF))

    def close(self):
        for attr in ("_hands", "_pose"):
            task = getattr(self, attr, None)
            if task is not None:
                task.close()
                setattr(self, attr, None)

    # -- core: run the landmarker on an image region, map landmarks back to original pixels ------------
    def _run(self, rgb, offset=(0, 0), pads=PADS, source="full"):
        import mediapipe as mp
        h, w = rgb.shape[:2]
        s = min(1.0, MAX_SIDE / max(h, w))
        small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        for frac in pads:
            pad = round(frac * max(small.shape[:2]))
            img = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            with self._lock:
                r = self._hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
            if r.hand_landmarks:
                break
        H, W = img.shape[:2]
        hands = []
        for k, lms in enumerate(r.hand_landmarks):
            pts = np.array([[(l.x * W - pad) / s + offset[0], (l.y * H - pad) / s + offset[1]] for l in lms],
                           dtype=np.float32)
            world = np.array([[l.x, l.y, l.z] for l in r.hand_world_landmarks[k]], dtype=np.float32)
            cat = r.handedness[k][0]
            hands.append(Hand(pts, world, cat.category_name, float(cat.score), source,
                              {"pad": frac, "scale": s}))
        return hands

    def detect(self, rgb):
        hands = dedupe(self._run(rgb))
        notes = [f"Hand Landmarker found {len(hands)} hand(s) in the photo."]
        if hands and any(h.extra["pad"] for h in hands):
            notes.append("No hand was found at first; a black border was added around the photo, which helps "
                         "the detector with close-up shots.")
        return Detection(hands, None, notes)


class MediaPipeHandsWithPose(MediaPipeHands):
    """Adds a body-pose pass for full dance photos: find the dancer's wrists, crop an enlarged square around
    each hand and run the hand landmarker on the crop. Small hands in full-stage photos are often missed or
    badly fitted on the whole image."""
    name = "mediapipe_hands_pose"

    def __init__(self):
        super().__init__()
        from mediapipe.tasks.python import BaseOptions, vision
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path("pose_landmarker_full.task")),
            running_mode=vision.RunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=0.5))

    def _pose_points(self, rgb):
        import mediapipe as mp
        h, w = rgb.shape[:2]
        s = min(1.0, MAX_SIDE / max(h, w))
        small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        with self._lock:
            r = self._pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
        if not r.pose_landmarks:
            return None
        lms = r.pose_landmarks[0]
        return np.array([[l.x * w, l.y * h, l.visibility] for l in lms], dtype=np.float32)

    def detect(self, rgb):
        h, w = rgb.shape[:2]
        found = dedupe(self._run(rgb))
        notes = [f"Hand Landmarker found {len(found)} hand(s) in the whole photo."]
        pose = self._pose_points(rgb)
        # A body is "visible" when shoulders and hips are; then the photo is a dance pose, not a hand close-up.
        body = pose is not None and np.mean(pose[[11, 12, 23, 24], 2]) > 0.5
        small = [hd for hd in found if hd.size_px < 2.5 * settings.MUDRA["SMALL_HAND_PX"]]
        if body and (not found or small or len(found) < 2):
            notes.append("A dancer's body was found (pose detection), so the hands were looked for again in "
                         "enlarged crops around each wrist.")
            crops = []
            for side, (wr, pk, ix, th) in POSE_HAND.items():
                if pose[wr, 2] < 0.3:
                    continue
                pts = pose[[wr, pk, ix, th], :2]
                c = pts.mean(0)
                span = max(np.linalg.norm(pose[wr, :2] - pose[ix, :2]) * 3.2,
                           0.06 * np.hypot(h, w),
                           np.linalg.norm(pose[wr, :2] - pose[wr - 2, :2]) * 0.9)  # forearm length (elbow = wr-2)
                x0, y0 = int(max(0, c[0] - span)), int(max(0, c[1] - span))
                x1, y1 = int(min(w, c[0] + span)), int(min(h, c[1] + span))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop = rgb[y0:y1, x0:x1]
                up = max(1.0, 448 / max(crop.shape[:2]))
                if up > 1:
                    crop = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                for hd in self._run(crop, pads=PADS, source="pose_crop"):
                    hd.landmarks = (hd.landmarks / up) + np.array([x0, y0], dtype=np.float32)
                    hd.extra["pose_side"] = side
                    crops.append(hd)
            if crops:
                notes.append(f"Hand detection in the wrist crops found {len(crops)} hand(s).")
            # crop detections are better fitted (more pixels), so they win over overlapping whole-photo ones
            found = dedupe(crops + found)
        return Detection(found, pose if body else None, notes)
