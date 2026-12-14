"""Hand detectors (plug-and-play). Each turns an RGB image into a list of Hand objects with landmarks in
original-image pixels. Register new detectors in REGISTRY; pick one with settings.MUDRA["DETECTOR"]."""
import atexit

from .base import Detection, Hand, HandDetector, iou  # noqa: F401
from .mediapipe_hands import MediaPipeHands, MediaPipeHandsWithPose

REGISTRY = {
    "mediapipe_hands": MediaPipeHands,              # whole-image Hand Landmarker (+ black-border retry)
    "mediapipe_hands_pose": MediaPipeHandsWithPose,  # + Pose Landmarker wrist crops for full-body dance photos
}
DESCRIPTIONS = {
    "mediapipe_hands": "MediaPipe Hand Landmarker on the whole photo, retrying with a black border for close-ups.",
    "mediapipe_hands_pose": "MediaPipe Hand Landmarker, plus MediaPipe Pose to find the wrists in full-body photos "
                            "and re-run hand detection on an enlarged crop around each hand.",
}
_instances = {}


@atexit.register
def _close_all():
    """Close MediaPipe tasks before interpreter shutdown (otherwise their __del__ prints a TypeError)."""
    for d in _instances.values():
        close = getattr(d, "close", None)
        if close:
            close()
    _instances.clear()


def get_detector(name: str) -> HandDetector:
    if name not in REGISTRY:
        raise KeyError(f"unknown detector {name!r}; choose from {sorted(REGISTRY)}")
    if name not in _instances:
        _instances[name] = REGISTRY[name]()
    return _instances[name]
