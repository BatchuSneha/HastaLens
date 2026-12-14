"""When two hands are found, are they one double-hand (samyuta) gesture or two single-hand ones?

Shared by the live pipeline (recognizer.py) and the evaluation (training.py), so the reported system accuracy
measures exactly what the app does.
"""
from .samyuta import relation


def use_pair(geom) -> bool:
    """Two hands form one gesture when they touch, overlap or cross. Hands held apart (e.g. both arms out in a
    dance pose) are read as two separate single-hand gestures."""
    return geom is not None and relation(geom) != "apart"
