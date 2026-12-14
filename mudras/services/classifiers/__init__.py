"""Mudra classifiers (plug-and-play). Each maps detected hands to probabilities over the dataset classes.

Landmark classifiers read the 229 hand-shape features (services/features.py); image classifiers read a crop of
the photo around the hand. Weights live in DATA_DIR/models/<name>/ and are produced by `manage.py train_models`.
Pick the active one with settings.MUDRA["CLASSIFIER"] (or MUDRA_CLASSIFIER env var).
"""
from .base import MudraClassifier, NotTrained  # noqa: F401
from .landmark import LANDMARK_MODELS, SklearnLandmarkClassifier
from .cnn import MobileNetV3Classifier

REGISTRY = {name: (lambda n=name: SklearnLandmarkClassifier(n)) for name in LANDMARK_MODELS}
REGISTRY["cnn_mobilenetv3"] = MobileNetV3Classifier

DESCRIPTIONS = {**{n: spec["about"] for n, spec in LANDMARK_MODELS.items()},
                "cnn_mobilenetv3": MobileNetV3Classifier.about}
_instances = {}


def get_classifier(name: str) -> MudraClassifier:
    if name not in REGISTRY:
        raise KeyError(f"unknown classifier {name!r}; choose from {sorted(REGISTRY)}")
    if name not in _instances:
        clf = REGISTRY[name]()
        clf.load()
        _instances[name] = clf
    return _instances[name]


def available():
    """Names of classifiers that have trained weights on disk."""
    out = []
    for name in REGISTRY:
        try:
            get_classifier(name)
            out.append(name)
        except NotTrained:
            pass
    return out


def reset_cache():
    _instances.clear()
