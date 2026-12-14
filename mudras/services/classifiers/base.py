import json

import numpy as np
from django.conf import settings


class NotTrained(Exception):
    """No weights on disk for this classifier; run `manage.py train_models`."""


class MudraClassifier:
    name = "base"
    kind = "landmark"    # "landmark" (uses Hand.world) or "image" (uses a crop of the photo)
    about = ""
    classes: list = []
    ood_threshold: float | None = None   # distance-to-centroid above which a hand is "unlike any training hand"

    @property
    def dir(self):
        return settings.DATA_DIR / "models" / self.name

    def load(self):
        raise NotImplementedError

    def predict_single(self, hands, rgb) -> np.ndarray:
        """Each hand on its own. hands: list[Hand]; rgb: the full photo (H, W, 3).
        -> (len(hands), len(classes)) probabilities over self.classes."""
        raise NotImplementedError

    def predict_pair(self, a, b, rgb):
        """Two hands together as one double-hand gesture -> (len(classes),) probabilities, or None when the
        classifier has no double-hand model."""
        return None

    def novelty(self, hands, rgb) -> list:
        """Per hand: distance to the nearest class centroid divided by ood_threshold (>1 = out of
        distribution), or None when the classifier has no novelty check."""
        return [None] * len(hands)

    def meta(self):
        p = self.dir / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}
