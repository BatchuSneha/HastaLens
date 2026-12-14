"""scikit-learn classifiers on the 229 landmark features. All share the same scaler/feature pipeline, so they
can be swapped freely."""
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from ..features import hand_features
from ..samyuta import pair_features
from .base import MudraClassifier, NotTrained

SEED = 0
# name -> factory + whether to oversample classes (for models without class_weight) + description
LANDMARK_MODELS = {
    "landmark_mlp": {
        "make": lambda: MLPClassifier((256,), alpha=1e-4, max_iter=300, early_stopping=True, random_state=SEED),
        "balance": True,
        "about": "Neural network (1 hidden layer, 256 units) on MediaPipe hand-landmark features.",
    },
    "landmark_logreg": {
        "make": lambda: LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"),
        "balance": False,
        "about": "Multinomial logistic regression on hand-landmark features (linear baseline).",
    },
    "landmark_svm": {
        "make": lambda: SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=SEED),
        "balance": False,
        "about": "Support vector machine (RBF kernel) on hand-landmark features.",
    },
    "landmark_knn": {
        "make": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "balance": True,
        "about": "k-nearest neighbours (k=7, distance-weighted) on hand-landmark features.",
    },
    "landmark_rf": {
        "make": lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                               n_jobs=-1, random_state=SEED),
        "balance": False,
        "about": "Random forest (400 trees) on hand-landmark features.",
    },
    "landmark_gbm": {
        "make": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                                       class_weight="balanced", random_state=SEED),
        "balance": False,
        "about": "Gradient-boosted trees (scikit-learn HistGradientBoosting) on hand-landmark features.",
    },
}


class SklearnLandmarkClassifier(MudraClassifier):
    """Two models with the same algorithm: 'single' on one hand's 229 features (asamyuta classes) and 'pair'
    on two hands + their placement (samyuta classes; services/samyuta.pair_features)."""
    kind = "landmark"

    def __init__(self, name):
        self.name = name
        self.about = LANDMARK_MODELS[name]["about"]
        self.bundle = None

    def load(self):
        p = self.dir / "model.joblib"
        if not p.exists():
            raise NotTrained(self.name)
        self.bundle = joblib.load(p)
        single, pair = self.bundle["single"], self.bundle.get("pair")
        self.classes = list(single["classes"]) + [c for c in (pair["classes"] if pair else []) if c not in single["classes"]]
        self.ood_threshold = single.get("ood_threshold")

    def save(self, single, pair, meta):
        """single / pair: dicts {scaler, model, classes, centroids, ood_threshold}"""
        self.dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"single": single, "pair": pair}, self.dir / "model.joblib", compress=3)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))

    def _full(self, part, probs):
        """Place a part's probabilities into the full class vector."""
        out = np.zeros((probs.shape[0], len(self.classes)))
        idx = [self.classes.index(c) for c in self.bundle[part]["classes"]]
        out[:, idx] = probs
        return out

    def _single_X(self, hands):
        X = np.stack([hand_features(h.world) for h in hands])
        return self.bundle["single"]["scaler"].transform(X).astype(np.float32)

    def predict_single(self, hands, rgb=None):
        if not hands:
            return np.zeros((0, len(self.classes)))
        return self._full("single", self.bundle["single"]["model"].predict_proba(self._single_X(hands)))

    def predict_pair(self, a, b, rgb=None):
        part = self.bundle.get("pair")
        if part is None:
            return None
        x = pair_features(a.world, a.landmarks, b.world, b.landmarks)[None]
        return self._full("pair", part["model"].predict_proba(part["scaler"].transform(x).astype(np.float32)))[0]

    def novelty(self, hands, rgb=None):
        if not hands or self.ood_threshold is None:
            return [None] * len(hands)
        d = nearest_centroid_distance(self._single_X(hands), self.bundle["single"]["centroids"])
        return [float(v / self.ood_threshold) for v in d]

    def pair_novelty(self, a, b):
        part = self.bundle.get("pair")
        if part is None or part.get("ood_threshold") is None:
            return None
        x = part["scaler"].transform(pair_features(a.world, a.landmarks, b.world, b.landmarks)[None])
        return float(nearest_centroid_distance(x, part["centroids"])[0] / part["ood_threshold"])


def nearest_centroid_distance(X, centroids):
    """Euclidean distance (in scaled feature space) from each row to the closest class centroid."""
    d = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return d.min(1)
