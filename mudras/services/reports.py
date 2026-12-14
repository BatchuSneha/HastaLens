"""Read-side helpers for pages: model comparison table, glossary detail galleries, history."""
import json

from django.conf import settings
from django.db.models import Count, Q

from ..models import LabeledImage, Mudra, ModelVersion, Prediction, Recognition
from .classifiers import DESCRIPTIONS, REGISTRY

# Pros and cons per model family (written from the evaluation; see README "Model comparison").
PROS_CONS = {
    "landmark_mlp": (["Best balance: near-top accuracy on the test split and the best score on the course-book photos",
                      "Tiny (2 MB) and fast (well under 1 ms per hand)"],
                     ["Over-confident on unfamiliar photos (wrong answers at 95%+)",
                      "Depends on MediaPipe placing every landmark correctly"]),
    "landmark_logreg": (["Simplest and most explainable (one weight per feature)",
                         "Generalises best to the Wikimedia photos: a simple model overfits the studio data less"],
                        ["Lowest accuracy on the test split", "Linear: misses subtle finger differences"]),
    "landmark_svm": (["Highest test accuracy and precision among the landmark models",
                      "Good margins between look-alike shapes"],
                     ["Slowest landmark model to train and run (probability calibration)", "19 MB"]),
    "landmark_knn": (["No real training: new labelled photos (e.g. user feedback) count straight away",
                      "Easy to explain: 'looks like these training hands'"],
                     ["Weakest on photos from outside the dataset", "Stores every training hand (120 MB)"]),
    "landmark_rf": (["Robust, little tuning", "High precision"],
                    ["Largest file (160+ MB)", "Lower recall on rare classes"]),
    "landmark_gbm": (["Strong on tabular features, handles feature interactions", "Small file"],
                     ["Slow to train with ~50 classes", "Lower recall on rare classes"]),
    "cnn_mobilenetv3": (["By far the best on the test split (99% accuracy)",
                         "Sees pixels, so it uses both hands, hidden fingers and skin folds at once"],
                        ["Learns the dataset's green-screen look: no better than the landmark models on real "
                         "photos (book, Commons)", "Needs PyTorch (~1 GB) and a GPU/Apple MPS to train; 17 MB"]),
}


# "Read more" links per model: an encyclopedia explanation first, then the library documentation / paper.
W = "https://en.wikipedia.org/wiki/"
SK = "https://scikit-learn.org/stable/modules/"
LEARN_MORE = {
    "landmark_mlp": [("Multilayer perceptron", W + "Multilayer_perceptron"),
                     ("scikit-learn MLP", SK + "neural_networks_supervised.html")],
    "landmark_logreg": [("Multinomial logistic regression", W + "Multinomial_logistic_regression"),
                        ("scikit-learn", SK + "linear_model.html#logistic-regression")],
    "landmark_svm": [("Support vector machine", W + "Support_vector_machine"), ("scikit-learn SVM", SK + "svm.html")],
    "landmark_knn": [("k-nearest neighbours", W + "K-nearest_neighbors_algorithm"),
                     ("scikit-learn", SK + "neighbors.html#classification")],
    "landmark_rf": [("Random forest", W + "Random_forest"), ("scikit-learn", SK + "ensemble.html#random-forests")],
    "landmark_gbm": [("Gradient boosting", W + "Gradient_boosting"),
                     ("scikit-learn", SK + "ensemble.html#histogram-based-gradient-boosting")],
    "cnn_mobilenetv3": [("Convolutional neural network", W + "Convolutional_neural_network"),
                        ("Transfer learning", W + "Transfer_learning"),
                        ("MobileNetV3 paper", "https://arxiv.org/abs/1905.02244"),
                        ("torchvision", "https://docs.pytorch.org/vision/stable/models/mobilenetv3.html")],
}
DETECTOR_LINKS = [("MediaPipe Hand Landmarker", "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker"),
                  ("MediaPipe Pose Landmarker", "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker")]
DETECTOR_LINKS_BY_NAME = {"mediapipe_hands": DETECTOR_LINKS[:1], "mediapipe_hands_pose": DETECTOR_LINKS}
LICENSE_URLS = {
    "CC BY-NC-SA 4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC BY-SA 3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
}
KAGGLE_URL = "https://www.kaggle.com/datasets/krithi9977/bharatanatyam-mudra-dataset-balanced"
METRIC_LINKS = {"precision_recall": W + "Precision_and_recall", "f1": W + "F-score",
                "confusion": W + "Confusion_matrix", "macro": SK + "model_evaluation.html#multiclass-and-multilabel-classification"}


def model_rows():
    """One row per classifier with its latest metrics (from DATA_DIR/models/<name>/meta.json)."""
    rows = []
    active = settings.MUDRA["CLASSIFIER"]
    for name in REGISTRY:
        p = settings.DATA_DIR / "models" / name / "meta.json"
        meta = json.loads(p.read_text()) if p.exists() else None
        pros, cons = PROS_CONS.get(name, ([], []))
        row = {"name": name, "about": DESCRIPTIONS.get(name, ""), "trained": meta is not None, "pros": pros,
               "cons": cons, "active": name == active, "links": LEARN_MORE.get(name, [])}
        if meta:
            m = meta["metrics"]
            row.update({
                "single": m["single"], "pair": m["pair"], "system": m["system"],
                "latency_ms": meta.get("latency_ms_per_hand"), "size_mb": meta.get("size_mb"),
                "fit_seconds": meta.get("fit_seconds"), "book": meta.get("book_reference"),
                "commons": meta.get("commons_reference"),
            })
        rows.append(row)
    rows.sort(key=lambda r: -(r["system"]["f1_macro"] if r.get("system") else -1))
    return rows


def glossary_rows():
    counts = dict(Prediction.objects.filter(mudra__isnull=False).values_list("mudra").annotate(n=Count("id")))
    out = {"asamyuta": [], "samyuta": []}
    for m in Mudra.objects.all():
        out[m.category].append({"m": m, "classified": counts.get(m.id, 0)})
    return out


def mudra_gallery(mudra: Mudra, limit=24):
    """Already-classified images for the glossary detail page."""
    preds = (Prediction.objects.filter(Q(mudra=mudra) | Q(decisions__corrected_mudra=mudra))
             .select_related("recognition").prefetch_related("decisions").distinct().order_by("-created_at")[:limit])
    user = []
    for p in preds:
        d = p.decisions.first()
        if d and not d.is_correct and d.corrected_mudra_id != mudra.id:
            verdict = "wrong"
        elif d and not d.is_correct:
            verdict = "corrected"
        elif d:
            verdict = "confirmed"
        else:
            verdict = "unreviewed"
        user.append({"p": p, "verdict": verdict})
    refs = LabeledImage.objects.filter(mudra=mudra, source=LabeledImage.GLOSSARY)
    dataset = list(LabeledImage.objects.filter(mudra=mudra, source=LabeledImage.KAGGLE, split="test",
                                               is_augmented=False).order_by("path")[:8])
    commons = []
    for li in LabeledImage.objects.filter(mudra=mudra, source=LabeledImage.WIKIMEDIA):
        artist, _, url = li.attribution.partition(" · ")
        commons.append({"path": li.path, "license": li.license, "artist": artist, "url": url})
    return {"user": user, "refs": refs, "dataset": dataset, "commons": commons}


HISTORY_STATUSES = {"ok": "Recognised", "unknown": "Not a hasta", "rejected": "Rejected"}


def history(limit=60, mudra=None, status=None, classifier=None):
    """Recognitions, newest first, optionally filtered (deep-linkable as /history/?mudra=&status=&classifier=)."""
    qs = Recognition.objects.select_related("upload").prefetch_related("predictions__mudra").all()
    if mudra:
        qs = qs.filter(predictions__label=mudra).distinct()
    if status in HISTORY_STATUSES:
        qs = qs.filter(status=status)
    if classifier:
        qs = qs.filter(classifier=classifier)
    return qs[:limit]


def stats():
    from ..models import Decision
    return {"uploads": Recognition.objects.values("upload").distinct().count(),
            "decisions": Decision.objects.count(),
            "correct": Decision.objects.filter(is_correct=True).count()}
