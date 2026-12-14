"""Train the landmark classifiers (and optionally the CNN) and record them as ModelVersion rows."""
import datetime as dt

from django.core.management.base import BaseCommand

from mudras.models import ModelVersion
from mudras.services.classifiers import LANDMARK_MODELS, reset_cache
from mudras.services.training import build_sets, load_features, train_landmark


def record(meta, detector="mediapipe_hands"):
    name = f"{meta['name']}@{dt.date.today().isoformat()}"
    ModelVersion.objects.filter(classifier=meta["name"]).exclude(name=name).update(is_active=False)
    mv, _ = ModelVersion.objects.update_or_create(name=name, defaults={
        "detector": detector, "classifier": meta["name"], "weights_path": f"models/{meta['name']}/",
        "trained_on": meta["trained_on"], "classes": meta["classes"], "metrics": meta, "is_active": True})
    return mv


class Command(BaseCommand):
    help = "Train classifiers on DATA_DIR/features/kaggle_landmarks.npz (run extract_landmarks first)."

    def add_arguments(self, parser):
        parser.add_argument("--only", nargs="*", default=None, help="landmark model names (default: all)")
        parser.add_argument("--cnn", action="store_true", help="also fine-tune MobileNetV3 (~15 min on Apple MPS)")
        parser.add_argument("--cnn-only", action="store_true")
        parser.add_argument("--epochs", type=int, default=5)

    def handle(self, *args, **opts):
        if not opts["cnn_only"]:
            z = load_features()
            sets = build_sets(z)
            for name in opts["only"] or list(LANDMARK_MODELS):
                record(train_landmark(name, z, sets, log=self.stdout.write))
        if opts["cnn"] or opts["cnn_only"]:
            from mudras.services.cnn_training import train_cnn
            record(train_cnn(epochs=opts["epochs"], log=self.stdout.write))
        reset_cache()
        self.stdout.write(self.style.SUCCESS("Done. Compare models with `manage.py evaluate_models`."))
