"""Tests run against an in-memory database and a temporary DATA_DIR, so they never touch real uploads or
decisions. Model weights and the glossary are symlinked in from the real data folder."""
import shutil
import tempfile
from pathlib import Path

from django.conf import settings
from django.test import TestCase, override_settings

REAL_DATA = Path(settings.DATA_DIR)


def has_models():
    return (REAL_DATA / "models" / "mediapipe" / "hand_landmarker.task").exists() and \
        (REAL_DATA / "models" / settings.MUDRA["CLASSIFIER"] / "model.joblib").exists()


class DataDirTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="mudra-test-"))
        for sub in ("models", "glossary"):
            (cls._tmp / sub).symlink_to(REAL_DATA / sub)
        cls._override = override_settings(DATA_DIR=cls._tmp, MEDIA_ROOT=cls._tmp)
        cls._override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._override.disable()
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def setUp(self):
        from mudras.services.glossary import sync_glossary
        sync_glossary()
