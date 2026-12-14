import io
import unittest

import numpy as np
from django.urls import reverse
from PIL import Image

from mudras.models import Decision, LabeledImage, Mudra, Prediction, Recognition, Upload
from mudras.services.classifiers import REGISTRY as CLASSIFIERS
from mudras.services.detection import REGISTRY as DETECTORS
from mudras.services.feedback import FeedbackError, record_decision

from .base import REAL_DATA, DataDirTestCase, has_models


def jpeg_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=95)
    return b.getvalue()


def kaggle_test_image(label):
    import pandas as pd
    p = REAL_DATA / "sources/kaggle/krithi9977-bharatanatyam-mudra-dataset-balanced/index.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    row = df[(df.label == label) & (df.split == "test") & (df["copy"] == "original")].iloc[0]
    return (REAL_DATA / row.path).read_bytes()


class GlossaryTests(DataDirTestCase):
    def test_all_hastas_loaded(self):
        self.assertEqual(Mudra.objects.filter(category="asamyuta").count(), 28)
        self.assertEqual(Mudra.objects.filter(category="samyuta").count(), 24)

    def test_glossary_pages(self):
        r = self.client.get(reverse("mudras:glossary"))
        self.assertContains(r, "Pataka")
        self.assertContains(r, "Anjali")
        r = self.client.get(reverse("mudras:mudra", args=["swastika"]))
        self.assertContains(r, "held across at the wrists")
        self.assertContains(r, "Pataka")  # component link
        self.assertEqual(self.client.get("/glossary/not-a-hasta/").status_code, 404)

    def test_other_pages(self):
        for name in ("recognize", "models", "history"):
            self.assertEqual(self.client.get(reverse(f"mudras:{name}")).status_code, 200, name)


class RegistryTests(DataDirTestCase):
    def test_registries(self):
        self.assertIn("mediapipe_hands", DETECTORS)
        self.assertIn("mediapipe_hands_pose", DETECTORS)
        for name in ("landmark_mlp", "landmark_svm", "landmark_logreg", "landmark_knn", "landmark_rf",
                     "landmark_gbm", "cnn_mobilenetv3"):
            self.assertIn(name, CLASSIFIERS)


class RejectTests(DataDirTestCase):
    def test_non_image_rejected_and_saved(self):
        r = self.client.post(reverse("mudras:api_recognize"),
                             {"image": io.BytesIO(b"not an image")}, format="multipart")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["status"], "rejected")
        self.assertIn("readable image", r.json()["reject_reasons"][0])
        self.assertEqual(Upload.objects.count(), 1)

    def test_missing_file(self):
        self.assertEqual(self.client.post(reverse("mudras:api_recognize")).status_code, 400)

    def test_blank_image_rejected_via_form(self):
        f = io.BytesIO(jpeg_bytes(np.full((400, 400, 3), 128, np.uint8)))
        f.name = "blank.jpg"
        r = self.client.post(reverse("mudras:recognize"), {"image": f})
        rec = Recognition.objects.get()
        self.assertRedirects(r, reverse("mudras:result", args=[rec.id]))
        self.assertEqual(rec.status, "rejected")
        self.assertContains(self.client.get(r.url), "be analysed")


@unittest.skipUnless(has_models(), "trained models not present")
class PipelineTests(DataDirTestCase):
    def test_single_hand_recognised(self):
        data = kaggle_test_image("Pathaka")
        if data is None:
            self.skipTest("dataset not present")
        f = io.BytesIO(data)
        f.name = "pataka.jpg"
        r = self.client.post(reverse("mudras:api_recognize"), {"image": f})
        body = r.json()
        self.assertEqual(body["status"], "ok", body)
        top = body["predictions"][0]
        self.assertEqual(top["mudra"], "pataka")
        self.assertGreater(top["confidence"], 0.5)
        self.assertTrue(top["reasoning"])
        self.assertTrue(top["uses"])
        # result page shows the reasoning, uses and the feedback form
        page = self.client.get(reverse("mudras:result", args=[body["id"]]))
        self.assertContains(page, "Reasoning")
        self.assertContains(page, "Was this right?")

    def test_same_photo_stored_once(self):
        data = kaggle_test_image("Mushti")
        if data is None:
            self.skipTest("dataset not present")
        for _ in range(2):
            self.client.post(reverse("mudras:api_recognize"), {"image": io.BytesIO(data)})
        self.assertEqual(Upload.objects.count(), 1)
        self.assertEqual(Recognition.objects.count(), 2)


@unittest.skipUnless(has_models(), "trained models not present")
class FeedbackTests(DataDirTestCase):
    def setUp(self):
        super().setUp()
        data = kaggle_test_image("Pathaka")
        if data is None:
            self.skipTest("dataset not present")
        from mudras.services.recognizer import recognize
        self.rec = recognize(data, "p.jpg")
        self.pred = self.rec.predictions.first()

    def test_correct_creates_label(self):
        record_decision(self.pred, True, comment="nice")
        li = LabeledImage.objects.get(source="user_feedback")
        self.assertEqual(li.mudra, self.pred.mudra)
        self.assertEqual(li.path, self.pred.crop_path)

    def test_incorrect_with_correction(self):
        record_decision(self.pred, False, "ardhachandra", "thumb is out")
        li = LabeledImage.objects.get(source="user_feedback")
        self.assertEqual(li.mudra.slug, "ardhachandra")
        d = Decision.objects.get()
        self.assertFalse(d.is_correct)
        self.assertEqual(d.comment, "thumb is out")

    def test_incorrect_needs_label_or_comment(self):
        with self.assertRaises(FeedbackError):
            record_decision(self.pred, False)

    def test_feedback_form_post(self):
        url = reverse("mudras:feedback", args=[self.pred.id])
        r = self.client.post(url, {"verdict": "incorrect", "corrected": "arala", "comment": "index bent"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(Decision.objects.get().corrected_mudra.slug, "arala")
        page = self.client.get(reverse("mudras:result", args=[self.rec.id]))
        self.assertContains(page, "should be Arala")

    def test_feedback_api(self):
        r = self.client.post(reverse("mudras:api_decision", args=[self.pred.id]), {"verdict": "correct"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["is_correct"])
        r = self.client.post(reverse("mudras:api_decision", args=[self.pred.id]), {"verdict": "maybe"})
        self.assertEqual(r.status_code, 400)
