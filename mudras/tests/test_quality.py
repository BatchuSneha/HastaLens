import io

import numpy as np
from django.test import SimpleTestCase
from PIL import Image

from mudras.services import quality


def jpeg(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=95)
    return b.getvalue()


def textured(h=600, w=800, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 110, np.uint8)
    for _ in range(400):  # sharp-edged rectangles give a high Laplacian variance
        x, y = rng.integers(0, w - 40), rng.integers(0, h - 40)
        img[y:y + rng.integers(10, 40), x:x + rng.integers(10, 40)] = rng.choice([10, 240], 3)
    return img


class QualityTests(SimpleTestCase):
    def test_good_image_passes(self):
        _, reasons = quality.check(quality.decode(jpeg(textured())))
        self.assertEqual(reasons, [])

    def test_not_an_image(self):
        with self.assertRaises(quality.BadImage) as cm:
            quality.decode(b"hello")
        self.assertIn("readable image", cm.exception.reason)

    def test_empty_file(self):
        with self.assertRaises(quality.BadImage):
            quality.decode(b"")

    def test_low_resolution(self):
        _, reasons = quality.check(quality.decode(jpeg(textured(120, 160))))
        self.assertTrue(any("Resolution too low" in r for r in reasons))

    def test_blurry(self):
        import cv2
        blurred = cv2.GaussianBlur(textured(), (31, 31), 0)
        _, reasons = quality.check(blurred)
        self.assertTrue(any("blurry" in r for r in reasons), reasons)

    def test_too_dark(self):
        dark = (textured() * 0.15).astype(np.uint8)
        _, reasons = quality.check(dark)
        self.assertTrue(any("dark" in r for r in reasons), reasons)

    def test_blank(self):
        _, reasons = quality.check(np.full((600, 800, 3), 128, np.uint8))
        self.assertTrue(any("blank" in r for r in reasons), reasons)

    def test_exif_rotation_applied(self):
        img = Image.fromarray(textured(300, 500))
        exif = img.getexif()
        exif[0x0112] = 6  # rotate 90 degrees on display
        b = io.BytesIO()
        img.save(b, "JPEG", exif=exif)
        self.assertEqual(quality.decode(b.getvalue()).shape[:2], (500, 300))
