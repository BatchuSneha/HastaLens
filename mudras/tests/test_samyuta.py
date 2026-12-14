import numpy as np
from django.test import SimpleTestCase

from mudras.services.routing import use_pair
from mudras.services.samyuta import compose, geometry, relation


def hand(x, y, angle_deg=-90, size=100):
    """A crude 21-point hand: wrist at (x, y), fingers pointing along angle (image coords, -90 = up)."""
    a = np.deg2rad(angle_deg)
    d = np.array([np.cos(a), np.sin(a)])
    n = np.array([-d[1], d[0]])
    pts = [np.array([x, y])]
    for f in range(5):
        base = np.array([x, y]) + d * size * 0.4 + n * (f - 2) * size * 0.12
        for k in range(4):
            pts.append(base + d * size * 0.15 * k)
    return np.array(pts, dtype=float)


class GeometryTests(SimpleTestCase):
    def test_apart(self):
        g = geometry(hand(100, 400), hand(700, 400))
        self.assertEqual(relation(g), "apart")
        self.assertFalse(use_pair(g))

    def test_touching(self):
        g = geometry(hand(300, 400), hand(345, 400))
        self.assertEqual(relation(g), "touching")
        self.assertTrue(use_pair(g))

    def test_crossed(self):
        # two hands leaning towards each other with forearms crossing at the wrists
        g = geometry(hand(300, 400, angle_deg=-60), hand(330, 400, angle_deg=-120))
        self.assertEqual(relation(g), "crossed")

    def test_order_independent(self):
        a, b = hand(100, 400), hand(150, 400)
        self.assertEqual(relation(geometry(a, b)), relation(geometry(b, a)))


class ComposeTests(SimpleTestCase):
    rules = [{"slug": "swastika", "composed_of": ["pataka", "pataka"], "accepted_relations": ["crossed"]},
             {"slug": "dola", "composed_of": ["pataka", "pataka"], "accepted_relations": ["apart"], "zone": "thighs"},
             {"slug": "shivalinga", "composed_of": ["shikhara", "ardhachandra"], "accepted_relations": ["stacked"]}]

    def test_relation_selects_rule(self):
        out = compose(self.rules, {"pataka": 0.9}, {"pataka": 0.8}, "crossed")
        self.assertEqual(out[0][0], "swastika")

    def test_zone_required(self):
        no_zone = compose(self.rules, {"pataka": 0.9}, {"pataka": 0.9}, "apart", None)
        at_thighs = compose(self.rules, {"pataka": 0.9}, {"pataka": 0.9}, "apart", "thighs")
        self.assertGreater(dict((s, p) for s, p, _ in at_thighs)["dola"], dict((s, p) for s, p, _ in no_zone)["dola"])

    def test_either_hand_order(self):
        out = compose(self.rules, {"ardhachandra": 0.9}, {"shikhara": 0.9}, "stacked")
        self.assertEqual(out[0][0], "shivalinga")
