"""Two-hand (samyuta) geometry: how two detected hands are placed relative to each other.

Used three ways:
  pair_features   numeric input for the landmark pair classifiers (both hand shapes + relative placement)
  relation        a plain label (touching / stacked / crossed / apart) for the reasoning panel and rules
  compose         rule-based fallback from the glossary: per-hand asamyuta predictions + relation -> samyuta
                  (covers Dola, Utsanga and Avahittha, which have no training photos)
"""
import numpy as np

from .features import N_FEATURES, hand_features

N_GEOM = 14
N_PAIR_FEATURES = 2 * N_FEATURES + N_GEOM
TIPS = [4, 8, 12, 16, 20]


def order_pair(a, b):
    """Left-to-right by wrist x in the photo, so the pair features have a stable order."""
    return (a, b) if a[0, 0] <= b[0, 0] else (b, a)


def _box(p):
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _size(p):
    b = _box(p)
    return max(b[2] - b[0], b[3] - b[1], 1e-6)


def _dir(p):
    v = p[9] - p[0]  # wrist -> middle knuckle
    return v / (np.linalg.norm(v) + 1e-9)


def _segments_cross(p1, p2, q1, q2):
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return orient(p1, p2, q1) != orient(p1, p2, q2) and orient(q1, q2, p1) != orient(q1, q2, p2)


def geometry(img_a, img_b):
    """img_a, img_b: (21, 2) landmarks in pixels (any order). -> dict of relative-placement measures."""
    a, b = order_pair(np.asarray(img_a, float), np.asarray(img_b, float))
    s = (_size(a) + _size(b)) / 2
    ba, bb = _box(a), _box(b)
    iw = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
    ih = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
    inter = iw * ih
    area = lambda x: max((x[2] - x[0]) * (x[3] - x[1]), 1e-6)
    union = area(ba) + area(bb) - inter
    gap_x = max(0.0, max(ba[0], bb[0]) - min(ba[2], bb[2]))
    gap_y = max(0.0, max(ba[1], bb[1]) - min(ba[3], bb[3]))
    da, db = _dir(a), _dir(b)
    # forearm-ish segment: from a point behind the wrist (along -direction) to the middle fingertip
    back = 0.6 * s
    crossed = _segments_cross(a[0] - da * back, a[12], b[0] - db * back, b[12])
    tip_d = min(np.linalg.norm(a[i] - b[j]) for i in TIPS for j in TIPS) / s
    ca, cb = a.mean(0), b.mean(0)
    return {
        "dw": (b[0] - a[0]) / s, "dc": (cb - ca) / s, "iou": inter / union, "overlap": inter / min(area(ba), area(bb)),
        "dir_a": da, "dir_b": db, "dir_cos": float(np.dot(da, db)), "crossed": bool(crossed),
        "tip_dist": float(tip_d), "wrist_dist": float(np.linalg.norm(b[0] - a[0]) / s),
        "gap": float(np.hypot(gap_x, gap_y) / s), "size": float(s),
    }


def relation(g):
    """-> 'crossed' | 'stacked' | 'touching' | 'apart'"""
    if g["crossed"] and g["wrist_dist"] < 1.2:
        return "crossed"
    if g["gap"] > 0.35 and g["tip_dist"] > 0.5:
        return "apart"
    if g["overlap"] > 0.35 and abs(g["dc"][1]) > 0.3 and abs(g["dc"][1]) > abs(g["dc"][0]) * 0.8:
        return "stacked"
    return "touching"


RELATION_TEXT = {
    "crossed": "the two hands cross each other at the wrists",
    "stacked": "one hand is placed over the other",
    "touching": "the two hands are held together, touching",
    "apart": "the two hands are held apart",
}


def geom_vector(g):
    return np.array([*g["dw"], *g["dc"], g["iou"], g["overlap"], *g["dir_a"], *g["dir_b"], g["dir_cos"],
                     float(g["crossed"]), g["tip_dist"], g["wrist_dist"]], dtype=np.float32)


def pair_features(world_a, img_a, world_b, img_b):
    """Both hand-shape vectors (left hand in the photo first) + 14 placement numbers."""
    if img_a[0, 0] > img_b[0, 0]:
        world_a, img_a, world_b, img_b = world_b, img_b, world_a, img_a
    g = geometry(img_a, img_b)
    return np.concatenate([hand_features(world_a), hand_features(world_b), geom_vector(g)]).astype(np.float32)


def compose(rules, probs_a, probs_b, rel, pose_zone=None):
    """Rule-based samyuta from per-hand probabilities.

    rules: list of dicts {slug, composed_of: [slug, slug], accepted_relations: [...], zone: optional}
    probs_a / probs_b: dict glossary slug -> probability for each hand
    rel: measured relation; pose_zone: 'thighs' / 'chest' / None from the body pose
    -> list of (slug, score, explanation), best first
    """
    out = []
    for r in rules:
        comps = r["composed_of"]
        if len(comps) != 2:
            continue
        c1, c2 = comps
        p = max(probs_a.get(c1, 0) * probs_b.get(c2, 0), probs_a.get(c2, 0) * probs_b.get(c1, 0))
        if p <= 0:
            continue
        rel_ok = rel in r["accepted_relations"]
        score = p * (1.0 if rel_ok else 0.15)
        if r.get("zone"):
            score *= 1.0 if pose_zone == r["zone"] else 0.2
        out.append((r["slug"], float(score), rel_ok))
    return sorted(out, key=lambda t: -t[1])
