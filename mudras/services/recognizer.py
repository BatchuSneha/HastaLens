"""The recognition pipeline: photo -> checks -> hands -> gestures -> reasoning, saved to the database.

    1. decode + quality checks (quality.py)          -> reject with reasons
    2. hand detection (detection/)                   -> reject if no hand / every hand too small
    3. pair up touching/crossed hands (routing.py)   -> double-hand (samyuta) candidates
    4. classify: pair model for pairs, single-hand model for the rest (classifiers/)
       + glossary rules for samyuta hastas without training photos (samyuta.compose)
    5. out-of-vocabulary check: low confidence or unlike any training hand -> "not a hasta" popup
    6. reasoning text, crops and an annotated image; Recognition + Prediction rows
"""
import hashlib
import io
import time
from datetime import datetime

import numpy as np
from django.conf import settings
from django.db import transaction
from PIL import Image

from ..models import Mudra, Prediction, Recognition, Upload
from . import quality
from .classifiers import get_classifier
from .detection import get_detector
from .features import describe_hand
from .glossary import class_to_slug, load_json
from .routing import use_pair
from .samyuta import RELATION_TEXT, compose, geometry, relation

TOP_K = 3


# ---------------------------------------------------------------- storage helpers
def _rel(p):
    return p.relative_to(settings.DATA_DIR).as_posix()


def save_upload(data: bytes, rgb: np.ndarray | None, original_name: str) -> Upload:
    sha = hashlib.sha256(data).hexdigest()
    existing = Upload.objects.filter(sha256=sha).first()
    if existing:
        return existing
    now = datetime.now()
    folder = settings.DATA_DIR / "uploads" / f"{now:%Y}" / f"{now:%m}"
    folder.mkdir(parents=True, exist_ok=True)
    if rgb is not None:  # store upright JPEG (HEIC etc. normalised) so browsers can show it
        path = folder / f"{sha}.jpg"
        Image.fromarray(rgb).save(path, quality=92)
        w, h = rgb.shape[1], rgb.shape[0]
    else:  # unreadable: keep the raw bytes for auditing
        path = folder / f"{sha}.bin"
        path.write_bytes(data)
        w = h = 0
    return Upload.objects.create(sha256=sha, image_path=_rel(path), original_name=original_name[:255],
                                 width=w, height=h)


def _save_crop(rgb, box, name):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = rgb.shape[:2]
    pad = int(0.25 * max(x1 - x0, y1 - y0))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    out = settings.DATA_DIR / "crops" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb[y0:y1, x0:x1]).save(out, quality=90)
    return _rel(out)


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def _annotate(rgb, hands, gestures, name):
    import cv2
    img = rgb.copy()
    t = max(1, round(max(img.shape[:2]) / 500))
    colors = [(246, 192, 43), (111, 203, 203), (242, 122, 122), (241, 238, 223)]  # marigold, teal, coral, ivory (logo palette)
    for gi, g in enumerate(gestures):
        col = colors[gi % len(colors)]
        for hi in g["hand_indices"]:
            p = hands[hi].landmarks
            for a, b in HAND_EDGES:
                cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])), col, t, cv2.LINE_AA)
            for q in p:
                cv2.circle(img, tuple(map(int, q)), t + 1, (255, 255, 255), -1, cv2.LINE_AA)
        x0, y0, x1, y1 = map(int, g["bbox"])
        cv2.rectangle(img, (x0, y0), (x1, y1), col, t, cv2.LINE_AA)
        label = f"{gi + 1}. {g['name']} {g['confidence'] * 100:.0f}%"
        fs = 0.45 * t
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        ty = max(th + 4, y0 - 4)
        lx = int(min(max(0, x0), img.shape[1] - tw - 7))  # keep the label inside the photo
        cv2.rectangle(img, (lx, ty - th - 4), (lx + tw + 6, ty + 3), col, -1)
        cv2.putText(img, label, (lx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), t, cv2.LINE_AA)
    out = settings.DATA_DIR / "annotated" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out, quality=90)
    return _rel(out)


# ---------------------------------------------------------------- glossary helpers
class Glossary:
    def __init__(self):
        self.by_slug = {m.slug: m for m in Mudra.objects.all()}
        self.cls2slug = class_to_slug()
        self.rules = [{"slug": m["slug"], "composed_of": m["composed_of"], "accepted_relations": m["accepted_relations"],
                       "zone": m.get("zone"), "recognition": m.get("recognition")}
                      for m in load_json()["mudras"] if m["category"] == "samyuta"]

    def slug_probs(self, classes, probs):
        """Class probabilities -> glossary-slug probabilities (Katakamukha variants summed)."""
        out = {}
        for c, p in zip(classes, probs):
            s = self.cls2slug.get(c)
            if s:
                out[s] = out.get(s, 0.0) + float(p)
        return out

    def name(self, slug):
        m = self.by_slug.get(slug)
        return m.name if m else slug

    def topk(self, slug_probs, k=TOP_K):
        ranked = sorted(slug_probs.items(), key=lambda t: -t[1])[:k]
        return [{"slug": s, "name": self.name(s), "p": round(p, 4),
                 "category": self.by_slug[s].category if s in self.by_slug else ""} for s, p in ranked]


def _pose_zone(pose, hands):
    """Where are the hands relative to the body? 'thighs' | 'chest' | 'shoulders' | None"""
    if pose is None:
        return None
    sh_y = (pose[11, 1] + pose[12, 1]) / 2
    hip_y = (pose[23, 1] + pose[24, 1]) / 2
    torso = max(hip_y - sh_y, 1)
    ys = [h.landmarks[:, 1].mean() for h in hands]
    xs = [h.landmarks[:, 0].mean() for h in hands]
    if all(y > hip_y - 0.1 * torso for y in ys):
        return "thighs"
    near_sh = [min(np.hypot(x - pose[i, 0], y - pose[i, 1]) for i in (11, 12)) < 0.35 * torso for x, y in zip(xs, ys)]
    if all(near_sh):
        return "shoulders"
    if all(sh_y + 0.1 * torso < y < hip_y - 0.2 * torso for y in ys):
        return "chest"
    return None


# ---------------------------------------------------------------- reasoning
def _margin_text(top):
    if len(top) < 2:
        return f"The model is {top[0]['p'] * 100:.0f}% confident."
    m = (top[0]["p"] - top[1]["p"]) * 100
    strength = "a clear" if m >= 50 else "a moderate" if m >= 20 else "a narrow"
    return (f"The model gives {top[0]['name']} {top[0]['p'] * 100:.0f}%; the runner-up is {top[1]['name']} at "
            f"{top[1]['p'] * 100:.0f}% ({strength} margin of {m:.0f} points).")


def _novelty_text(nov):
    if nov is None:
        return None
    if nov <= 0.6:
        return "The hand shape is close to the training examples."
    if nov <= 1.0:
        return "The hand shape is somewhat unusual compared with the training examples."
    return "The hand shape is unlike any training example, so the label may not apply at all."


# ---------------------------------------------------------------- pipeline
def analyse(rgb, detector_name, classifier_name):
    """Steps 2-5 on an upright RGB photo, without touching the database or disk.
    -> dict(status, reject, steps, gestures, hands, det, clf, gl)"""
    cfg = settings.MUDRA
    # 2. detection
    det = get_detector(detector_name).detect(rgb)
    hands = det.hands
    steps = list(det.notes)
    if not hands:
        return {"status": Recognition.REJECTED, "steps": steps, "gestures": [], "hands": [], "det": det,
                "clf": None, "gl": None,
                "reject": ["No hand was found in the photo. Make sure the hands are visible, in focus and not "
                           "cut off at the edges."]}
    small = cfg["SMALL_HAND_PX"]
    readable = [i for i, h in enumerate(hands) if h.size_px >= small]

    clf = get_classifier(classifier_name)
    gl = Glossary()
    single = clf.predict_single(hands, rgb)
    nov = clf.novelty(hands, rgb)
    hand_slugs = [gl.slug_probs(clf.classes, single[i]) for i in range(len(hands))]

    # 3. pair up hands that touch, overlap or cross (closest pairs first)
    pairs, used = [], set()
    cands = []
    for i in readable:
        for j in readable:
            if i < j:
                g = geometry(hands[i].landmarks, hands[j].landmarks)
                cands.append((g["gap"] + g["tip_dist"], i, j, g))
    for _, i, j, g in sorted(cands, key=lambda t: t[0]):
        if i in used or j in used:
            continue
        if use_pair(g):
            pairs.append((i, j, g, False))
            used |= {i, j}
    # Samyuta hastas defined by where the hands are held (Dola at the thighs, Avahittha at the chest, Utsanga at
    # the shoulders) can have the hands apart; check them with the glossary rules when a body was found.
    rest = [i for i in readable if i not in used]
    if det.pose is not None and len(rest) == 2:
        i, j = rest
        g = geometry(hands[i].landmarks, hands[j].landmarks)
        zone = _pose_zone(det.pose, [hands[i], hands[j]])
        zone_rules = [r for r in gl.rules if r["recognition"] == "rules" and r["zone"] == zone]
        if zone and compose(zone_rules, hand_slugs[i], hand_slugs[j], relation(g), zone)[:1] and \
                compose(zone_rules, hand_slugs[i], hand_slugs[j], relation(g), zone)[0][1] >= 0.35:
            pairs.append((i, j, g, True))
            used |= {i, j}

    gestures = []
    min_conf = cfg["MIN_CONFIDENCE"]

    # 4a. double-hand gestures
    for i, j, g, rules_only in pairs:
        rel = relation(g)
        probs = None if rules_only else clf.predict_pair(hands[i], hands[j], rgb)
        sp = gl.slug_probs(clf.classes, probs) if probs is not None else {}
        # only samyuta labels count for a pair (the CNN scores all classes; its samyuta share is kept as is)
        sp = {s: p for s, p in sp.items() if gl.by_slug.get(s) and gl.by_slug[s].category == Mudra.SAMYUTA}
        zone = _pose_zone(det.pose, [hands[i], hands[j]])
        ruled = compose([r for r in gl.rules if r["recognition"] == "rules"], hand_slugs[i], hand_slugs[j], rel, zone)
        top = gl.topk(sp)
        source = "model"
        if ruled and ruled[0][1] >= 0.35 and (not top or ruled[0][1] > top[0]["p"]):
            top = [{"slug": s, "name": gl.name(s), "p": round(p, 4), "category": "samyuta"} for s, p, _ in ruled[:TOP_K]]
            source = "rules"
        if not top:
            continue
        pn = clf.pair_novelty(hands[i], hands[j]) if hasattr(clf, "pair_novelty") else None
        a_top, b_top = gl.topk(hand_slugs[i], 1)[0], gl.topk(hand_slugs[j], 1)[0]
        best = gl.by_slug.get(top[0]["slug"])
        in_vocab = top[0]["p"] >= min_conf and (pn is None or pn <= 1.0)
        if rules_only:
            why = [f"Two hands were found ({RELATION_TEXT[rel]}), held at the dancer's {zone}, which is where "
                   f"{top[0]['name']} is shown."]
        else:
            why = [f"Two hands were found close together: {RELATION_TEXT[rel]}, so they were read as one "
                   "double-hand (samyuta) gesture."]
        why.append(f"On their own, the left hand looks most like {a_top['name']} ({a_top['p'] * 100:.0f}%) and "
                   f"the right like {b_top['name']} ({b_top['p'] * 100:.0f}%).")
        if source == "rules":
            why.append(f"{best.name} has no training photos, so the book definition was applied: the component "
                       "hand shapes and their placement match it.")
        else:
            why.append(_margin_text(top))
        if best:
            why.append(f"Book definition of {best.name}: “{best.definition}”")
        if pn is not None and pn > 1.0:
            why.append("The two-hand arrangement is unlike any training example.")
        x0 = min(hands[i].box[0], hands[j].box[0]); y0 = min(hands[i].box[1], hands[j].box[1])
        x1 = max(hands[i].box[2], hands[j].box[2]); y1 = max(hands[i].box[3], hands[j].box[3])
        gestures.append({"kind": Mudra.SAMYUTA, "slug": top[0]["slug"], "name": top[0]["name"],
                         "confidence": top[0]["p"], "top_k": top, "hand_indices": [i, j], "bbox": [x0, y0, x1, y1],
                         "relation": rel, "source": source, "in_vocabulary": in_vocab, "reasoning": why,
                         "too_small": False})

    # 4b. single-hand gestures
    for i, h in enumerate(hands):
        if i in used:
            continue
        sp = hand_slugs[i]
        top = gl.topk(sp)
        best = gl.by_slug.get(top[0]["slug"])
        too_small = h.size_px < small
        in_vocab = top[0]["p"] >= min_conf and (nov[i] is None or nov[i] <= 1.0) and not too_small
        where = "left" if (h.box[0] + h.box[2]) / 2 < rgb.shape[1] / 3 else (
            "right" if (h.box[0] + h.box[2]) / 2 > 2 * rgb.shape[1] / 3 else "middle")
        why = [f"A hand {h.size_px:.0f} px tall was found on the {where} of the photo"
               + (" (in a crop around the dancer's wrist)." if h.source == "pose_crop" else ".")]
        if too_small:
            why.append(f"This hand is smaller than {small} px, so the finger positions can't be read reliably. "
                       "The label is only a best guess.")
        why.append(f"Hand shape read from the landmarks: {describe_hand(h.world)}.")
        if best:
            if best.category == Mudra.SAMYUTA:
                why.append(f"Only one hand was detected, but its shape matches a double-hand gesture ({best.name}). "
                           "The other hand was probably missed because the two hands overlap.")
            why.append(f"{best.name} is defined as: “{best.definition}”")
        why.append(_margin_text(top))
        nt = _novelty_text(nov[i])
        if nt:
            why.append(nt)
        gestures.append({"kind": best.category if best else Mudra.ASAMYUTA, "slug": top[0]["slug"],
                         "name": top[0]["name"], "confidence": top[0]["p"], "top_k": top, "hand_indices": [i],
                         "bbox": list(h.box), "relation": "", "source": "model", "in_vocabulary": in_vocab,
                         "reasoning": why, "too_small": too_small, "novelty": nov[i]})

    gestures.sort(key=lambda g: g["bbox"][0])
    if not readable:
        status, reject = Recognition.REJECTED, [
            f"The hands are too small to read (largest is {max(h.size_px for h in hands):.0f} px; need at least "
            f"{small} px). Crop the photo around the hands or move closer."]
    elif any(g["in_vocabulary"] for g in gestures):
        status, reject = Recognition.OK, []
    else:
        status, reject = Recognition.UNKNOWN, []
    return {"status": status, "reject": reject, "steps": steps, "gestures": gestures, "hands": hands,
            "det": det, "clf": clf, "gl": gl}



def recognize(data: bytes, original_name: str = "", detector_name=None, classifier_name=None) -> Recognition:
    cfg = settings.MUDRA
    detector_name = detector_name or cfg["DETECTOR"]
    classifier_name = classifier_name or cfg["CLASSIFIER"]
    t0 = time.time()

    # 1. decode + quality
    try:
        rgb = quality.decode(data)
    except quality.BadImage as e:
        upload = save_upload(data, None, original_name)
        return Recognition.objects.create(upload=upload, detector=detector_name, classifier=classifier_name,
                                          status=Recognition.REJECTED, reject_reasons=[e.reason],
                                          elapsed_ms=int((time.time() - t0) * 1000))
    upload = save_upload(data, rgb, original_name)
    measures, reasons = quality.check(rgb)
    if reasons:
        return Recognition.objects.create(upload=upload, detector=detector_name, classifier=classifier_name,
                                          status=Recognition.REJECTED, reject_reasons=reasons, quality=measures,
                                          elapsed_ms=int((time.time() - t0) * 1000))

    res = analyse(rgb, detector_name, classifier_name)
    if not res["hands"]:
        return Recognition.objects.create(upload=upload, detector=detector_name, classifier=classifier_name,
                                          status=Recognition.REJECTED, reject_reasons=res["reject"], quality=measures,
                                          result={"steps": res["steps"]}, elapsed_ms=int((time.time() - t0) * 1000))
    status, reject, steps, gestures, hands = (res[k] for k in ("status", "reject", "steps", "gestures", "hands"))
    det, clf, gl = res["det"], res["clf"], res["gl"]

    with transaction.atomic():
        rec = Recognition.objects.create(upload=upload, detector=detector_name, classifier=classifier_name,
                                         status=status, reject_reasons=reject, quality=measures)
        tag = f"{rec.id:06d}"
        for k, g in enumerate(gestures):
            g["crop_path"] = _save_crop(rgb, g["bbox"], f"{tag}_{k + 1}")
        rec.annotated_path = _annotate(rgb, hands, gestures, tag)
        rec.result = {"steps": steps, "gestures": gestures, "n_hands": len(hands),
                      "body_found": det.pose is not None, "classifier_about": clf.about}
        rec.elapsed_ms = int((time.time() - t0) * 1000)
        from ..models import ModelVersion
        rec.model_version = ModelVersion.objects.filter(classifier=classifier_name, is_active=True).first()
        rec.save()
        for g in gestures:
            Prediction.objects.create(
                recognition=rec, kind=g["kind"], mudra=gl.by_slug.get(g["slug"]), label=g["slug"],
                confidence=g["confidence"], top_k=g["top_k"], hand_indices=g["hand_indices"],
                bbox=[round(v, 1) for v in g["bbox"]], crop_path=g["crop_path"], reasoning=g["reasoning"],
                in_vocabulary=g["in_vocabulary"])
    return rec
