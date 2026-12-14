"""Train and evaluate classifiers on DATA_DIR/features/kaggle_landmarks.npz (from `manage.py extract_landmarks`).

Labels split into two groups:
  single  asamyuta dataset classes: input = the largest hand's 229 features
  pair    samyuta dataset classes:  input = both hands' features + 14 placement numbers (needs 2 hands found)
The "system" numbers route every test image the way the live app does (services/routing.py), so they include
detector misses and routing mistakes. All metrics are on the held-out test split (contiguous photo runs).
"""
import json
import time

import numpy as np
from django.conf import settings
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             top_k_accuracy_score)
from sklearn.preprocessing import StandardScaler

from .classifiers.landmark import LANDMARK_MODELS, SEED, SklearnLandmarkClassifier, nearest_centroid_distance
from .features import hand_features
from .glossary import class_to_slug, load_json
from .samyuta import geometry, pair_features
from .routing import use_pair

FEATURES = "features/kaggle_landmarks.npz"


def load_features():
    z = np.load(settings.DATA_DIR / FEATURES, allow_pickle=True)
    return {k: z[k] for k in z.files}


def label_groups(labels):
    cats = {m["slug"]: m["category"] for m in load_json()["mudras"]}
    slugs = class_to_slug()
    present = sorted(set(labels))
    single = [c for c in present if cats.get(slugs.get(c)) == "asamyuta"]
    pair = [c for c in present if cats.get(slugs.get(c)) == "samyuta"]
    return single, pair


def balanced(X, y, rng):
    """Oversample every class to the size of the largest one (for models without class_weight)."""
    n = np.bincount(y).max()
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=True) for c in np.unique(y)])
    return X[idx], y[idx]


def build_sets(z):
    """-> dict with feature matrices / labels / masks for the single and pair parts."""
    single_cls, pair_cls = label_groups(z["label"])
    n = len(z["label"])
    found1 = z["n_hands"] >= 1
    found2 = z["n_hands"] >= 2
    is_single = np.isin(z["label"], single_cls)
    is_pair = np.isin(z["label"], pair_cls)

    Xs = np.zeros((n, 229), np.float32)
    Xs[found1] = np.stack([hand_features(w) for w in z["world"][found1, 0]])
    Xp = np.zeros((n, 2 * 229 + 14), np.float32)
    Xp[found2] = np.stack([pair_features(z["world"][i, 0], z["image"][i, 0], z["world"][i, 1], z["image"][i, 1])
                           for i in np.where(found2)[0]])
    geoms = [geometry(z["image"][i, 0], z["image"][i, 1]) if found2[i] else None for i in range(n)]
    return {"single_cls": single_cls, "pair_cls": pair_cls, "Xs": Xs, "Xp": Xp, "geoms": geoms,
            "found1": found1, "found2": found2, "is_single": is_single, "is_pair": is_pair}


def _fit_part(name, X, y_names, classes, tr, va, rng):
    y = np.array([classes.index(c) if c in classes else -1 for c in y_names])
    scaler = StandardScaler().fit(X[tr])
    S = scaler.transform(X).astype(np.float32)
    spec = LANDMARK_MODELS[name]
    model = spec["make"]()
    Xt, yt = (balanced(S[tr], y[tr], rng) if spec["balance"] else (S[tr], y[tr]))
    t = time.time()
    model.fit(Xt, yt)
    fit_s = time.time() - t
    centroids = np.stack([S[tr][y[tr] == c].mean(0) for c in range(len(classes))])
    d_val = nearest_centroid_distance(S[va], centroids)
    ood = float(np.percentile(d_val, 99.5)) if len(d_val) else None
    return {"scaler": scaler, "model": model, "classes": classes, "centroids": centroids, "ood_threshold": ood}, S, y, fit_s


def classification_metrics(y_true, proba, classes, k=3, eval_labels=None):
    """y_true: int labels (-1 allowed = wrong by definition); proba: (n, C).
    eval_labels: class indices to report on (default all); predictions outside them still count as errors."""
    pred = proba.argmax(1)
    labels = list(range(len(classes))) if eval_labels is None else list(eval_labels)
    p, r, f, sup = precision_recall_fscore_support(y_true, pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, pred, labels=labels, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y_true, pred, labels=labels, average="weighted", zero_division=0)
    ok = y_true >= 0
    top3 = (top_k_accuracy_score(y_true[ok], proba[ok], k=min(k, len(classes) - 1), labels=list(range(len(classes))))
            if ok.any() else 0)
    cm = confusion_matrix(y_true, pred, labels=labels)
    off = [(int(cm[a, b]), classes[labels[a]], classes[labels[b]])
           for a in range(len(labels)) for b in range(len(labels)) if a != b and cm[a, b]]
    return {
        "n": int(len(y_true)), "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision_macro": round(float(mp), 4), "recall_macro": round(float(mr), 4), "f1_macro": round(float(mf), 4),
        "f1_weighted": round(float(wf), 4), "top3": round(float(top3), 4),
        "per_class": {classes[lab]: {"precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3),
                                     "f1": round(float(f[i]), 3), "support": int(sup[i])} for i, lab in enumerate(labels)},
        "most_confused": [{"true": t, "predicted": q, "count": c} for c, t, q in sorted(off, reverse=True)[:10]],
        "labels": [classes[lab] for lab in labels],
        "confusion_matrix": cm.tolist(),
    }


def system_metrics(z, sets, test, proba_single_full, proba_pair_full, classes):
    """End-to-end over every test image, routed like the live app. proba_*_full: (n, len(classes)) or None
    rows; a missed detection counts as wrong."""
    y = np.array([classes.index(c) if c in classes else -1 for c in z["label"]])
    idx = np.where(test)[0]
    proba = np.zeros((len(idx), len(classes)))
    routed_pair = 0
    for k, i in enumerate(idx):
        if sets["found2"][i] and proba_pair_full[i] is not None and use_pair(sets["geoms"][i]):
            proba[k] = proba_pair_full[i]
            routed_pair += 1
        elif sets["found1"][i]:
            proba[k] = proba_single_full[i]
        # else: no hand found -> all zeros -> argmax 0, counted wrong below
    y_t = y[idx].copy()
    none = ~sets["found1"][idx]
    y_eval = np.where(none, -1, y_t)
    m = classification_metrics(y_eval, proba, classes)
    m["hand_found_rate"] = round(float(1 - none.mean()), 4)
    m["routed_to_pair"] = routed_pair
    # macro numbers per category on the same routed predictions
    pred = proba.argmax(1)
    for part, mask in (("asamyuta", sets["is_single"][idx]), ("samyuta", sets["is_pair"][idx])):
        m[f"{part}_accuracy"] = round(float((pred[mask] == y_eval[mask]).mean()), 4) if mask.any() else None
    return m


def train_landmark(name, z, sets, single_all=True, log=print):
    """single_all: the one-hand model also learns the double-hand classes from the largest hand, so a samyuta
    photo where the detector finds only one hand (overlapping hands) can still be recognised."""
    rng = np.random.default_rng(SEED)
    split = z["split"]
    single_cls = sets["single_cls"] + (sets["pair_cls"] if single_all else [])
    in_single = sets["found1"] & (np.isin(z["label"], single_cls))
    tr_s = in_single & (split == "train")
    va_s = in_single & (split == "val")
    te_s = sets["found1"] & sets["is_single"] & (split == "test")   # report single-hand metrics on asamyuta only
    single, S1, y1, fit1 = _fit_part(name, sets["Xs"], z["label"], single_cls, tr_s, va_s, rng)
    tr_p = sets["found2"] & sets["is_pair"] & (split == "train")
    va_p = sets["found2"] & sets["is_pair"] & (split == "val")
    te_p = sets["found2"] & sets["is_pair"] & (split == "test")
    pair, S2, y2, fit2 = _fit_part(name, sets["Xp"], z["label"], sets["pair_cls"], tr_p, va_p, rng)

    classes = sets["single_cls"] + sets["pair_cls"]
    t = time.time()
    p1 = single["model"].predict_proba(S1[te_s])
    p2 = pair["model"].predict_proba(S2[te_p])
    latency_ms = (time.time() - t) * 1000 / max(1, te_s.sum() + te_p.sum())

    m_single = classification_metrics(y1[te_s], p1, single_cls, eval_labels=range(len(sets["single_cls"])))
    m_pair = classification_metrics(y2[te_p], p2, sets["pair_cls"])
    # full-class probabilities for the routed system metric
    n = len(z["label"])
    full_s = np.zeros((n, len(classes)))
    full_p = [None] * n
    test = split == "test"
    ts = sets["found1"] & test
    full_s[np.where(ts)[0], :len(single_cls)] = single["model"].predict_proba(S1[ts])
    tp = np.where(sets["found2"] & test)[0]
    if len(tp):
        pp = pair["model"].predict_proba(S2[tp])
        for k, i in enumerate(tp):
            v = np.zeros(len(classes))
            v[len(sets["single_cls"]):] = pp[k]
            full_p[i] = v
    m_system = system_metrics(z, sets, test, full_s, full_p, classes)

    clf = SklearnLandmarkClassifier(name)
    meta = {"name": name, "about": clf.about, "classes": classes, "trained_on": "Kaggle " + "krithi9977 (train split)",
            "fit_seconds": round(fit1 + fit2, 1), "latency_ms_per_hand": round(latency_ms, 3),
            "n_train": {"single": int(tr_s.sum()), "pair": int(tr_p.sum())}, "single_includes_pair_classes": single_all,
            "metrics": {"single": m_single, "pair": m_pair, "system": m_system}}
    clf.save(single, pair, meta)
    meta["size_mb"] = round((clf.dir / "model.joblib").stat().st_size / 1e6, 2)
    (clf.dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"  {name}: single acc {m_single['accuracy']:.3f} F1 {m_single['f1_macro']:.3f} | pair acc "
        f"{m_pair['accuracy']:.3f} F1 {m_pair['f1_macro']:.3f} | system acc {m_system['accuracy']:.3f}")
    return meta
