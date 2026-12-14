"""Fine-tune MobileNetV3-Large on the hand crops saved by `manage.py extract_landmarks`.

Input per image: the crop around the largest hand (single-hand classes), or around both hands when the class is
a double-hand one and two hands were found. One model covers all classes. Class-balanced sampling, light
augmentation, AdamW, a few epochs; runs on Apple MPS when available.
"""
import json
import time

import numpy as np
from django.conf import settings

from .classifiers.cnn import MEAN, STD, SIZE, MobileNetV3Classifier, build_model
from .crop_dataset import CropDataset
from .training import classification_metrics, label_groups, load_features, system_metrics, build_sets


def crop_paths(z, pair_cls):
    paths = []
    for crop, label, n in zip(z["crop"], z["label"], z["n_hands"]):
        if not crop:
            paths.append("")
        elif label in pair_cls and n >= 2:
            paths.append(crop[:-4] + "__pair.jpg")
        else:
            paths.append(crop)
    return np.array(paths)


def _dataset(paths, y, train):
    return CropDataset(settings.DATA_DIR, paths, y, train)


def train_cnn(epochs=5, batch=64, samples_per_epoch=12000, log=print):
    import torch
    z = load_features()
    sets = build_sets(z)
    single_cls, pair_cls = sets["single_cls"], sets["pair_cls"]
    classes = single_cls + pair_cls
    paths = crop_paths(z, pair_cls)
    y = np.array([classes.index(c) for c in z["label"]])
    has = paths != ""
    tr, va, te = (has & (z["split"] == s) for s in ("train", "val", "test"))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    model = build_model(len(classes)).to(dev)
    counts = np.bincount(y[tr], minlength=len(classes))
    w = 1.0 / counts[y[tr]]
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), samples_per_epoch)
    dl_tr = torch.utils.data.DataLoader(_dataset(paths[tr], y[tr], True), batch_size=batch, sampler=sampler,
                                        num_workers=6, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(dl_tr))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    def predict(mask):
        dl = torch.utils.data.DataLoader(_dataset(paths[mask], y[mask], False), batch_size=128, num_workers=6)
        model.eval()
        out = []
        with torch.no_grad():
            for xb, _ in dl:
                out.append(torch.softmax(model(xb.to(dev)), 1).cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(dev)), yb.to(dev))
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict(va).argmax(1) == y[va]).mean())
        log(f"  epoch {ep + 1}/{epochs}: val acc {acc:.3f}  ({time.time() - t0:.0f}s)")
        if acc > best:
            best, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    t = time.time()
    p_te = predict(te)
    latency = (time.time() - t) * 1000 / te.sum()
    idx_te = np.where(te)[0]
    single_mask = np.isin(z["label"][idx_te], single_cls)
    m_all = classification_metrics(y[te], p_te, classes)
    m_single = classification_metrics(y[te][single_mask], p_te[single_mask][:, :len(single_cls)], single_cls)
    m_pair = classification_metrics(y[te][~single_mask] - len(single_cls), p_te[~single_mask][:, len(single_cls):],
                                    pair_cls)
    # Routed system metric: the live app sends a crop around both hands when two touching hands are found.
    full_s = np.zeros((len(y), len(classes)))
    full_p = [None] * len(y)
    for k, i in enumerate(idx_te):
        if paths[i].endswith("__pair.jpg"):
            full_p[i] = p_te[k]
        full_s[i] = p_te[k]
    m_system = system_metrics(z, sets, z["split"] == "test", full_s, full_p, classes)

    clf = MobileNetV3Classifier()
    clf.dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), clf.dir / "model.pt")
    meta = {"name": clf.name, "about": clf.about, "classes": classes, "trained_on": "Kaggle krithi9977 (train split)",
            "epochs": epochs, "best_val_accuracy": round(best, 4), "fit_seconds": round(time.time() - t0, 1),
            "latency_ms_per_hand": round(latency, 2), "device": dev,
            "size_mb": round((clf.dir / "model.pt").stat().st_size / 1e6, 2),
            "n_train": {"all": int(tr.sum())},
            "metrics": {"single": m_single, "pair": m_pair, "all_classes": m_all, "system": m_system}}
    (clf.dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"  cnn_mobilenetv3: single acc {m_single['accuracy']:.3f} | pair acc {m_pair['accuracy']:.3f} | "
        f"system acc {m_system['accuracy']:.3f}")
    return meta
