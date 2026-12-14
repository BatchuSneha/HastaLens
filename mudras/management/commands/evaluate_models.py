"""Compare all trained classifiers: held-out test metrics (from training) + the full pipeline on the course
book's reference photos (a different source from the training data). Writes DATA_DIR/eval/report.{json,md}."""
import json

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand

from mudras.models import LabeledImage, ModelVersion
from mudras.services.classifiers import available
from mudras.services.glossary import load_json
from mudras.services.quality import decode
from mudras.services.recognizer import analyse
from mudras.services.reports import PROS_CONS


def book_images():
    return [(ref, m["slug"], m["category"]) for m in load_json()["mudras"] if m["recognition"] == "trained"
            for ref in m["reference_images"]]


def commons_images():
    """Captioned Wikimedia Commons photos (manage.py fetch_commons_images) of hastas the models were trained on."""
    trained = {m["slug"]: m["category"] for m in load_json()["mudras"] if m["recognition"] == "trained"}
    return [(li.path, li.mudra.slug, trained[li.mudra.slug])
            for li in LabeledImage.objects.filter(source=LabeledImage.WIKIMEDIA, split="external_test")
            .select_related("mudra") if li.mudra and li.mudra.slug in trained]


def external_eval(classifier, detector, images):
    """Run the app pipeline on each (path, true slug, category); top gesture vs the true hasta."""
    rows = []
    for ref, slug, category in images:
        rgb = decode((settings.DATA_DIR / ref).read_bytes())
        res = analyse(rgb, detector, classifier)
        g = max(res["gestures"], key=lambda g: g["confidence"]) if res["gestures"] else None
        top3 = [t["slug"] for t in g["top_k"]] if g else []
        rows.append({"image": ref, "true": slug, "category": category,
                     "pred": g["slug"] if g else None, "confidence": round(g["confidence"], 3) if g else 0,
                     "hands": len(res["hands"]), "top3_hit": slug in top3})
    n = len(rows)
    correct = sum(r["pred"] == r["true"] for r in rows)
    by_cat = {}
    for cat in ("asamyuta", "samyuta"):
        rs = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(rs), "correct": sum(r["pred"] == r["true"] for r in rs)}
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 3) if n else None,
            "top3": round(sum(r["top3_hit"] for r in rows) / n, 3) if n else None,
            "no_hand": sum(r["hands"] == 0 for r in rows), "by_category": by_cat, "rows": rows}


class Command(BaseCommand):
    help = "Evaluate every trained classifier and write data/eval/report.json + report.md"

    def add_arguments(self, parser):
        parser.add_argument("--detector", default="mediapipe_hands_pose")

    def handle(self, *args, **opts):
        out = settings.DATA_DIR / "eval"
        out.mkdir(parents=True, exist_ok=True)
        report = {}
        for name in available():
            p = settings.DATA_DIR / "models" / name / "meta.json"
            meta = json.loads(p.read_text())
            meta["book_reference"] = external_eval(name, opts["detector"], book_images())
            meta["commons_reference"] = external_eval(name, opts["detector"], commons_images())
            p.write_text(json.dumps(meta, indent=1))
            ModelVersion.objects.filter(classifier=name, is_active=True).update(metrics=meta)
            m = meta["metrics"]
            report[name] = {k: m[k] for k in ("single", "pair", "system")}
            report[name].update({"book_reference": {k: v for k, v in meta["book_reference"].items() if k != "rows"},
                                 "commons_reference": {k: v for k, v in meta["commons_reference"].items() if k != "rows"},
                                 "latency_ms_per_hand": meta.get("latency_ms_per_hand"), "size_mb": meta.get("size_mb")})
            b, c = meta["book_reference"], meta["commons_reference"]
            self.stdout.write(f"{name:18s} system acc {m['system']['accuracy']:.3f}  F1 {m['system']['f1_macro']:.3f}  "
                              f"P {m['system']['precision_macro']:.3f}  R {m['system']['recall_macro']:.3f}  "
                              f"book {b['correct']}/{b['n']}  commons {c['correct']}/{c['n']}")
        (out / "report.json").write_text(json.dumps(report, indent=1))
        (out / "report.md").write_text(markdown(report))
        self.stdout.write(self.style.SUCCESS(f"Wrote {out / 'report.json'} and report.md"))


def markdown(report):
    order = sorted(report, key=lambda n: -report[n]["system"]["f1_macro"])
    L = ["# Model comparison", "",
         "Held-out Kaggle test split (contiguous photo runs never used for training). *System* = every test photo "
         "through the app's routing; a missed hand counts as wrong. P/R/F1 are macro averages over classes. "
         "*Book* and *Commons* = the full pipeline on photos from other sources: the course book's reference "
         "photos and captioned Wikimedia Commons photos (hastas with training data only).", "",
         "| Model | System acc | Precision | Recall | F1 | Top-3 | Single-hand F1 | Double-hand F1 | Book | Commons | ms/hand | MB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = report[n]
        s, b, c = r["system"], r["book_reference"], r["commons_reference"]
        L.append(f"| {n} | {s['accuracy']:.3f} | {s['precision_macro']:.3f} | {s['recall_macro']:.3f} | "
                 f"{s['f1_macro']:.3f} | {s['top3']:.3f} | {r['single']['f1_macro']:.3f} | {r['pair']['f1_macro']:.3f} | "
                 f"{b['correct']}/{b['n']} | {c['correct']}/{c['n']} | {r['latency_ms_per_hand']} | {r['size_mb']} |")
    L += ["", "## Pros and cons", ""]
    for n in order:
        pros, cons = PROS_CONS.get(n, ([], []))
        L += [f"**{n}**", ""] + [f"- + {x}" for x in pros] + [f"- − {x}" for x in cons] + [""]
    return "\n".join(L)
