"""HTML pages (thin: parse the request, call services, render)."""
from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods, require_POST

from ..models import Mudra, Prediction, Recognition
from ..services import glossary, reports
from ..services.feedback import FeedbackError, latest_decision, record_decision
from ..services.recognizer import recognize


@require_http_methods(["GET", "POST"])
def recognize_page(request):
    if request.method == "POST":
        f = request.FILES.get("image")
        if not f:
            messages.error(request, "Choose or drop a photo first.")
            return redirect("mudras:recognize")
        rec = recognize(f.read(), f.name)
        return redirect("mudras:result", rec.id)
    return render(request, "mudras/recognize.html", {"tab": "recognize", "recent": reports.history(8),
                                                      "stats": reports.stats()})


def result_page(request, rec_id):
    rec = get_object_or_404(Recognition.objects.select_related("upload", "model_version"), id=rec_id)
    preds = list(rec.predictions.select_related("mudra").all())
    gestures = rec.result.get("gestures", [])
    items = [{"p": p, "g": gestures[k] if k < len(gestures) else {}, "decision": latest_decision(p)}
             for k, p in enumerate(preds)]
    out_of_vocab = [it for it in items if not it["p"].in_vocabulary]
    return render(request, "mudras/result.html", {
        "tab": "recognize", "rec": rec, "items": items, "out_of_vocab": out_of_vocab,
        "show_popup": rec.status == Recognition.UNKNOWN or bool(out_of_vocab),
        "all_mudras": Mudra.objects.all(), "steps": rec.result.get("steps", [])})


@require_POST
def feedback(request, pred_id):
    pred = get_object_or_404(Prediction, id=pred_id)
    verdict = request.POST.get("verdict")
    if verdict not in ("correct", "incorrect"):
        messages.error(request, "Mark the prediction as right or wrong.")
    else:
        try:
            record_decision(pred, verdict == "correct", request.POST.get("corrected", ""),
                            request.POST.get("comment", ""))
            messages.success(request, "Thanks, your feedback was saved.")
        except FeedbackError as e:
            messages.error(request, str(e))
    return redirect(reverse("mudras:result", args=[pred.recognition_id]) + f"#pred-{pred.id}")


def glossary_page(request):
    return render(request, "mudras/glossary.html", {"tab": "glossary", "groups": reports.glossary_rows(),
                                                    "q": request.GET.get("q", "")[:100],
                                                    "reference_links": glossary.REFERENCE_LINKS})


def mudra_page(request, slug):
    m = get_object_or_404(Mudra, slug=slug)
    components = list(Mudra.objects.filter(slug__in=m.composed_of)) if m.composed_of else []
    used_in = [x for x in Mudra.objects.filter(category=Mudra.SAMYUTA) if m.slug in x.composed_of]
    return render(request, "mudras/mudra.html", {"tab": "glossary", "m": m, "gallery": reports.mudra_gallery(m),
                                                 "components": components, "used_in": used_in,
                                                 "wiki_link": glossary.wikipedia_link(m.slug),
                                                 "reference_links": glossary.REFERENCE_LINKS[:2],
                                                 "kaggle_url": reports.KAGGLE_URL})


def models_page(request):
    return render(request, "mudras/models.html", {"tab": "models", "rows": reports.model_rows(),
                                                  "detector_links": reports.DETECTOR_LINKS,
                                                  "metric_links": reports.METRIC_LINKS})


def history_page(request):
    f = {k: request.GET.get(k, "").strip()[:80] for k in ("mudra", "status", "classifier")}
    mudra = Mudra.objects.filter(slug=f["mudra"]).first() if f["mudra"] else None
    recs = reports.history(200, mudra=f["mudra"] or None, status=f["status"] or None,
                           classifier=f["classifier"] or None)
    return render(request, "mudras/history.html", {"tab": "history", "recs": recs, "filters": f,
                                                   "filter_mudra": mudra, "statuses": reports.HISTORY_STATUSES,
                                                   "filtered": any(f.values())})
