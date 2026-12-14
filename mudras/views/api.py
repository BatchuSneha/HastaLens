"""JSON API (thin), for scripts and tests: POST /api/recognize, POST /api/predictions/<id>/decision."""
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from ..models import Prediction
from ..services.feedback import FeedbackError, record_decision
from ..services.recognizer import recognize
from ..services.serializers import recognition_dict


@csrf_exempt
@require_POST
def recognize_api(request):
    f = request.FILES.get("image")
    if not f:
        return JsonResponse({"error": "send the photo as multipart field 'image'"}, status=400)
    rec = recognize(f.read(), f.name, request.POST.get("detector") or None, request.POST.get("classifier") or None)
    return JsonResponse(recognition_dict(rec, request), status=200 if rec.status != "rejected" else 422)


@csrf_exempt
@require_POST
def decision_api(request, pred_id):
    pred = get_object_or_404(Prediction, id=pred_id)
    verdict = request.POST.get("verdict")
    if verdict not in ("correct", "incorrect"):
        return JsonResponse({"error": "verdict must be 'correct' or 'incorrect'"}, status=400)
    try:
        d = record_decision(pred, verdict == "correct", request.POST.get("corrected", ""), request.POST.get("comment", ""))
    except FeedbackError as e:
        return JsonResponse({"error": str(e)}, status=400)
    return JsonResponse({"id": d.id, "prediction": pred.id, "is_correct": d.is_correct,
                         "corrected": d.corrected_mudra.slug if d.corrected_mudra else None, "comment": d.comment})
