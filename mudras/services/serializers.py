"""Model -> dict payloads for the JSON API."""
from django.conf import settings


def media_url(request, rel):
    return request.build_absolute_uri(settings.MEDIA_URL_PREFIX + rel) if rel else None


def recognition_dict(rec, request):
    return {
        "id": rec.id, "status": rec.status, "reject_reasons": rec.reject_reasons, "quality": rec.quality,
        "detector": rec.detector, "classifier": rec.classifier, "elapsed_ms": rec.elapsed_ms,
        "image": media_url(request, rec.upload.image_path), "annotated": media_url(request, rec.annotated_path),
        "steps": rec.result.get("steps", []),
        "predictions": [{
            "id": p.id, "kind": p.kind, "mudra": p.label, "name": p.mudra.name if p.mudra else p.label,
            "confidence": round(p.confidence, 4), "top_k": p.top_k, "in_vocabulary": p.in_vocabulary,
            "reasoning": p.reasoning, "uses": p.mudra.uses if p.mudra else [], "bbox": p.bbox,
            "crop": media_url(request, p.crop_path),
        } for p in rec.predictions.select_related("mudra")],
    }
