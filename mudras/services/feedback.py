"""User feedback on predictions. Every decision is kept (history), and the latest one for a prediction also
labels its crop as a LabeledImage(source=user_feedback), ready to be added to training data."""
from django.db import transaction

from ..models import Decision, LabeledImage, Mudra, Prediction


class FeedbackError(ValueError):
    pass


def record_decision(prediction: Prediction, is_correct: bool, corrected_slug: str = "", comment: str = "") -> Decision:
    comment = (comment or "").strip()[:2000]
    corrected = None
    if not is_correct and corrected_slug:
        corrected = Mudra.objects.filter(slug=corrected_slug).first()
        if corrected is None:
            raise FeedbackError(f"Unknown mudra {corrected_slug!r}.")
    if not is_correct and corrected is None and not comment:
        raise FeedbackError("Tell us what's wrong: pick the correct mudra or add a comment.")
    with transaction.atomic():
        d = Decision.objects.create(prediction=prediction, is_correct=is_correct, corrected_mudra=corrected,
                                    comment=comment)
        label_mudra = prediction.mudra if is_correct else corrected
        if prediction.crop_path:
            if label_mudra is not None:
                LabeledImage.objects.update_or_create(path=prediction.crop_path, defaults={
                    "mudra": label_mudra, "label": label_mudra.slug, "source": LabeledImage.FEEDBACK,
                    "dataset": "user uploads", "split": "", "model_version": prediction.recognition.model_version,
                    "decision": d, "license": "Uploaded by app user"})
            else:  # marked wrong without a correct label: no usable label any more
                LabeledImage.objects.filter(path=prediction.crop_path, source=LabeledImage.FEEDBACK).delete()
    return d


def latest_decision(prediction: Prediction):
    return prediction.decisions.first()  # Decision.Meta.ordering = newest first
