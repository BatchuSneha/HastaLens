"""Metadata for the mudra recognizer. Image blobs live on disk under settings.DATA_DIR; rows store
paths relative to DATA_DIR so the data folder can be moved as a whole."""
from django.db import models


class Mudra(models.Model):
    """One hasta in the glossary (built from data/glossary/mudras.json by `manage.py build_glossary`)."""
    ASAMYUTA, SAMYUTA = "asamyuta", "samyuta"
    CATEGORIES = [(ASAMYUTA, "Asamyuta (single hand)"), (SAMYUTA, "Samyuta (double hand)")]

    slug = models.SlugField(unique=True)
    name = models.CharField(max_length=80)
    aliases = models.JSONField(default=list, blank=True)          # other spellings / dataset folder names
    category = models.CharField(max_length=10, choices=CATEGORIES)
    number = models.PositiveSmallIntegerField(null=True, blank=True)  # order in Abhinaya Darpana / book
    meaning = models.CharField(max_length=120, blank=True)
    definition = models.TextField(blank=True)
    shape = models.TextField(blank=True)                          # short plain-English hand shape
    uses = models.JSONField(default=list, blank=True)
    composed_of = models.JSONField(default=list, blank=True)      # samyuta: component asamyuta slugs
    relation = models.CharField(max_length=40, blank=True)        # samyuta: spatial relation key
    relation_text = models.CharField(max_length=200, blank=True)
    reference_image = models.CharField(max_length=300, blank=True)  # path under DATA_DIR
    sources = models.JSONField(default=list, blank=True)
    recognizable = models.BooleanField(default=False)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["category", "number", "name"]

    def __str__(self):
        return self.name


class ModelVersion(models.Model):
    """A trained (detector, classifier) combination and its evaluation metrics."""
    name = models.CharField(max_length=80, unique=True)          # e.g. landmark_mlp@2026-11-29
    detector = models.CharField(max_length=40)
    classifier = models.CharField(max_length=40)
    weights_path = models.CharField(max_length=300, blank=True)   # under DATA_DIR
    trained_on = models.CharField(max_length=200, blank=True)
    classes = models.JSONField(default=list)
    metrics = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.name


class Upload(models.Model):
    """An image a user submitted. Stored once per content hash."""
    sha256 = models.CharField(max_length=64, unique=True)
    image_path = models.CharField(max_length=300)                 # under DATA_DIR
    original_name = models.CharField(max_length=255, blank=True)
    width = models.PositiveIntegerField(default=0)
    height = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.original_name or self.sha256[:10]}"


class Recognition(models.Model):
    """One run of the pipeline on an upload (an upload can be re-run with another model)."""
    OK, REJECTED, UNKNOWN = "ok", "rejected", "unknown"
    STATUSES = [(OK, "Recognised"), (REJECTED, "Rejected input"), (UNKNOWN, "Not a known hasta")]

    upload = models.ForeignKey(Upload, on_delete=models.CASCADE, related_name="recognitions")
    model_version = models.ForeignKey(ModelVersion, null=True, on_delete=models.SET_NULL)
    detector = models.CharField(max_length=40)
    classifier = models.CharField(max_length=40)
    status = models.CharField(max_length=10, choices=STATUSES)
    reject_reasons = models.JSONField(default=list, blank=True)
    quality = models.JSONField(default=dict, blank=True)
    result = models.JSONField(default=dict, blank=True)           # full pipeline output (for the result page)
    annotated_path = models.CharField(max_length=300, blank=True)
    elapsed_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class Prediction(models.Model):
    """A labelled gesture in a recognition: one hand (asamyuta) or a hand pair (samyuta)."""
    recognition = models.ForeignKey(Recognition, on_delete=models.CASCADE, related_name="predictions")
    kind = models.CharField(max_length=10, choices=Mudra.CATEGORIES)
    mudra = models.ForeignKey(Mudra, null=True, on_delete=models.SET_NULL)
    label = models.CharField(max_length=80)                       # classifier class id or samyuta slug
    confidence = models.FloatField()
    top_k = models.JSONField(default=list)                        # [{"label", "mudra", "p"}]
    hand_indices = models.JSONField(default=list)                 # which detected hands
    bbox = models.JSONField(default=list)                         # [x0, y0, x1, y1] original pixels
    crop_path = models.CharField(max_length=300, blank=True)
    reasoning = models.JSONField(default=list)
    in_vocabulary = models.BooleanField(default=True)             # False -> "not in Abhinaya Darpana" popup
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["recognition", "id"]


class Decision(models.Model):
    """User feedback on a prediction: right/wrong, corrected label, free-text comment."""
    prediction = models.ForeignKey(Prediction, on_delete=models.CASCADE, related_name="decisions")
    is_correct = models.BooleanField()
    corrected_mudra = models.ForeignKey(Mudra, null=True, blank=True, on_delete=models.SET_NULL)
    comment = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class LabeledImage(models.Model):
    """Any image with a known mudra label: dataset images, glossary references, confirmed user uploads.
    model_version records which model produced/confirmed the label for user-feedback rows."""
    KAGGLE, GLOSSARY, WIKIMEDIA, FEEDBACK = "kaggle", "glossary", "wikimedia", "user_feedback"
    SOURCES = [(KAGGLE, "Kaggle dataset"), (GLOSSARY, "Glossary book"), (WIKIMEDIA, "Wikimedia Commons"),
               (FEEDBACK, "User feedback")]

    path = models.CharField(max_length=400, unique=True)          # under DATA_DIR
    mudra = models.ForeignKey(Mudra, null=True, on_delete=models.SET_NULL, related_name="labeled_images")
    label = models.CharField(max_length=80)                       # raw label (dataset class id)
    source = models.CharField(max_length=20, choices=SOURCES)
    dataset = models.CharField(max_length=120, blank=True)
    license = models.CharField(max_length=120, blank=True)
    attribution = models.TextField(blank=True)
    split = models.CharField(max_length=10, blank=True)           # train / val / test / ""
    is_augmented = models.BooleanField(default=False)
    model_version = models.ForeignKey(ModelVersion, null=True, blank=True, on_delete=models.SET_NULL)
    decision = models.ForeignKey(Decision, null=True, blank=True, on_delete=models.SET_NULL)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["source", "split"]), models.Index(fields=["label"])]
