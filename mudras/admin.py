from django.contrib import admin

from .models import Decision, LabeledImage, ModelVersion, Mudra, Prediction, Recognition, Upload


@admin.register(Mudra)
class MudraAdmin(admin.ModelAdmin):
    list_display = ("number", "name", "category", "meaning", "recognizable")
    list_filter = ("category", "recognizable")
    search_fields = ("name", "slug", "meaning")


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("name", "detector", "classifier", "is_active", "created_at")


@admin.register(Recognition)
class RecognitionAdmin(admin.ModelAdmin):
    list_display = ("id", "upload", "status", "classifier", "elapsed_ms", "created_at")
    list_filter = ("status", "classifier")


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("id", "recognition", "kind", "label", "confidence", "in_vocabulary")
    list_filter = ("kind", "in_vocabulary")


@admin.register(Decision)
class DecisionAdmin(admin.ModelAdmin):
    list_display = ("id", "prediction", "is_correct", "corrected_mudra", "comment", "created_at")
    list_filter = ("is_correct",)


@admin.register(LabeledImage)
class LabeledImageAdmin(admin.ModelAdmin):
    list_display = ("path", "label", "source", "split", "is_augmented")
    list_filter = ("source", "split")
    search_fields = ("path", "label")


admin.site.register(Upload)
