from django.urls import path

from .views import api, pages

app_name = "mudras"
urlpatterns = [
    path("", pages.recognize_page, name="recognize"),
    path("result/<int:rec_id>/", pages.result_page, name="result"),
    path("prediction/<int:pred_id>/feedback/", pages.feedback, name="feedback"),
    path("glossary/", pages.glossary_page, name="glossary"),
    path("glossary/<slug:slug>/", pages.mudra_page, name="mudra"),
    path("models/", pages.models_page, name="models"),
    path("history/", pages.history_page, name="history"),
    path("api/recognize", api.recognize_api, name="api_recognize"),
    path("api/predictions/<int:pred_id>/decision", api.decision_api, name="api_decision"),
]
