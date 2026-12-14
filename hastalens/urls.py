import re

from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.templatetags.static import static
from django.views.generic import RedirectView
from django.views.static import serve

# Images under DATA_DIR are served by Django for this single-user MVP (also with DEBUG off). Only the folders
# that hold pictures are exposed, never the database or model files. Behind a real web server, map /media/ there.
MEDIA_DIRS = "uploads|crops|annotated|glossary|sources|features"
urlpatterns = [
    path("admin/", admin.site.urls),
    path("favicon.ico", RedirectView.as_view(url=static("mudras/brand/favicon.ico"), permanent=True)),
    re_path(rf"^media/(?P<path>(?:{MEDIA_DIRS})/.+\.(?:jpe?g|png|webp))$", serve,
            {"document_root": settings.MEDIA_ROOT}),
    path("", include("mudras.urls")),
]
