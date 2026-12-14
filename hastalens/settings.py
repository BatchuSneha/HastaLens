"""Django settings for HastaLens: AI-Powered Bharatanatyam Hasta Recognizer.

All state (SQLite metadata, uploaded images, crops, glossary blobs, model weights) lives under DATA_DIR,
which defaults to ./data and can be pointed elsewhere with the DATA_DIR env var. Deployments replace code
only; DATA_DIR is never rebuilt, so uploads and decisions persist across deployments.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data")).resolve()

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-insecure-key-change-me")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver").split(",")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "mudras",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "hastalens.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "hastalens.wsgi.application"

(DATA_DIR / "db").mkdir(parents=True, exist_ok=True)
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": DATA_DIR / "db" / "mudra.sqlite3",
        # WAL lets readers (e.g. a notebook or BI tool) read while the server writes.
        "OPTIONS": {"init_command": "PRAGMA journal_mode=WAL;", "transaction_mode": "IMMEDIATE"},
    }
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

# Uploaded and derived images are served from DATA_DIR at /media/ (dev server only; see README).
MEDIA_URL = "media/"
MEDIA_ROOT = DATA_DIR

DATA_UPLOAD_MAX_MEMORY_SIZE = 25 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 25 * 1024 * 1024

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Recognition pipeline. Names refer to entries in mudras.services.detection / classifiers registries.
MUDRA = {
    "DETECTOR": os.environ.get("MUDRA_DETECTOR", "mediapipe_hands_pose"),
    "CLASSIFIER": os.environ.get("MUDRA_CLASSIFIER", "landmark_mlp"),
    "MAX_UPLOAD_BYTES": 20 * 1024 * 1024,
    "MIN_SHORT_SIDE": 180,       # px; below this the photo is rejected as too low resolution
    "MIN_SHARPNESS": 25.0,       # Laplacian variance at 512 px; dataset photos 113-336, book scans 29+, 5px blur ~16
    "MIN_BRIGHTNESS": 60,        # too dark if the 95th-percentile grey level is below this (0-255)
    "MAX_BRIGHTNESS": 225,       # overexposed if the 5th-percentile grey level is above this
    "SMALL_HAND_PX": 80,         # long side of a hand box in original pixels; below this, too small to read
    "MIN_CONFIDENCE": 0.45,      # top-1 probability below this -> "not a recognised hasta" popup
}
MEDIA_URL_PREFIX = "/media/"
