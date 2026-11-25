"""Minimal settings: no database, no login, no stored uploads (images are processed in memory and discarded)."""
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent      # .../webapp
PROJECT_ROOT = BASE_DIR.parent                         # your existing project (config.py, models.py, results/ ...)
sys.path.insert(0, str(PROJECT_ROOT))                  # so `import config`, `import models`, `import inference` work

# Dev defaults; for anything beyond your own machine set DJANGO_SECRET_KEY and DJANGO_DEBUG=0 in the environment.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-not-secret-change-me")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = ["predictor"]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
]

ROOT_URLCONF = "lesionsite.urls"

TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
}]

DATABASES = {}          # nothing is stored, so no database is needed

# Uploads stay in memory (never written to disk); reject anything over 10 MB.
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
DATA_UPLOAD_MAX_MEMORY_SIZE = 12 * 1024 * 1024
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
LANGUAGE_CODE = "en-us"

# The final fusion run (the folder holding model_weights.pt + config.json). If you moved it, change the path or set
# LESION_MODEL_RUN_DIR in the environment.
MODEL_RUN_DIR = os.environ.get(
    "LESION_MODEL_RUN_DIR",
    str(PROJECT_ROOT / "results" / "RunsOnFinalSettings" / "BEST_2026-11-16_2002_FUSION-E2E_EfficientNetB2_Tune+ComplexMLP"))
# LIME perturbed images per request: more = steadier but slower (each one is a model pass).
LIME_SAMPLES = int(os.environ.get("LESION_LIME_SAMPLES", "400"))
# Gemini summary. The key and model name come from the environment (set them in the PyCharm run configuration):
#   GEMINI_API_KEY = your key from Google AI Studio
#   GEMINI_MODEL   = a current model id from https://ai.google.dev/gemini-api/docs/models (a "flash" model is fine)
# If either is missing, or the call fails, the page uses a fixed template summary instead.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6ITFgoyF7fQK6nihDJlnuxr2FGrDcBoTWktsfmht8jtRQ")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_TIMEOUT_S = float(os.environ.get("GEMINI_TIMEOUT_S", "20"))
