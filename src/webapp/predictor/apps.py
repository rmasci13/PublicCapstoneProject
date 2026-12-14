import sys

from django.apps import AppConfig


class PredictorConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "predictor"

    def ready(self):
        # Load the model when the dev server starts, so the first Analyze click doesn't wait for it.
        if "runserver" not in sys.argv:      # skip for tests / other manage.py commands
            return
        from django.conf import settings
        from inference.analyze import get_analyzer
        get_analyzer(settings.MODEL_RUN_DIR)