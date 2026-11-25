import io
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase
from PIL import Image

FAKE_RESULT = {"probability": 0.71, "tier": "higher", "label": "Higher risk", "gradcam_target": "malignant", "gradcam_png": None, "lime_png": None,
               "facts": {"model_score": 0.71, "risk_tier": "higher", "risk_label": "Higher risk",
                         "age": 45, "sex": "female", "site": "head/neck"}}
FAKE_SUMMARY = {"text": "Test summary. Not a diagnosis; see a dermatologist.", "source": "template"}


def _png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (180, 90, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


def _upload():
    return SimpleUploadedFile("lesion.png", _png_bytes(), content_type="image/png")


# The real model is replaced by fakes here, so these tests are fast and need no weights.
@patch("predictor.views.llm_summary", return_value=FAKE_SUMMARY)
@patch("predictor.views.analyze", return_value=FAKE_RESULT)
class IndexPageTests(SimpleTestCase):
    def test_get_shows_form_and_disclaimer(self, _analyze, _llm):
        response = self.client.get("/")
        self.assertContains(response, "Lesion photo")
        self.assertContains(response, "not a medical diagnostic tool")
        self.assertNotContains(response, "Plain-language summary")

    def test_valid_post_shows_results(self, _analyze, _llm):
        response = self.client.post("/", {"image": _upload(), "sex": "female", "age": "45", "site": "head/neck"})
        self.assertContains(response, "Higher risk")
        self.assertContains(response, "0.71")
        self.assertContains(response, "Grad-CAM")
        self.assertContains(response, "LIME")
        self.assertContains(response, "Test summary.")

    def test_missing_fields_rejected(self, _analyze, _llm):
        response = self.client.post("/", {"sex": "", "site": ""})
        self.assertContains(response, "This field is required")
        _analyze.assert_not_called()

    def test_age_is_optional(self, _analyze, _llm):
        response = self.client.post("/", {"image": _upload(), "sex": "male", "age": "", "site": "unknown"})
        self.assertContains(response, "not given")
        self.assertIsNone(_analyze.call_args[0][1]["age"])
