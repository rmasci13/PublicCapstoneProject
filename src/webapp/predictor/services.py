"""The two hooks the web page calls.

analyze()      runs the real fusion model (see src/inference/analyze.py): probability, Grad-CAM and LIME overlays.
llm_summary()  writes the plain-language summary (Gemini if configured, otherwise a fixed template; see
               src/inference/llm.py). A disclaimer is always included.
"""
from django.conf import settings



def analyze(image, metadata):
    """image: a PIL.Image (RGB). metadata: {"sex": str, "age": int | None, "site": str}.

    Returns a dict with probability, label, gradcam_png, lime_png (base64 PNGs) and facts (for the LLM summary)."""
    from inference.analyze import get_analyzer    # imported here so the model loads on first use, not at startup

    analyzer = get_analyzer(settings.MODEL_RUN_DIR)
    return analyzer.analyze(image, metadata["sex"], metadata["age"], metadata["site"],
                            lime_samples=settings.LIME_SAMPLES)


def llm_summary(result, metadata):
    """Returns {"text": str, "source": "ai" | "template"}. Never raises: any problem falls back to the template."""
    from inference.llm import generate_summary

    return generate_summary(result["facts"], api_key=settings.GEMINI_API_KEY, model=settings.GEMINI_MODEL,
                            timeout_s=settings.GEMINI_TIMEOUT_S)
