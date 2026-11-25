import base64
import io

from django.shortcuts import render
from PIL import Image

from .forms import LesionForm
from .services import analyze, llm_summary


def _preview_png(image, max_side=500):
    """Small base64 preview of the uploaded image, so it can be shown without saving anything to disk."""
    preview = image.copy()
    preview.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def index(request):
    if request.method != "POST":
        return render(request, "predictor/index.html", {"form": LesionForm()})

    form = LesionForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, "predictor/index.html", {"form": form})

    metadata = {"sex": form.cleaned_data["sex"], "age": form.cleaned_data["age"], "site": form.cleaned_data["site"]}
    image = Image.open(form.cleaned_data["image"]).convert("RGB")

    result = analyze(image, metadata)
    summary = llm_summary(result, metadata)
    return render(request, "predictor/index.html", {
        "form": form, "result": result, "summary": summary, "metadata": metadata,
        "preview_png": _preview_png(image),
    })
