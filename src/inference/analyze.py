"""analyze(): the model side of the web app. Django-free: it loads your saved FUSION run once, then for one
uploaded image + metadata returns the malignant probability, a Grad-CAM overlay and a LIME overlay.

Usage from the web app (see webapp/predictor/services.py):
    analyzer = get_analyzer(run_dir)                       # loads the model the first time, reuses it after
    result = analyzer.analyze(pil_image, sex, age, site)   # dict, see analyze() below

It rebuilds the model exactly like evaluate_interpretability_fusion.py does (encoders + head from the run's
config.json, then the saved weights), and processes images with the same eval transform the model was trained with.
Run check_analyze.py first to confirm it reproduces your saved val predictions."""

import base64
import io
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from skimage.segmentation import mark_boundaries

from border_crop import CropBlackBorder
from config import DEVICE, HAS_CROP
from dataset import get_transforms
from fusion_e2e import FusionModel, strip_head
from models import get_model

from .metadata import build_meta_vector
from .risk import risk_tier, tier_stats


def _build_encoder(model_name, example_input, input_dim=None):
    kwargs = {"input_dim": input_dim} if input_dim is not None else {}
    model = get_model(model_name, num_classes=2, **kwargs)     # weights come from the fusion checkpoint
    strip_head(model)
    model.eval()
    with torch.no_grad():
        dim = int(model(example_input).shape[1])
    return model, dim


class _FixedMetadataModel(nn.Module):
    """Lets Grad-CAM / LIME call model(images): every image in the batch gets the same metadata vector."""

    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.meta = None

    def set_meta(self, meta_vec):
        self.meta = torch.as_tensor(meta_vec, dtype=torch.float32, device=DEVICE).view(1, -1)

    def forward(self, x):
        return self.fusion(x, self.meta.expand(x.shape[0], -1))


def _target_layer(image_encoder, model_name):
    """Last convolutional feature map of the image encoder."""
    if "EfficientNet" in model_name:
        return image_encoder.features[-1]
    if "ResNet" in model_name:
        return image_encoder.layer4[-1]
    head_conv = getattr(getattr(image_encoder, "head", None), "in_conv", None)   # EfficientViT
    if head_conv is not None:
        return head_conv
    convs = [m for m in image_encoder.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise RuntimeError("Could not find a convolutional layer in the image encoder for Grad-CAM.")
    return convs[-1]


def _png_b64(array):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array).astype("uint8")).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class LesionAnalyzer:
    def __init__(self, run_dir, lime_samples=400, lime_segments=40, lime_regions=5, lime_batch=32, lime_seed=0):
        run_dir = Path(run_dir)
        self.cfg = json.load(open(run_dir / "config.json"))
        cfg = self.cfg
        if "HAS_CROP" in cfg and bool(cfg["HAS_CROP"]) != bool(HAS_CROP):
            raise RuntimeError(f"This run was trained with HAS_CROP={cfg['HAS_CROP']} but config.py says {HAS_CROP}. "
                               f"Set config.HAS_CROP to match, or images would be processed differently.")
        self.image_size = int(cfg["IMAGE_SIZE"])
        self.cutoff = float(cfg.get("CUTOFF", 0.5))      # score at/above which the model's PREDICTED class is malignant
        self.features = list(cfg["metadata_features"])
        self.lime_samples, self.lime_segments = lime_samples, lime_segments
        self.lime_regions, self.lime_batch, self.lime_seed = lime_regions, lime_batch, lime_seed

        n_meta = len(self.features)
        cnn, cnn_dim = _build_encoder(cfg["CNN_MODEL"], torch.zeros(2, 3, self.image_size, self.image_size))
        mlp, mlp_dim = _build_encoder(cfg["MLP_MODEL"], torch.zeros(2, n_meta), input_dim=n_meta)
        fusion = FusionModel(cnn, cnn_dim, mlp, mlp_dim, hidden=cfg["HEAD_HIDDEN"], dropout=cfg["HEAD_DROPOUT"])
        fusion.load_state_dict(torch.load(run_dir / "model_weights.pt", map_location="cpu"))
        fusion.to(DEVICE).eval()
        self.fusion = fusion
        self.wrapper = _FixedMetadataModel(fusion).eval()
        self.target_layer = _target_layer(fusion.image_encoder, cfg["CNN_MODEL"])
        _, self.eval_tf = get_transforms(self.image_size)
        self.tier_table = self._load_tier_table(run_dir)
        self._lock = threading.Lock()        # the dev server is threaded; the model + hooks are not thread-safe

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _load_tier_table(run_dir):
        """How the three risk tiers behaved on this run's validation predictions (None if the file is missing)."""
        path = run_dir / "per_image_predictions_val.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        return tier_stats(df["prob_malignant"].values, df["BinaryTarget"].values)

    def _display_image(self, image):
        cropped = CropBlackBorder()(image) if HAS_CROP else image
        return cropped.resize((self.image_size, self.image_size))

    # ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def predict_proba(self, image, meta_vec):
        self.wrapper.set_meta(meta_vec)
        x = self.eval_tf(image).unsqueeze(0).to(DEVICE)
        return float(torch.softmax(self.wrapper(x), dim=1)[0, 1])

    def gradcam(self, image, meta_vec, target_class=1):
        """Overlay of the regions that most supported `target_class` (1 = malignant, 0 = benign). analyze() passes
        the class the model predicted."""
        self.wrapper.set_meta(meta_vec)
        tensor = self.eval_tf(image).unsqueeze(0).to(DEVICE)
        cam = GradCAM(model=self.wrapper, target_layers=[self.target_layer])
        try:
            gray = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(int(target_class))])[0]
        finally:   # remove the hooks so later forward passes (LIME) don't pile up stored activations
            if getattr(cam, "activations_and_grads", None) is not None:
                cam.activations_and_grads.release()
        return show_cam_on_image(np.array(self._display_image(image)) / 255.0, gray, use_rgb=True)

    def lime(self, image, meta_vec, num_samples=None):
        """Overlay of the highest-weight regions: green raises the malignant score, red lowers it."""
        self.wrapper.set_meta(meta_vec)
        shown = self._display_image(image)

        def batch_predict(images):
            batch = torch.stack([self.eval_tf(Image.fromarray(im.astype("uint8"))) for im in images])
            with torch.no_grad():
                return torch.softmax(self.wrapper(batch.to(DEVICE)), dim=1).cpu().numpy()

        segmenter = SegmentationAlgorithm("slic", n_segments=self.lime_segments, compactness=10, sigma=1)
        explanation = lime_image.LimeImageExplainer(random_state=self.lime_seed).explain_instance(
            np.array(shown), batch_predict, top_labels=2, hide_color=None,
            num_samples=num_samples or self.lime_samples, batch_size=self.lime_batch,
            segmentation_fn=segmenter, random_seed=self.lime_seed)
        temp, mask = explanation.get_image_and_mask(label=1, positive_only=False, num_features=self.lime_regions,
                                                    hide_rest=False)
        return (mark_boundaries(temp / 255.0, mask) * 255).astype("uint8")

    # ----------------------------------------------------------------------------------------------
    def analyze(self, image, sex, age, site, with_explanations=True, lime_samples=None):
        """image: PIL.Image. sex: 'female'|'male'|'unknown'. age: number or None. site: one of metadata.SITE_VALUES.
        Returns {probability, tier, label, gradcam_target, gradcam_png, lime_png (base64 PNGs or None), facts (for the summary)}."""
        image = image.convert("RGB")
        meta_vec = build_meta_vector(self.features, sex, age, site)
        with self._lock:
            p = self.predict_proba(image, meta_vec)
            predicted_class = 1 if p >= self.cutoff else 0
            gradcam_png = lime_png = None
            if with_explanations:
                gradcam_png = _png_b64(self.gradcam(image, meta_vec, predicted_class))
                lime_png = _png_b64(self.lime(image, meta_vec, lime_samples))
        tier, label = risk_tier(p)
        return {
            "probability": p,
            "tier": tier,
            "label": label,
            "gradcam_target": "malignant" if predicted_class == 1 else "benign",
            "gradcam_png": gradcam_png,
            "lime_png": lime_png,
            "facts": {
                "model_score": round(p, 3),
                "risk_tier": tier,
                "risk_label": label,
                "gradcam_shows_support_for": "malignant" if predicted_class == 1 else "benign",
                "age": age, "sex": sex, "site": site,
            },
        }


_ANALYZER = None
_ANALYZER_LOCK = threading.Lock()


def get_analyzer(run_dir, **kwargs):
    """Loads the model on first use and keeps it for every later request."""
    global _ANALYZER
    with _ANALYZER_LOCK:
        if _ANALYZER is None:
            _ANALYZER = LesionAnalyzer(run_dir, **kwargs)
        return _ANALYZER
