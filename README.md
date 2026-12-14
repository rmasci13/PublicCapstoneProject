# Early Skin Cancer Detection via Explainable Deep Transfer Learning

A web application that classifies a skin lesion image, together with basic patient metadata, as higher or lower risk of malignancy. It shows Grad-CAM and LIME explanations and an LLM-written plain-language summary. M.S. capstone project, Hofstra University.

> **Disclaimer:** This is a research prototype, **not** a diagnostic tool and **not** a substitute for evaluation by a dermatologist. It can be wrong.

## Running the web app

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Set environment variables** (keep real keys out of the repository)

Windows (PowerShell):
```powershell
$env:GEMINI_API_KEY="your-api-key"
$env:GEMINI_MODEL="gemini-model-name"
```

macOS / Linux:
```bash
export GEMINI_API_KEY="your-api-key"
export GEMINI_MODEL="gemini-model-name"
```

**3. Start the server**

```bash
cd webapp
python manage.py runserver --noreload
```

Then open http://127.0.0.1:8000/.

The trained model weights must be present for predictions to work.

## How it works

1. **Image branch:** EfficientNet-B2, pretrained on ImageNet and fine-tuned on dermoscopic images.
2. **Metadata branch:** a multilayer perceptron (MLP) using age, sex and anatomical site.
3. **Fusion:** features from both branches are concatenated and passed to an MLP head for binary (benign / malignant) prediction.
4. **Explainability:** Grad-CAM (gradient-based) and LIME (perturbation-based) heatmaps.
5. **Summary:** model outputs are sent to the Google Gemini API, which writes a plain-language explanation.

## Dataset

[ISIC 2019 Challenge](https://challenge.isic-archive.com/landing/2019/)

| Split | Images |
|---|---|
| Train + validation | 25,134 (after removing 197 images with stickers) |
| Test | 6,191 (after excluding 2,047 UNK images) |

- Eight diagnoses grouped into malignant (MEL, BCC, AK, SCC) and benign (NV, BKL, VASC, DF)
- Train/validation split grouped by lesion to prevent leakage, and stratified by diagnosis
- Black-border cropping, resizing and data augmentation; class weighting for imbalance

## Models compared

Linear baseline, metadata MLPs, custom CNNs, ResNet18, ResNet50, EfficientNet-B0, EfficientNet-B2 and the fusion model, but used a fusion model as the metadata showed some predictive value in the MLP tests.

## Final model results

| Metric | Validation | Test |
|---|---|---|
| ROC-AUC | 0.913 | 0.890 |
| Malignant recall | 0.861 | 0.876 |
| Malignant F1 | 0.781 | 0.802 |

Adding metadata did not meaningfully improve on EfficientNet-B2 alone.

## Limitations

- Some benign diagnoses (BKL, DF) are often predicted malignant, and some melanomas are missed.
- Heatmaps can highlight areas that are not meaningful.

## Tech stack

Python, PyTorch, Torchvision, scikit-learn, NumPy, pandas, Grad-CAM, LIME, Django, Google Gemini API
