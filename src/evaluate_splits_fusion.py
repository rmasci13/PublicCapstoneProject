"""Evaluates a finished FUSION run (the folder fusion_e2e.py writes) on the train split, the val split and the test set.

For each split it prints and saves: number of images, malignant recall, malignant precision, malignant F1, malignant F2, benign recall, benign
precision, accuracy, overall F1 (macro: the average of the malignant-class and benign-class F1) and AUC.

Run from the src folder:   python evaluate_splits_fusion.py     (edit the settings below first)

Notes
- Images use the eval transform (no augmentation) and the cutoff stored in the run's config.json (0.5).
- Run the TEST set only once, after the final model is chosen. Leave TEST_LABELS_CSV = None until then and it is skipped.
- Test set: images with diagnosis UNK are dropped (they have no benign/malignant label)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from config import DEVICE
from dataset import get_transforms
from fusion_e2e import FusionDataset, FusionModel, strip_head
from inference.metadata import SEX_VALUES, SITE_VALUES, build_meta_vector
from models import get_model

# ---------------------------------------------------------------------------------------------
RUN_DIR = Path("results/RunsOnFinalSettings/Prev-BEST-2026-11-11_2128_FUSION-E2E_EfficientNetB2_Tune+ComplexMLP")

# Test set: the two original Kaggle files, used as downloaded. Leave TEST_LABELS_CSV = None to skip the test set.
TEST_LABELS_CSV = "../data/raw/test/ISIC_2019_Test_GroundTruth.csv"
TEST_METADATA_CSV = "../data/raw/test/ISIC_2019_Test_Metadata.csv"
TEST_IMAGE_DIR = "../data/raw/test/ISIC_2019_Test_Input"
NUM_WORKERS = 4
BATCH_SIZE = 32
# ---------------------------------------------------------------------------------------------

MALIGNANT = {"MEL", "BCC", "AK", "SCC"}
BENIGN = {"NV", "BKL", "DF", "VASC"}


def load_fusion(run_dir):
    """Rebuilds the fusion model from the run's config.json and loads its saved weights."""
    cfg = json.load(open(run_dir / "config.json"))
    size, n_meta = int(cfg["IMAGE_SIZE"]), len(cfg["metadata_features"])

    def encoder(name, example, **kwargs):
        model = get_model(name, num_classes=2, **kwargs)
        strip_head(model)
        model.eval()
        with torch.no_grad():
            return model, int(model(example).shape[1])

    cnn, cnn_dim = encoder(cfg["CNN_MODEL"], torch.zeros(2, 3, size, size))
    mlp, mlp_dim = encoder(cfg["MLP_MODEL"], torch.zeros(2, n_meta), input_dim=n_meta)
    model = FusionModel(cnn, cnn_dim, mlp, mlp_dim, hidden=cfg["HEAD_HIDDEN"], dropout=cfg["HEAD_DROPOUT"])
    model.load_state_dict(torch.load(run_dir / "model_weights.pt", map_location="cpu"))
    return model.to(DEVICE).eval(), cfg


def make_test_df(labels_csv, metadata_csv, feature_names):
    """Test csv -> the same format as train/val_metadata.csv: the model's metadata columns (built with the same age
    scaling and one-hot encoding as training), plus image, diagnosis and BinaryTarget. UNK rows are dropped."""
    labels, meta = pd.read_csv(labels_csv), pd.read_csv(metadata_csv)
    raw = labels.merge(meta, on="image", how="inner", validate="one_to_one")
    if not (len(raw) == len(labels) == len(meta)):
        raise ValueError(f"Labels ({len(labels)}) and metadata ({len(meta)}) files don't match up on 'image' ({len(raw)})")
    label_cols = sorted(MALIGNANT | BENIGN | {"UNK"})
    assert (raw[label_cols].sum(axis=1) == 1).all(), "every image should have exactly one label set to 1"
    raw["diagnosis"] = raw[label_cols].idxmax(axis=1)
    missing = [c for c in ["image", "age_approx", "sex", "anatom_site_general"] if c not in raw.columns]
    if missing:
        raise ValueError(f"Test csv is missing columns {missing}; it has {list(raw.columns)}")
    n_all = len(raw)
    raw = raw[raw["diagnosis"].isin(MALIGNANT | BENIGN)].reset_index(drop=True)
    print(f"Test set: {n_all} images, {n_all - len(raw)} dropped (UNK), {len(raw)} used.")

    sex = raw["sex"].astype(str).str.lower().where(raw["sex"].notna(), "unknown")
    sex = sex.where(sex.isin(SEX_VALUES), "unknown")
    site = raw["anatom_site_general"].where(raw["anatom_site_general"].isin(SITE_VALUES), "unknown")
    print(f"  blank/unrecognised: age {int(raw['age_approx'].isna().sum())}, sex {int((sex == 'unknown').sum())}, "
          f"site {int((site == 'unknown').sum())}")
    vectors = [build_meta_vector(feature_names, s, None if pd.isna(a) else float(a), t)
               for s, a, t in zip(sex, raw["age_approx"], site)]
    df = pd.DataFrame(np.array(vectors), columns=feature_names)
    df["image"], df["diagnosis"] = raw["image"].values, raw["diagnosis"].values
    df["BinaryTarget"] = raw["diagnosis"].isin(MALIGNANT).astype(int).values
    return df


@torch.no_grad()
def predict(model, df, image_dir, feature_names, image_size):
    _, eval_tf = get_transforms(image_size)
    ds = FusionDataset(df, image_dir, eval_tf)
    assert list(ds.feature_cols) == list(feature_names), "metadata columns differ from what the model was trained on"
    probs, labels = [], []
    for images, meta, y, _ in DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS):
        logits = model(images.to(DEVICE), meta.to(DEVICE))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def metrics(y, p, cutoff):
    pred = (p >= cutoff).astype(int)
    return {"n": len(y),
            "malignant_recall": recall_score(y, pred, pos_label=1),
            "malignant_precision": precision_score(y, pred, pos_label=1, zero_division=0),
            "benign_recall": recall_score(y, pred, pos_label=0),
            "benign_precision": precision_score(y, pred, pos_label=0, zero_division=0),
            "malignant_f1": f1_score(y, pred, pos_label=1),
            "malignant_f2": fbeta_score(y, pred, beta=2, pos_label=1),
            "accuracy": accuracy_score(y, pred),
            "overall_f1_macro": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p)}


def main():
    model, cfg = load_fusion(RUN_DIR)
    features, cutoff, image_dir = cfg["metadata_features"], float(cfg.get("CUTOFF", 0.5)), cfg["IMAGE_DIR"]

    splits = {"train": (pd.read_csv(cfg["TRAIN_METADATA_CSV"]), image_dir),
              "val": (pd.read_csv(cfg["VAL_METADATA_CSV"]), image_dir)}
    if TEST_LABELS_CSV:
        splits["test"] = (make_test_df(TEST_LABELS_CSV, TEST_METADATA_CSV, features), TEST_IMAGE_DIR)

    rows = []
    for name, (df, directory) in splits.items():
        print(f"Evaluating {name} ({len(df)} images)...")
        y, p = predict(model, df, directory, features, int(cfg["IMAGE_SIZE"]))
        rows.append({"split": name, **metrics(y, p, cutoff)})
    table = pd.DataFrame(rows).set_index("split")
    print(f"\n{RUN_DIR.name}  (cutoff {cutoff})\n{table.round(4).to_string()}")
    table.to_csv(RUN_DIR / "split_metrics.csv")
    print(f"\nSaved {RUN_DIR / 'split_metrics.csv'}")


if __name__ == "__main__":   # required on Windows because of DataLoader workers
    main()