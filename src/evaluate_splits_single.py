"""Evaluates a finished NON-fusion run (a CNN-only run or a metadata-MLP-only run, the folders main.py writes) on the
train split, the val split and the test set. For fusion runs use evaluate_splits_fusion.py.

Prints and saves, per split: n, malignant recall/precision/F1/F2, benign recall/precision, accuracy, overall F1 (macro) and AUC.

Run from the src folder:   python evaluate_splits_single.py     (edit the settings below first)

Notes
- Whether the run is a CNN or an MLP is read from its config.json (use_metadata_only).
- Train/val use the same train_metadata.csv / val_metadata.csv as the fusion runs, so every model is scored on the
  same images. For CNN runs it also checks that this val split matches the one main.py would build.
- Run the TEST set only once, after the final model is chosen. Leave TEST_LABELS_CSV = None until then.
- Test set: images with diagnosis UNK are dropped (they have no benign/malignant label)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import DEVICE, HAS_CROP
from dataset import LesionDataset, MetadataLesionDataset, get_transforms, train_val_split
from evaluate_splits_fusion import make_test_df, metrics
from models import get_model

# ---------------------------------------------------------------------------------------------
RUN_DIR = Path("results/RunsOnFinalSettings/2026-11-21_2250_M-FlatLinearBaseline_binary_S-size-25134_E-50")

TRAIN_METADATA_CSV = "../data/processed/train_metadata.csv"
VAL_METADATA_CSV = "../data/processed/val_metadata.csv"

# Test set: the two original Kaggle files, used as downloaded. Leave TEST_LABELS_CSV = None to skip the test set.
TEST_LABELS_CSV = "../data/raw/test/ISIC_2019_Test_GroundTruth.csv"
TEST_METADATA_CSV = "../data/raw/test/ISIC_2019_Test_Metadata.csv"
TEST_IMAGE_DIR = "../data/raw/test/ISIC_2019_Test_Input"
NUM_WORKERS = 4
BATCH_SIZE = 32
# ---------------------------------------------------------------------------------------------


def load_model(run_dir):
    cfg = json.load(open(run_dir / "config.json"))
    if cfg.get("classification_mode", "binary") != "binary":
        raise ValueError("This script is for binary runs only.")
    if "model" not in cfg:
        raise ValueError("This doesn't look like a main.py run folder (is it a fusion run? use evaluate_splits_fusion.py).")
    metadata_only = bool(cfg["use_metadata_only"])
    if not metadata_only and cfg.get("transform_has_CropBlackBorder", HAS_CROP) != HAS_CROP:
        raise ValueError(f"Run used CropBlackBorder={cfg['transform_has_CropBlackBorder']} but config.py has HAS_CROP={HAS_CROP}. "
                         "Change HAS_CROP in config.py to match the run.")
    return cfg, metadata_only


def check_val_split_matches(cfg):
    """main.py builds its val set with train_val_split on processed_data_path. Make sure val_metadata.csv is the same set."""
    built = train_val_split(pd.read_csv(cfg["processed_data_path"]), stratify_col="risk_level")[1]
    same = set(built["image"]) == set(pd.read_csv(VAL_METADATA_CSV)["image"])
    print("Val split check:", "OK, matches the split main.py builds." if same else
          "WARNING: val_metadata.csv is NOT the same set as this run's val split; val numbers would be unreliable "
          "(train images may be in it).")


@torch.no_grad()
def predict(model, df, image_dir, metadata_only, image_size):
    if metadata_only:
        ds = MetadataLesionDataset(df, classification_mode="binary")
    else:
        _, eval_tf = get_transforms(image_size)
        ds = LesionDataset(df, image_dir, transform=eval_tf, classification_mode="binary")
    probs, labels = [], []
    for inputs, y, _ in DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0 if metadata_only else NUM_WORKERS):
        probs.append(torch.softmax(model(inputs.to(DEVICE)), dim=1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main():
    cfg, metadata_only = load_model(RUN_DIR)
    train_df, val_df = pd.read_csv(TRAIN_METADATA_CSV), pd.read_csv(VAL_METADATA_CSV)
    features = MetadataLesionDataset(train_df, classification_mode="binary").feature_cols

    if metadata_only:
        model = get_model(cfg["model"], num_classes=2, input_dim=len(features))
    else:
        model = get_model(cfg["model"], num_classes=2)
        check_val_split_matches(cfg)
    model.load_state_dict(torch.load(RUN_DIR / "model_weights.pt", map_location="cpu"))
    model = model.to(DEVICE).eval()
    print(f"Loaded {cfg['model']} ({'metadata only' if metadata_only else 'image only'}) from {RUN_DIR.name}")

    image_dir, image_size = cfg.get("image_dir", ""), int(cfg.get("image_size", 350))
    splits = {"train": (train_df, image_dir), "val": (val_df, image_dir)}
    if TEST_LABELS_CSV:
        splits["test"] = (make_test_df(TEST_LABELS_CSV, TEST_METADATA_CSV, features), TEST_IMAGE_DIR)

    rows = []
    for name, (df, directory) in splits.items():
        print(f"Evaluating {name} ({len(df)} images)...")
        y, p = predict(model, df, directory, metadata_only, image_size)
        rows.append({"split": name, **metrics(y, p, 0.5)})
    table = pd.DataFrame(rows).set_index("split")
    print(f"\n{RUN_DIR.name}  (cutoff 0.5)\n{table.round(4).to_string()}")
    table.to_csv(RUN_DIR / "split_metrics.csv")
    print(f"\nSaved {RUN_DIR / 'split_metrics.csv'}")


if __name__ == "__main__":   # required on Windows because of DataLoader workers
    main()