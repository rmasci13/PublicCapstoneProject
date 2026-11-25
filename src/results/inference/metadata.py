"""Turns what the web form collects (sex, age, lesion location) into the exact 14-number metadata vector the model
was trained on. No torch needed here, so it is easy to test on its own.

The age numbers below were recovered from train_metadata.csv (the training split of the final cleaned data):
age_approx there is standardised as (age - AGE_MEAN) / AGE_STD, where the scaler was fitted AFTER blank ages were
filled with the median (AGE_MEDIAN). If you ever regenerate train_metadata.csv, re-derive these (check_analyze.py
will show a mismatch if they are stale)."""

import numpy as np

AGE_MEDIAN = 55.0
AGE_MEAN = 54.18092301571514
AGE_STD = 17.650232978428367

SEX_VALUES = ("female", "male", "unknown")
SITE_VALUES = ("anterior torso", "head/neck", "lateral torso", "lower extremity", "oral/genital",
               "palms/soles", "posterior torso", "unknown", "upper extremity")


def build_meta_vector(feature_names, sex, age, site):
    """feature_names: the run's config.json 'metadata_features' (this fixes the order of the vector).
    age: a number, or None if the user left it blank (then the training-time handling is reproduced:
    median age + age_is_missing = 1)."""
    if sex not in SEX_VALUES:
        raise ValueError(f"sex must be one of {SEX_VALUES}, got {sex!r}")
    if site not in SITE_VALUES:
        raise ValueError(f"site must be one of {SITE_VALUES}, got {site!r}")
    age_missing = age is None
    age_value = AGE_MEDIAN if age_missing else float(age)

    values = {"age_approx": (age_value - AGE_MEAN) / AGE_STD,
              "age_is_missing": 1.0 if age_missing else 0.0,
              f"sex_{sex}": 1.0,
              f"anatom_site_general_{site}": 1.0}
    names = list(feature_names)
    unexpected = [n for n in names if n not in values and not n.startswith(("sex_", "anatom_site_general_"))]
    if unexpected:
        raise ValueError(f"The model uses metadata columns this app doesn't know how to fill: {unexpected}")
    absent = [k for k in values if k not in names]
    if absent:
        raise ValueError(f"The model was not trained with these inputs: {absent}")
    return np.array([values.get(n, 0.0) for n in names], dtype=np.float32)
