"""Turns the model's score (0-1) into the three risk labels shown to the user. No torch needed.

The thresholds are a design choice, not something the model learned: edit them here and everything (page label,
summary text, check_analyze's table) follows. Note the model was trained and evaluated with a 0.5 cutoff, so a
score between 0.5 and 0.6 is labelled 'moderate' here even though the evaluation tables call it malignant."""

import numpy as np

HIGH_THRESHOLD = 0.60     # score >= this            -> higher risk
LOW_THRESHOLD = 0.35      # score < this             -> lower risk; in between -> moderate / unsure

TIER_LABELS = {"higher": "Higher risk", "moderate": "Moderate risk / uncertain", "lower": "Lower risk"}
TIER_ORDER = ["higher", "moderate", "lower"]


def risk_tier(score, high=HIGH_THRESHOLD, low=LOW_THRESHOLD):
    """Returns (key, label) for a model score."""
    key = "higher" if score >= high else "moderate" if score >= low else "lower"
    return key, TIER_LABELS[key]


def tier_stats(scores, labels, high=HIGH_THRESHOLD, low=LOW_THRESHOLD):
    """How the tiers behave on a labelled set (e.g. the validation predictions). labels: 1 = malignant.
    Returns one dict per tier: how many images landed there, what share of them were truly malignant, and what share
    of ALL malignant images ended up in that tier (the tier-level 'recall')."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(int)
    keys = np.array([risk_tier(s, high, low)[0] for s in scores])
    total_mal = max(int(labels.sum()), 1)
    rows = []
    for key in TIER_ORDER:
        m = keys == key
        n = int(m.sum())
        rows.append({"tier": key, "label": TIER_LABELS[key], "n": n, "share_of_images": n / max(len(scores), 1),
                     "malignant_share": float(labels[m].mean()) if n else float("nan"),
                     "share_of_all_malignant": float(labels[m].sum()) / total_mal})
    return rows
