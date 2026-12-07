import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix

import config

HISTORY_PATH = config.HISTORY_PATH
STATS_PATH = config.STATS_PATH


def _build_pipeline():
    return Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ])


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")


# ---------------------------------------------------------------
# Honest evaluation: out-of-fold cross-validation
# ---------------------------------------------------------------
def _cross_validate(X, y, target_name):
    class_counts = y.value_counts()
    min_class_count = int(class_counts.min())
    n_splits = min(3, min_class_count)
    labels = sorted(y.unique().tolist())

    if n_splits < 2:
        return {
            "target": target_name,
            "cv_accuracy": None,
            "n_splits": 0,
            "warning": (
                f"Class '{class_counts.idxmin()}' has only {min_class_count} "
                f"example(s) — too few to cross-validate {target_name}. "
                f"Add more labeled examples for it below."
            ),
            "confusion_matrix": None,
            "labels": labels,
        }

    warning = None
    try:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(_build_pipeline(), X, y, cv=splitter)
    except ValueError:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(_build_pipeline(), X, y, cv=splitter)
        warning = "Used plain K-Fold (not stratified) due to class imbalance."

    return {
        "target": target_name,
        "cv_accuracy": round(float(accuracy_score(y, preds)), 3),
        "n_splits": n_splits,
        "warning": warning,
        "confusion_matrix": confusion_matrix(y, preds, labels=labels).tolist(),
        "labels": labels,
    }


# ---------------------------------------------------------------
# Learning curve: accuracy as the training set grows
# Repeated random hold-out; labels never seen in training count as wrong.
# ---------------------------------------------------------------
def _learning_curve(data, repeats=25):
    X = data["Complaint"].tolist()
    n = len(X)

    sizes = sorted({
        int(n * f) for f in (0.25, 0.4, 0.55, 0.7, 0.85)
        if int(n * f) >= 5 and n - int(n * f) >= 3
    })

    curve = {"sizes": sizes}

    for key, column in (("category", "Category"), ("priority", "Priority")):
        y = data[column].tolist()
        rng = np.random.RandomState(42)   # same seed -> same splits for both targets
        scores_per_size = []

        for k in sizes:
            scores = []
            for _ in range(repeats):
                idx = rng.permutation(n)
                train_idx, test_idx = idx[:k], idx[k:]

                model = _build_pipeline()
                model.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
                preds = model.predict([X[i] for i in test_idx])

                scores.append(np.mean([p == y[i] for p, i in zip(preds, test_idx)]))

            scores_per_size.append(round(float(np.mean(scores)), 3))

        curve[key] = scores_per_size

    return curve


# ---------------------------------------------------------------
# Model version history
# ---------------------------------------------------------------
def load_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _append_history(entry):
    history = load_history()
    entry["version"] = len(history) + 1
    history.append(entry)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=_json_default)


def summarize_history(history):
    if not history:
        return {
            "versions": 0, "corrections": 0,
            "latest_category": "n/a", "category_change": "n/a", "priority_change": "n/a",
        }

    def latest(key):
        for h in reversed(history):
            if h.get(key) is not None:
                return f"{h[key] * 100:.1f}%"
        return "n/a"

    def change(key):
        vals = [h.get(key) for h in history if h.get(key) is not None]
        if len(vals) < 2:
            return "n/a"
        return f"{(vals[-1] - vals[0]) * 100:+.1f} pts"

    return {
        "versions": len(history),
        "corrections": sum(1 for h in history if str(h.get("trigger", "")).startswith("Correction")),
        "latest_category": latest("category_accuracy"),
        "category_change": change("category_accuracy"),
        "priority_change": change("priority_accuracy"),
    }


def build_chart_data(history, stats):
    def pct(v):
        return None if v is None else round(v * 100, 1)

    curve = (stats or {}).get("learning_curve") or {}

    return {
        "versions": [f"v{h['version']}" for h in history],
        "category": [pct(h.get("category_accuracy")) for h in history],
        "priority": [pct(h.get("priority_accuracy")) for h in history],
        "curve_sizes": curve.get("sizes", []),
        "curve_category": [pct(v) for v in curve.get("category", [])],
        "curve_priority": [pct(v) for v in curve.get("priority", [])],
    }


# ---------------------------------------------------------------
# Train, evaluate, save, and record a new model version
# ---------------------------------------------------------------
def train_and_save(dataset_path=None, trigger="Manual retrain"):

    dataset_path = dataset_path or config.DATASET_PATH

    data = pd.read_csv(dataset_path)
    data = data.dropna(subset=["Complaint", "Category", "Priority", "Estimated_Time"])
    X = data["Complaint"]

    results = {}

    for target_name, column, filename in [
        ("category", "Category", config.CATEGORY_MODEL_PATH),
        ("priority", "Priority", config.PRIORITY_MODEL_PATH),
        ("time", "Estimated_Time", config.TIME_MODEL_PATH),
    ]:
        y = data[column]
        results[target_name] = _cross_validate(X, y, target_name)

        # The production model is fit on ALL data, after cross-validation
        # has already given an honest generalization estimate.
        final_model = _build_pipeline()
        final_model.fit(X, y)
        joblib.dump(final_model, filename)

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    stats = {
        "rows_trained_on": int(len(data)),
        "evaluation_method": "Stratified K-fold cross-validation (out-of-fold predictions)",
        "trained_at": now,
        "category": results["category"],
        "priority": results["priority"],
        "time": results["time"],
        "learning_curve": _learning_curve(data),
    }

    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=_json_default)

    _append_history({
        "timestamp": now,
        "trigger": trigger,
        "rows": int(len(data)),
        "category_accuracy": results["category"]["cv_accuracy"],
        "priority_accuracy": results["priority"]["cv_accuracy"],
        "time_accuracy": results["time"]["cv_accuracy"],
    })

    return stats


if __name__ == "__main__":
    result = train_and_save(trigger="Command line")
    print("AI Models Trained Successfully!")
    print(json.dumps(result, indent=2, default=_json_default))