import os
import json
import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from ai.assign_staff import assign_staff
import config

_model = SentenceTransformer("all-MiniLM-L6-v2")

_data = None
_embeddings = None
_category_model = None
_priority_model = None
_time_model = None
_stats = None


def _load_pkl(path):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as e:  # e.g. pickle made by a different scikit-learn version
        print(f"Could not load {path} ({e}); using semantic matching until retrained.")
        return None


def _load_everything():
    global _data, _embeddings, _category_model, _priority_model, _time_model, _stats

    _data = pd.read_csv(config.DATASET_PATH)
    complaints = _data["Complaint"].tolist()
    _embeddings = _model.encode(complaints, convert_to_tensor=True)

    _category_model = _load_pkl(config.CATEGORY_MODEL_PATH)
    _priority_model = _load_pkl(config.PRIORITY_MODEL_PATH)
    _time_model = _load_pkl(config.TIME_MODEL_PATH)

    if os.path.exists(config.STATS_PATH):
        with open(config.STATS_PATH, encoding="utf-8") as f:
            _stats = json.load(f)
    else:
        _stats = None


_load_everything()


def reload_models():
    """Call after retraining so the running server picks up the new dataset/models
    without needing a restart."""
    _load_everything()


def get_model_stats():
    return _stats


def predict_complaint(user_complaint):

    # ---- Semantic match against the dataset (always available) ----
    user_embedding = _model.encode(user_complaint, convert_to_tensor=True)
    scores = util.cos_sim(user_embedding, _embeddings)
    best_index = scores.argmax().item()
    semantic_score = scores[0][best_index].item()

    sem_category = _data.iloc[best_index]["Category"]
    sem_priority = _data.iloc[best_index]["Priority"]
    sem_time = _data.iloc[best_index]["Estimated_Time"]

    # ---- Trained Naive Bayes classifiers, used first if available ----
    if _category_model is not None and _priority_model is not None and _time_model is not None:
        category = _category_model.predict([user_complaint])[0]
        cat_conf = max(_category_model.predict_proba([user_complaint])[0])

        priority = _priority_model.predict([user_complaint])[0]
        pri_conf = max(_priority_model.predict_proba([user_complaint])[0])

        estimated_time = _time_model.predict([user_complaint])[0]

        confidence = round(float((cat_conf + pri_conf) / 2), 3)

        # Low classifier confidence -> fall back to semantic nearest-match
        if confidence < 0.35:
            category, priority, estimated_time = sem_category, sem_priority, sem_time
            confidence = round(float(semantic_score), 3)
    else:
        # No trained model yet - semantic similarity only
        category, priority, estimated_time = sem_category, sem_priority, sem_time
        confidence = round(float(semantic_score), 3)

    assigned_staff = assign_staff(category)

    return category, priority, estimated_time, assigned_staff, confidence


def embed_texts(texts):
    """Public helper so other modules (hotspot detection) reuse the same loaded model."""
    return _model.encode(texts, convert_to_tensor=True)