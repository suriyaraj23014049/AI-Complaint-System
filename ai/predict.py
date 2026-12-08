import os
import json
import joblib
import pandas as pd
from ai.assign_staff import assign_staff
import config

# ---------------------------------------------------------------
# Two ways to measure how similar two complaints are:
#   FULL : sentence embeddings (all-MiniLM-L6-v2) - best quality, needs ~1 GB RAM (PyTorch)
#   LITE : TF-IDF word vectors (scikit-learn)     - tiny, used on free hosting
# LITE is used when AI_LITE=1 or when sentence-transformers isn't installed.
# The Naive Bayes classifiers (category / priority / time) are the same in both modes.
# ---------------------------------------------------------------
USE_LITE = os.environ.get("AI_LITE") == "1"

if not USE_LITE:
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        USE_LITE = True

if USE_LITE:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _model = None
    print("AI mode: LITE (TF-IDF similarity)")
else:
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    print("AI mode: FULL (sentence embeddings)")

# How similar two complaints must be to count as the same issue (hotspot detection).
# Each mode has its own scale; LITE was calibrated on sample pairs
# (same-issue pairs scored >= 0.47, different-issue pairs <= 0.27).
SIMILARITY_THRESHOLD = 0.40 if USE_LITE else 0.60

_data = None
_embeddings = None
_vectorizer = None
_category_model = None
_priority_model = None
_time_model = None
_stats = None


def _new_vectorizer():
    return TfidfVectorizer(stop_words="english", sublinear_tf=True)


def _load_pkl(path):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as e:  # e.g. pickle made by a different scikit-learn version
        print(f"Could not load {path} ({e}); using semantic matching until retrained.")
        return None


def _load_everything():
    global _data, _embeddings, _vectorizer, _category_model, _priority_model, _time_model, _stats

    _data = pd.read_csv(config.DATASET_PATH)
    complaints = _data["Complaint"].tolist()

    if USE_LITE:
        _vectorizer = _new_vectorizer().fit(complaints)
        _embeddings = _vectorizer.transform(complaints)
    else:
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


def _semantic_best_match(text):
    """Index of the most similar training example, and its similarity score."""
    if USE_LITE:
        scores = cosine_similarity(_vectorizer.transform([text]), _embeddings)[0]
        best_index = int(scores.argmax())
        return best_index, float(scores[best_index])

    user_embedding = _model.encode(text, convert_to_tensor=True)
    scores = util.cos_sim(user_embedding, _embeddings)
    best_index = scores.argmax().item()
    return best_index, scores[0][best_index].item()


def predict_complaint(user_complaint):

    # ---- Semantic match against the dataset (always available) ----
    best_index, semantic_score = _semantic_best_match(user_complaint)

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


def similarity_matrix(texts):
    """Pairwise similarity (list of lists, 0..1) between the given complaint texts."""
    if USE_LITE:
        try:
            return cosine_similarity(_new_vectorizer().fit_transform(texts)).tolist()
        except ValueError:  # every text was only stop-words -> nothing to compare
            return [[1.0 if i == j else 0.0 for j in range(len(texts))] for i in range(len(texts))]
    embeddings = _model.encode(texts, convert_to_tensor=True)
    return util.cos_sim(embeddings, embeddings).tolist()


def embed_texts(texts):
    """Sentence embeddings (FULL mode only). Kept for compatibility."""
    if USE_LITE:
        raise RuntimeError("embed_texts is not available in AI_LITE mode; use similarity_matrix")
    return _model.encode(texts, convert_to_tensor=True)
