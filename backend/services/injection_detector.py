
"""
injection_detector.py

Loads the trained TF-IDF vectorizer and Logistic Regression model,
and exposes a simple predict() function for use by the API.

Uses absolute paths based on this file's own location, so it works
correctly no matter which folder you run the server from.
"""

from pathlib import Path
import joblib

# Build an absolute path to the models/ folder, regardless of current directory.
# __file__ = this file's location -> go up to 'backend' -> up to project root -> into 'models'
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
model = joblib.load(MODELS_DIR / "classifier.joblib")


def predict(text: str) -> str:
    """
    Takes a piece of text (e.g. a RAG-retrieved chunk) and returns
    'SAFE' or 'MALICIOUS'.
    """
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]
    return "MALICIOUS" if prediction == 1 else "SAFE"


def explain(text: str, top_n: int = 5):
    """
    Returns the top contributing words/phrases that pushed this text's
    prediction toward MALICIOUS (positive weight) or SAFE (negative weight).
    """
    vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]  # one weight per learned word/phrase

    # Only look at words that actually appear in THIS text (non-zero TF-IDF)
    nonzero_indices = vector.nonzero()[1]

    contributions = []
    for idx in nonzero_indices:
        word = feature_names[idx]
        tfidf_value = vector[0, idx]
        weight = coefficients[idx]
        contribution = tfidf_value * weight
        contributions.append((word, contribution))

    # Sort by contribution, most MALICIOUS-pushing first
    contributions.sort(key=lambda x: x[1], reverse=True)

    top_positive = [w for w, c in contributions if c > 0][:top_n]
    return top_positive