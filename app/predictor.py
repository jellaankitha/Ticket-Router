import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "improved_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "improved_vectorizer.joblib"

model = None
vectorizer = None


def predict_ticket(text):
    global model, vectorizer

    if model is None or vectorizer is None:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)

    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities))

    return {
        "category": str(prediction),
        "confidence": confidence
    }
