
import json
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.tracking import setup_tracking

# Configure MLflow
setup_tracking()

# Load datasets
train = pd.read_csv("data/prepared/train.csv")
test = pd.read_csv("data/prepared/test.csv")

X_train, y_train = train["text"], train["label"]
X_test, y_test = test["text"], test["label"]

# TF-IDF features
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=50000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model and track experiment
with mlflow.start_run(run_name="tfidf-logistic-regression"):

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    # Log parameters
    mlflow.log_param("model", "Logistic Regression")
    mlflow.log_param("vectorizer", "TF-IDF")
    mlflow.log_param("ngram_range", "(1, 2)")
    mlflow.log_param("max_features", 50000)
    mlflow.log_param("max_iter", 1000)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("macro_f1", macro_f1)

    # Save metrics locally
    Path("metrics").mkdir(exist_ok=True)

    results = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1)
    }

    with open("metrics/baseline.json", "w") as f:
        json.dump(results, f, indent=4)

    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)
    print("\nMLflow run ID:", mlflow.active_run().info.run_id)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

print("\nBaseline experiment logged to MLflow!")
