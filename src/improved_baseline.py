
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.tracking import setup_tracking

setup_tracking()

train = pd.read_csv("/content/ticketrouter-guide/data/prepared/train.csv")
test = pd.read_csv("/content/ticketrouter-guide/data/prepared/test.csv")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=50000,
    sublinear_tf=True,
    min_df=2
)

X_train = vectorizer.fit_transform(train["text"])
X_test = vectorizer.transform(test["text"])

model = LogisticRegression(
    C=4.0,
    max_iter=1500,
    class_weight="balanced"
)

with mlflow.start_run(run_name="improved-logistic-regression"):

    model.fit(X_train, train["label"])
    predictions = model.predict(X_test)

    accuracy = accuracy_score(test["label"], predictions)
    macro_f1 = f1_score(test["label"], predictions, average="macro")

    Path("/content/ticketrouter-guide/models").mkdir(exist_ok=True)
    Path("/content/ticketrouter-guide/metrics").mkdir(exist_ok=True)

    joblib.dump(model, "/content/ticketrouter-guide/models/improved_model.joblib")
    joblib.dump(vectorizer, "/content/ticketrouter-guide/models/improved_vectorizer.joblib")

    results = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1)
    }

    with open("/content/ticketrouter-guide/metrics/improved_baseline.json", "w") as f:
        json.dump(results, f, indent=4)

    mlflow.log_param("C", 4.0)
    mlflow.log_param("max_iter", 1500)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("macro_f1", macro_f1)

    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)
    print(classification_report(test["label"], predictions))

print("Improved model saved successfully!")
