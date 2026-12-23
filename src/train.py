
import json
import yaml
import torch
import pandas as pd
import mlflow

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from src.features import TextFeaturizer
from src.model import TicketClassifier
from src.tracking import setup_tracking


def main():

    torch.manual_seed(42)

    device = torch.device("cpu")

    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    train_df = pd.read_csv("data/prepared/train.csv")
    test_df = pd.read_csv("data/prepared/test.csv")

    encoder = LabelEncoder()
    train_df["label_id"] = encoder.fit_transform(train_df["label"])
    test_df["label_id"] = encoder.transform(test_df["label"])

    train_df, val_df = train_test_split(
        train_df,
        test_size=0.1,
        random_state=42,
        stratify=train_df["label_id"]
    )

    featurizer = TextFeaturizer()

    def encode_data(df):
        return [
            (
                torch.tensor(featurizer.encode(text), dtype=torch.long),
                int(label)
            )
            for text, label in zip(df["text"], df["label_id"])
        ]

    train_data = encode_data(train_df)
    val_data = encode_data(val_df)
    test_data = encode_data(test_df)

    batch_size = params["model"]["batch_size"]

    def collate_batch(batch):
        labels = torch.tensor(
            [item[1] for item in batch],
            dtype=torch.long
        )

        features = [
            item[0] for item in batch
        ]

        offsets = [0]

        for feature in features[:-1]:
            offsets.append(offsets[-1] + len(feature))

        indices = torch.cat(features)

        return indices, torch.tensor(offsets), labels

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )

    model = TicketClassifier(
        hash_size=262144,
        embedding_dim=params["model"]["embedding_dim"],
        num_classes=len(encoder.classes_)
    ).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=params["model"]["learning_rate"]
    )

    criterion = torch.nn.CrossEntropyLoss()

    best_f1 = 0
    epochs = params["model"]["epochs"]

    setup_tracking()

    with mlflow.start_run(run_name="fasttext-embeddingbag"):

        mlflow.log_params(params["model"])

        for epoch in range(epochs):

            model.train()
            total_loss = 0

            for indices, offsets, labels in train_loader:

                optimizer.zero_grad()

                outputs = model(indices, offsets)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            model.eval()
            predictions = []
            actuals = []

            with torch.no_grad():

                for indices, offsets, labels in val_loader:

                    outputs = model(indices, offsets)
                    predicted = outputs.argmax(dim=1)

                    predictions.extend(predicted.tolist())
                    actuals.extend(labels.tolist())

            val_f1 = f1_score(
                actuals,
                predictions,
                average="macro"
            )

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"Loss: {total_loss / len(train_loader):.4f} "
                f"Validation Macro-F1: {val_f1:.4f}"
            )

            if val_f1 > best_f1:

                best_f1 = val_f1

                Path("models").mkdir(exist_ok=True)

                torch.save(
                    model.state_dict(),
                    "models/model.pt"
                )

        model.load_state_dict(
            torch.load("models/model.pt", map_location=device)
        )

        model.eval()
        predictions = []
        actuals = []

        with torch.no_grad():

            for indices, offsets, labels in test_loader:

                outputs = model(indices, offsets)
                predicted = outputs.argmax(dim=1)

                predictions.extend(predicted.tolist())
                actuals.extend(labels.tolist())

        accuracy = accuracy_score(actuals, predictions)
        macro_f1 = f1_score(actuals, predictions, average="macro")

        print("\nTest Accuracy:", accuracy)
        print("Test Macro-F1:", macro_f1)

        print("\nClassification Report:")
        print(
            classification_report(
                actuals,
                predictions,
                target_names=encoder.classes_
            )
        )

        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_macro_f1", macro_f1)

        featurizer.save("models/featurizer.json")

        config = {
            "hash_size": 262144,
            "embedding_dim": params["model"]["embedding_dim"],
            "num_classes": len(encoder.classes_),
            "classes": encoder.classes_.tolist()
        }

        with open("models/config.json", "w") as f:
            json.dump(config, f, indent=4)

        Path("metrics").mkdir(exist_ok=True)

        with open("metrics/fasttext.json", "w") as f:
            json.dump(
                {
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "best_validation_macro_f1": best_f1
                },
                f,
                indent=4
            )

        print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
