
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Six selected support queues
SELECTED_QUEUES = [
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges"
]

# Load dataset
print("Loading dataset...")
dataset = load_dataset(
    "Tobi-Bueck/customer-support-tickets",
    split="train"
)

# Convert to pandas
df = dataset.to_pandas()

# Keep English tickets from selected queues
df = df[
    (df["language"] == "en") &
    (df["queue"].isin(SELECTED_QUEUES))
].copy()

# Clean subject and body
def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()

df["subject"] = df["subject"].apply(clean_text)
df["body"] = df["body"].apply(clean_text)

# Combine subject and body
df["text"] = (
    df["subject"] + " " + df["body"]
).str.strip()

# Set target label
df["label"] = df["queue"]

# Remove empty records
df = df[df["text"] != ""]

# Remove duplicate tickets
df = df.drop_duplicates(subset=["text", "label"])

# Keep only required columns
df = df[["text", "label"]]

print("Prepared dataset shape:", df.shape)
print("\nQueue counts:")
print(df["label"].value_counts())

# Stratified train-test split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# Create output directory
output_dir = Path("data/prepared")
output_dir.mkdir(parents=True, exist_ok=True)

# Save CSV files
train_df.to_csv(output_dir / "train.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("\nData preparation completed!")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Files saved in:", output_dir)
