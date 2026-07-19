import os
import pandas as pd

from text_clean import clean_text

# Load the training dataset
df = pd.read_csv(
	"./sentiment140/versions/2/training.1600000.processed.noemoticon.csv",
	encoding="latin-1",
	header=None,
	names=["target", "id", "date", "query", "user", "text"],
)

# 0 = negative, 4 = positive, 2 = neutral
# Deduplicate and drop nulls
df = df.drop_duplicates(subset=["text"]).dropna(subset=["text"])

# Shared cleaning pipeline (same one used by streaming_predict.py at inference time)
df["text"] = clean_text(df["text"])

# Drop tweets that became empty after cleaning
df = df[df["text"].str.len() > 0]

# Remap labels: 0 = negative -> 0, 4 = positive -> 1, drop neutral (2)
df = df[df["target"].isin([0, 4])].copy()
df["label"] = df["target"].map({0: 0, 4: 1})

# Keep only the relevant columns for training
df = df[["text", "label"]]

# Save the cleaned dataset to a new CSV file
os.makedirs("./cleaned_data", exist_ok=True)
df.to_csv("./cleaned_data/training_cleaned.csv", index=False)