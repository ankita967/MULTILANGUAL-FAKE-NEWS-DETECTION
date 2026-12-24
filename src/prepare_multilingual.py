import pandas as pd
import os
import re
import unicodedata

# Load dataset
file_path = "dataset/multilingual/ben_fnd_16k.csv"

print("Loading dataset...")

df = pd.read_csv(file_path)

# Remove rows with missing important information
df = df.dropna(subset=["title", "news_details", "language", "label"])

# Combine headline and article
df["text"] = df["title"].astype(str) + " " + df["news_details"].astype(str)

# Text cleaning
def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["text"] = df["text"].apply(clean_text)

# Keep only supported languages
df = df[df["language"].isin(["English", "Bangla"])]

# Standardize labels
df["label"] = df["label"].str.upper().str.strip()

# Remove duplicate articles
df = df.drop_duplicates(subset=["text"])

# Keep necessary columns
df = df[["text", "language", "label"]]

# Create output folder
os.makedirs("dataset/processed", exist_ok=True)

# Save processed dataset
output_path = "dataset/processed/multilingual_cleaned.csv"

df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\nDataset preparation completed!")
print("Total records:", len(df))

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLanguage-wise label distribution:")
print(pd.crosstab(df["language"], df["label"]))

print("\nSaved to:", output_path)