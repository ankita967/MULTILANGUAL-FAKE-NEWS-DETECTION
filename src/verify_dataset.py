import pandas as pd

file_path = "dataset/processed/multilingual_cleaned.csv"

df = pd.read_csv(file_path)

print("========== PROCESSED DATASET ==========")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLanguage-wise label distribution:")
print(pd.crosstab(df["language"], df["label"]))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSample records:")
print(df.head(3).to_string())