import pandas as pd

file_path = "dataset/multilingual/ben_fnd_16k.csv"

print("Loading multilingual dataset...")

df = pd.read_csv(file_path)

print("\n========== DATASET INFORMATION ==========")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. First 5 Rows:")
print(df.head().to_string())

print("\n4. Missing Values:")
print(df.isnull().sum())

print("\n5. Dataset Information:")
df.info()

print("\n6. Unique Values in Each Column:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].nunique())
    
    
print("\n========== LANGUAGE DISTRIBUTION ==========")
print(df["language"].value_counts())

print("\n========== LABEL DISTRIBUTION ==========")
print(df["label"].value_counts())

print("\n========== LANGUAGE AND LABEL DISTRIBUTION ==========")
print(pd.crosstab(df["language"], df["label"]))

print("\n========== SAMPLE BENGALI NEWS ==========")
print(df[df["language"] == "Bengala"].head(3).to_string())
    