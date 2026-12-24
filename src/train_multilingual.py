
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load processed dataset
DATA_PATH = "dataset/processed/multilingual_cleaned.csv"

print("Loading multilingual dataset...")

df = pd.read_csv(DATA_PATH)

# Remove any unexpected empty records
df = df.dropna(subset=["text", "language", "label"])

X = df["text"].astype(str)
y = df["label"].astype(str)
language = df["language"].astype(str)

# Preserve language and label proportions in train/test split
stratify_values = language + "_" + y

X_train, X_test, y_train, y_test, lang_train, lang_test = (
    train_test_split(
        X,
        y,
        language,
        test_size=0.20,
        random_state=42,
        stratify=stratify_values
    )
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Build multilingual text classification pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            max_features=150000,
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(class_weight="balanced")
    )
])

# Train model
print("\nTraining multilingual model...")
model.fit(X_train, y_train)

print("Training completed!")

# Predict test records
predictions = model.predict(X_test)

# Overall evaluation
print("\n========== OVERALL RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["FAKE", "REAL"]))

# Evaluate each language separately
print("\n========== LANGUAGE-WISE RESULTS ==========")

for lang in sorted(lang_test.unique()):

    mask = lang_test.to_numpy() == lang

    actual = y_test.to_numpy()[mask]
    predicted = predictions[mask]

    print(f"\nLanguage: {lang}")
    print("Records:", len(actual))

    print("Accuracy:", accuracy_score(actual, predicted))

    print(classification_report(
        actual,
        predicted,
        zero_division=0
    ))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/multilingual_fake_news_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/multilingual_fake_news_model.pkl")
