
import os
import re
import unicodedata
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================
# 1. DATASET PATHS
# ==================================

TRUE_PATH = "dataset/raw/True.csv"
FAKE_PATH = "dataset/raw/Fake.csv"

# Check whether files exist
if not os.path.exists(TRUE_PATH):
    raise FileNotFoundError("True.csv not found in dataset/raw")

if not os.path.exists(FAKE_PATH):
    raise FileNotFoundError("Fake.csv not found in dataset/raw")


# ==================================
# 2. LOAD DATASETS
# ==================================

true_df = pd.read_csv(TRUE_PATH)
fake_df = pd.read_csv(FAKE_PATH)

print("True dataset:", true_df.shape)
print("Fake dataset:", fake_df.shape)


# ==================================
# 3. ASSIGN LABELS
# ==================================

true_df["label"] = "REAL"
fake_df["label"] = "FAKE"

# Combine both datasets
df = pd.concat(
    [true_df, fake_df],
    ignore_index=True
)

print("\nCombined dataset:", df.shape)


# ==================================
# 4. PREPROCESSING
# ==================================

def clean_text(text):

    text = str(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# Combine title and article text
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

df["news"] = (
    df["title"] + " " + df["text"]
)

df["news"] = df["news"].apply(clean_text)

# Remove empty records
df = df[df["news"].str.len() > 0]

# Remove exact duplicate articles
df = df.drop_duplicates(subset=["news"])

print("\nLabel distribution:")
print(df["label"].value_counts())


# ==================================
# 5. PREPARE TRAINING DATA
# ==================================

X = df["news"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==================================
# 6. CREATE MODEL
# ==================================

model = Pipeline([

    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=100000,
        min_df=2,
        sublinear_tf=True
    )),

    ("classifier", LinearSVC(
        class_weight="balanced"
    ))

])


# ==================================
# 7. TRAIN MODEL
# ==================================

print("\nTraining started...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# ==================================
# 8. TEST MODEL
# ==================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n========== MODEL PERFORMANCE ==========")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["FAKE", "REAL"]
    )
)


# ==================================
# 9. SAVE TRAINED MODEL
# ==================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/fake_news_model.pkl"
)

print("\nModel saved successfully!")

print(
    "Saved at: models/fake_news_model.pkl"
)

print("\nTRAINING PROCESS FINISHED!")

# ==================================
# 10. VISUALIZE MODEL PERFORMANCE
# ==================================

os.makedirs("results", exist_ok=True)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["FAKE", "REAL"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["FAKE", "REAL"],
    yticklabels=["FAKE", "REAL"]
)

plt.title("Fake News Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

print("Confusion matrix saved successfully!")

