
import joblib
import re
import unicodedata

print("Loading multilingual model...")

model = joblib.load(
    "models/multilingual_fake_news_model.pkl"
)

print("Model loaded successfully!")


def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def predict_news(title, article):
    news = clean_text(title + " " + article)

    if not news:
        return "Please enter news text."

    return model.predict([news])[0]


if __name__ == "__main__":

    print("\n===== MULTILINGUAL FAKE NEWS DETECTOR =====")

    title = input("\nEnter news headline: ")
    article = input("\nEnter news article: ")

    result = predict_news(title, article)

    print("\n================================")
    print("MODEL PREDICTION:", result)
    print("================================")

    print(
        "\nNote: This is a machine-learning prediction, "
        "not independent fact verification."
    )
