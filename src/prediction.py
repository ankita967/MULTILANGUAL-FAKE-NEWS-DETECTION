
import joblib
import re
import unicodedata

# Load the trained model
model = joblib.load("models/fake_news_model.pkl")


# Clean news text
def clean_text(text):

    text = str(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Predict news
def predict_news(title, article):

    news = title + " " + article

    news = clean_text(news)

    if not news.strip():
        return "Please enter some news text."

    prediction = model.predict([news])[0]

    if prediction == "FAKE":
        return "FAKE NEWS"

    else:
        return "REAL NEWS"


# Test prediction
if __name__ == "__main__":

    title = input("Enter news title: ")

    article = input("Enter news article: ")

    result = predict_news(title, article)

    print("\nPrediction:", result)
    
