
import streamlit as st
import joblib
import re
import unicodedata

st.set_page_config(
    page_title="Multilingual Fake News Detector",
    page_icon="🔍",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(
        "models/multilingual_fake_news_model.pkl"
    )

model = load_model()


def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


st.title("🔍 Multilingual Fake News Detection")
st.write(
    "An AI-based system for classifying news "
    "in English and Bangla."
)

st.info("Supported languages: English and Bangla")

language = st.selectbox(
    "Select News Language",
    ["English", "Bangla"]
)

title = st.text_input("Enter News Headline")

article = st.text_area(
    "Enter Full News Article",
    height=200
)

if st.button("Check News", type="primary"):

    if not title.strip() and not article.strip():
        st.warning("Please enter a headline or article.")

    else:
        news = clean_text(title + " " + article)

        prediction = model.predict([news])[0]

        st.subheader("Prediction Result")

        if prediction == "FAKE":
            st.error("⚠️ Model Prediction: FAKE")
        else:
            st.success("Model Prediction: REAL")

        st.caption(
            "This is an automated machine-learning "
            "classification, not independent fact verification. "
            "The selected language does not guarantee that "
            "the model supports that language accurately."
        )
