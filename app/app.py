"""Streamlit demo: paste a post and see whether the model finds depression-related signals.

Run from the repository root:
    streamlit run app/app.py
"""
import os
import re
import pickle

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")


@st.cache_resource
def load_model():
    with open(os.path.join(MODEL_DIR, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def clean_text(text):
    """Same cleaning that was used for training (see train_model.py)."""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text


model, vectorizer = load_model()

st.title("🧠 Mental Health Text Classifier")
st.caption("A student NLP project. This is not a diagnostic tool.")

user_input = st.text_area("Enter a social media post:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        vectorized = vectorizer.transform([clean_text(user_input)])
        prediction = model.predict(vectorized)[0]
        if prediction == 1:
            st.error("⚠️ Depression-related signals detected")
        else:
            st.success("🙂 No strong depression signals detected")
