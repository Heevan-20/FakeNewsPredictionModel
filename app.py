import streamlit as st
import joblib
import numpy as np

# Load model and vectorizer
model = joblib.load("logistic_model_latest.pkl")
vectorizer = joblib.load("vectorizer_latest.pkl")

# Page configuration
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Header
st.markdown("<h1 style='text-align: center;'>📰 Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Paste any news article below to check whether it's <b>Real</b> or <b>Fake</b>.</p>", unsafe_allow_html=True)
st.write("")

# Input box
st.markdown("### ✍️ Enter News Content")
user_input = st.text_area("", placeholder="Paste your news content here...", height=300)

# Prediction
if st.button("🚀 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            input_vec = vectorizer.transform([user_input])
            prediction = model.predict(input_vec)[0]
            probabilities = model.predict_proba(input_vec)[0]
            confidence = np.max(probabilities)
            label = "REAL" if prediction == 1 else "FAKE"
            color = "green" if prediction == 1 else "red"

        # Show result
        st.markdown(f"<h2 style='color:{color}; text-align:center;'>🧠 Prediction: {label}</h2>", unsafe_allow_html=True)
        st.markdown(f"<h4 style='text-align:center;'>Confidence: {confidence:.2%}</h4>", unsafe_allow_html=True)

        # Confidence Bar
        st.progress(confidence)

        # Optional logging
        # with open("prediction_log.csv", "a") as f:
        #     f.write(f"{user_input[:100].replace(',', ' ')}...,{label},{confidence:.4f}\n")
