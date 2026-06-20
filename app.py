import streamlit as st
import pickle
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

* {
    font-family: 'Poppins', sans-serif !important;
}

body {
    background: linear-gradient(135deg, #1e3c72, #2a5298);
    color: white;
}

.main-container {
    background: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(10px);
    padding: 30px;
    border-radius: 18px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.25);
    margin-top: 30px;
}

.title-text {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 20px;
    color: #fff;
}

label {
    font-size: 18px !important;
    font-weight: 600 !important;
}

textarea {
    border-radius: 12px !important;
}

.stButton>button {
    background: #ff7b00;
    color: white;
    width: 100%;
    padding: 14px;
    border-radius: 10px;
    font-size: 20px;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: #d86700;
}

.result-box {
    margin-top: 25px;
    padding: 18px;
    background: rgba(255,255,255,0.15);
    border-left: 6px solid #ff7b00;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown('<div class="title-text">📨 Spam / Not-Spam Classifier</div>', unsafe_allow_html=True)
st.markdown("<div class='main-container'>", unsafe_allow_html=True)

# ----------- Load Model & Vectorizer -----------
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        clf = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return clf, vectorizer

clf, vectorizer = load_artifacts()

# ----------- Preprocessing -----------
def preprocess(text):
    ps = PorterStemmer()
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9]', ' ', text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stopwords.words("english")]
    return " ".join(words)

# ----------- Input Area -----------
user_input = st.text_area("Enter your Email or SMS text:", height=160)

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("Enter a message to classify.")
    else:
        processed = preprocess(user_input)
        X = vectorizer.transform([processed])
        pred = clf.predict(X)[0]
        proba = clf.predict_proba(X)[0]

        label = "🚫 SPAM" if pred == 1 else "✔ NOT SPAM"

        st.markdown(
            f"""
            <div class='result-box'>
                <h3>{label}</h3>
                <p><b>Spam Probability:</b> {proba[1]:.4f}</p>
                <p><b>Ham Probability:</b> {proba[0]:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)
