# train_spam.py
"""
Train a Spam (SMS/Email) classifier using TF-IDF + MultinomialNB.
Expects a CSV 'spam.csv' with columns: 'label' and 'text' (label values: 'spam'/'ham' or 1/0).
Outputs: model.pkl and vectorizer.pkl
"""

import pandas as pd
import numpy as np
import re
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# If running first time, you may need to download stopwords:
# import nltk; nltk.download('stopwords')

SEED = 42

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)      # remove urls
    text = re.sub(r"[^a-z0-9\s]", " ", text)                # remove punctuations
    text = re.sub(r"\s+", " ", text).strip()                # collapse spaces
    return text

def preprocess_texts(texts):
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    out = []
    for t in texts:
        t = clean_text(t)
        tokens = [w for w in t.split() if w not in stop_words]
        stems = [stemmer.stem(w) for w in tokens]
        out.append(" ".join(stems))
    return out

def load_dataset(path):
    df = pd.read_csv(path, encoding="latin1", low_memory=False)
    # Common variants: columns either 'v1','v2' or 'label','text'
    if set(['v1','v2']).issubset(df.columns):
        df = df.rename(columns={'v1':'label','v2':'text'})
    elif set(['label','text']).issubset(df.columns):
        pass
    elif set(['label','message']).issubset(df.columns):
        df = df.rename(columns={'message':'text'})
    else:
        # Try to find likely text/label columns
        # We'll assume last column is label, first text-like column is text
        candidates = df.columns.tolist()
        if len(candidates) >= 2:
            df = df.rename(columns={candidates[0]:'text', candidates[-1]:'label'})
        else:
            raise ValueError("Could not find text and label columns in dataset. Expected columns like 'label' and 'text' or 'v1','v2'.")
    # Normalize labels to 0/1
    df['label'] = df['label'].map(lambda x: 1 if str(x).strip().lower() in ['spam','1','true','yes'] else 0)
    df = df[['text','label']].dropna().reset_index(drop=True)
    return df

def main():
    data_path = Path("spam.csv")
    if not data_path.exists():
        raise FileNotFoundError("Please put 'spam.csv' in the same folder. See README for dataset sources.")
    print("Loading dataset...")
    df = load_dataset(data_path)
    print(f"Loaded {len(df)} rows. Preprocessing texts...")
    texts = preprocess_texts(df['text'].astype(str).values)
    y = df['label'].values

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Vectorize
    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train
    clf = MultinomialNB()
    clf.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = clf.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save artifacts
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("model.pkl", "wb") as f:
        pickle.dump(clf, f)

    print("Saved model.pkl and vectorizer.pkl")

if __name__ == "__main__":
    main()
