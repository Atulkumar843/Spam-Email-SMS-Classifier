Spam Classifier (TF-IDF + Naive Bayes)

Files:
- spam.csv          # dataset (put this in the same folder)
- train_spam.py     # trains and saves model.pkl + vectorizer.pkl
- model.pkl         # saved model (created after training)
- vectorizer.pkl    # saved TF-IDF vectorizer (created after training)
- app.py            # Streamlit app

Dataset:
- You can use the "SMS Spam Collection" dataset (UCI) or any CSV with columns 'label' and 'text'.
  Typical CSV format:
    label,text
    ham,"Ok, I'll be there at 5"
    spam,"Congratulations! You've won a prize..."

How to run:
1) Create & activate virtual environment (recommended)
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

2) Install requirements:
   pip install -r requirements.txt

3) Download or place `spam.csv` in the folder.

4) (Optional) Download NLTK stopwords:
   python -c "import nltk; nltk.download('stopwords')"

5) Train model:
   python train_spam.py

6) Run the Streamlit app:
   streamlit run app.py
