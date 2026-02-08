import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download stopwords if not already present
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """
    Function to clean the input text by:
    1. Lowercasing
    2. Removing URLs
    3. Removing punctuation
    4. Removing stopwords
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove stopwords
    words = text.split()
    cleaned_words = [w for w in words if w not in stop_words]
    
    return " ".join(cleaned_words)

def main():
    print("--- Social Media Sentiment Analysis Project ---")
    
    # 1. Load the dataset
    # The dataset has no header, so we assign column names
    print("\n[1] Loading dataset...")
    cols = ['id', 'entity', 'sentiment', 'text']
    df = pd.read_csv('twitter_training.csv', names=cols)
    
    # Remove missing values in 'text' column
    df = df.dropna(subset=['text'])
    
    # To keep it simple, we focus on Positive, Negative, and Neutral
    # You can choose to keep 'Irrelevant' if you want a 4-class classification
    print(f"Total rows loaded: {len(df)}")
    print("Sentiment distribution:\n", df['sentiment'].value_counts())

    # 2. Preprocess the data
    print("\n[2] Cleaning text data (this may take a moment)...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # 3. Feature Extraction (TF-IDF)
    print("\n[3] Converting text to numbers using TF-IDF...")
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['cleaned_text'])
    y = df['sentiment']
    
    # 4. Split dataset (80% training, 20% testing)
    print("\n[4] Splitting dataset into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Train Simple ML Models
    print("\n[5] Training models...")
    
    # Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_preds)
    
    # Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_preds = nb_model.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_preds)
    
    # 6. Print Results
    print("\n--- Model Evaluation Results ---")
    print(f"Logistic Regression Accuracy: {lr_acc:.2%}")
    print(f"Naive Bayes Accuracy: {nb_acc:.2%}")
    
    print("\nProject Status: Completed Successfully!")
    print("Logic: We cleaned the tweets, converted them to TF-IDF vectors, and used simple classifiers.")

if __name__ == "__main__":
    main()
