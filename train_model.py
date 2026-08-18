import pandas as pd
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import nltk
from nltk.corpus import stopwords


# -------------------------
# Load dataset
# -------------------------

df = pd.read_csv(
    "train.txt",
    sep=";",
    header=None,
    names=["text", "emotion"]
)


# -------------------------
# Text preprocessing
# -------------------------

df["text"] = df["text"].apply(lambda x: x.lower())


def remove_punc(text):
    return text.translate(
        str.maketrans("", "", string.punctuation)
    )


def remove_numbers(text):
    return "".join(
        char for char in text
        if not char.isdigit()
    )


def remove_emojis(text):
    return "".join(
        char for char in text
        if char.isascii()
    )


df["text"] = df["text"].apply(remove_punc)
df["text"] = df["text"].apply(remove_numbers)
df["text"] = df["text"].apply(remove_emojis)


# -------------------------
# Remove stopwords
# -------------------------



nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


def remove_stopwords(text):
    words = text.split()

    cleaned = []

    for word in words:
        if word not in stop_words:
            cleaned.append(word)

    return " ".join(cleaned)


df["text"] = df["text"].apply(remove_stopwords)


# -------------------------
# Train/test split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["emotion"],
    test_size=0.20,
    random_state=42
)


# -------------------------
# TF-IDF
# -------------------------

vectorizer = TfidfVectorizer()

X_train_tf = vectorizer.fit_transform(X_train)


# -------------------------
# Logistic Regression
# -------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tf, y_train)


# -------------------------
# Save model
# -------------------------

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)


with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)


print("Model trained and saved successfully!")