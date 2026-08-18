# 🧠 Emotion Detector

A simple **Natural Language Processing (NLP)** project that predicts the emotion expressed in a given text using **TF-IDF Vectorization** and **Logistic Regression**.

The project includes a Streamlit web interface where users can enter a sentence and get the predicted emotion along with the model's confidence.

## 🚀 Live Demo

Open the deployed application here:

[Emotion Detector — Streamlit App](https://emotion-detectorgit-g9tclfthg6xpzvj5laeyz7.streamlit.app/)

---

## 📌 Project Overview

The goal of this project is to classify text into different emotional categories using traditional machine learning and NLP techniques.

The dataset contains **16,000 text samples** with **6 different emotion classes**.

The project follows a basic NLP pipeline:

```text
Raw Text
   ↓
Text Preprocessing
   ↓
TF-IDF Vectorization
   ↓
Logistic Regression
   ↓
Emotion Prediction
   ↓
Streamlit UI
```

---

## 🎯 Emotions Detected

The model is trained to identify six emotions:

* 😢 Sadness
* 😡 Anger
* ❤️ Love
* 😊 Joy
* 😨 Fear
* 😲 Surprise

---

## 🤖 Machine Learning Model

Three approaches were experimented with during development:

| Approach                               |   Accuracy |
| -------------------------------------- | ---------: |
| Bag of Words + Multinomial Naive Bayes |     76.81% |
| TF-IDF + Multinomial Naive Bayes       |     66.09% |
| **TF-IDF + Logistic Regression**       | **86.28%** |

The **TF-IDF + Logistic Regression** model was selected for the final application because it achieved the highest accuracy among the tested approaches.

---

## 🧹 Text Preprocessing

Before training the model, the text goes through several preprocessing steps:

1. Convert text to lowercase
2. Remove punctuation
3. Remove numbers
4. Remove emojis/non-ASCII characters
5. Remove English stopwords

This helps reduce unnecessary variation in the input text before converting it into numerical features.

---

## 🛠️ Tech Stack

* **Python**
* **Pandas**
* **Scikit-learn**
* **NLTK**
* **TF-IDF Vectorizer**
* **Logistic Regression**
* **Streamlit**
* **Git & GitHub**

---

## 📂 Project Structure

```text
emotion-detector/
│
├── app.py
├── train_model.py
├── train_model.ipynb
├── train.txt
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
└── .gitignore

### File Description

| File               | Purpose                               |
| ------------------ | ------------------------------------- |
| `app.py`           | Streamlit application                 |
| `train_model.py`   | Data preprocessing and model training |
| `train.txt`        | Training dataset                      |
| `model.pkl`        | Trained Logistic Regression model     |
| `vectorizer.pkl`   | Saved TF-IDF vectorizer               |
| `requirements.txt` | Python dependencies                   |
| `README.md`        | Project documentation                 |

---

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/anudeepnakka3-star/emotion-detector.git
cd emotion-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

This generates:

```text
model.pkl
vectorizer.pkl
```

### 4. Start the Streamlit application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

---

## 💡 Example

### Input

```text
I am extremely happy today!
```

### Output

```text
😊 Detected Emotion: JOY

Confidence: XX.XX%
```

---

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

Every time the project is updated and pushed to GitHub, the deployed application can be updated accordingly.

---

## 📊 Model Performance

The final model achieved an accuracy of:

### **86.28%**

using:

```text
TF-IDF Vectorization
        +
Logistic Regression
```

The accuracy was obtained using an **80/20 train-test split** with `random_state=42`.

---

## 🔮 Possible Future Improvements

Some possible improvements for this project include:

* Improve preprocessing and feature engineering
* Experiment with different machine learning algorithms
* Use word and character n-grams
* Perform hyperparameter tuning
* Display probabilities for all six emotions
* Add emotion probability charts
* Improve the Streamlit UI
* Experiment with transformer-based NLP models such as BERT
* Add support for longer text and real-world user inputs

---

## ⚠️ Limitations

This project uses a traditional machine learning approach based on TF-IDF features and Logistic Regression.

Therefore, the model may struggle with:

* Sarcasm
* Complex sentences
* Mixed emotions
* Context-dependent emotions
* Unusual or unseen vocabulary

The predicted emotion should therefore be treated as a machine-learning classification result rather than a definitive interpretation of someone's emotional state.

---

## 👨‍💻 Author

** Nakka Anudeep**

Engineering Student | AI & Data Science

Built as an NLP and Machine Learning project using Python and Streamlit.

---




