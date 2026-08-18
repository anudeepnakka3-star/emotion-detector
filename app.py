import streamlit as st
import pickle


# -------------------------
# Load model
# -------------------------

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# -------------------------
# Page configuration
# -------------------------

st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🧠",
    layout="centered"
)


# -------------------------
# UI
# -------------------------

st.title("🧠 Emotion Detector")

st.write(
    "Enter a sentence and let the ML model predict "
    "the emotion behind it."
)

st.divider()

text = st.text_area(
    "Enter your text",
    placeholder="Example: I am feeling really happy today!",
    height=150
)


if st.button("Predict Emotion", use_container_width=True):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:

        # Transform text
        text_vector = vectorizer.transform([text])

        # Prediction
        prediction = model.predict(text_vector)[0]

        # Probability
        probabilities = model.predict_proba(text_vector)[0]

        confidence = max(probabilities) * 100

        # Emotion emojis
        emotion_icons = {
            "sadness": "😢",
            "anger": "😡",
            "love": "❤️",
            "surprise": "😲",
            "fear": "😨",
            "joy": "😊"
        }

        icon = emotion_icons.get(prediction, "🧠")

        st.success(
            f"{icon} Detected Emotion: **{prediction.upper()}**"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


st.divider()

st.caption(
    "Built using TF-IDF + Logistic Regression"
)