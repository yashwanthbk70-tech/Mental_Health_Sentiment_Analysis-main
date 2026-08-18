import streamlit as st
import re
import joblib
import nltk

from nltk.corpus import stopwords


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Mental Health Sentiment Analysis",
    page_icon="🧠",
    layout="centered"
)


# ==========================================
# LOAD MODEL AND VECTORIZER
# ==========================================

model = joblib.load("mental_health_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english"))


# ==========================================
# TEXT CLEANING FUNCTION
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ==========================================
# TITLE
# ==========================================

st.title("🧠 Mental Health Sentiment Analysis")

st.subheader(
    "Sentiment Analysis for Mental Health Monitoring"
)

st.write(
    """
    This application uses Natural Language Processing (NLP)
    and a Linear Support Vector Machine (SVM) model to
    classify text into mental-health-related categories.
    """
)


# ==========================================
# INFORMATION
# ==========================================

st.info(
    """
    **Categories:** Anxiety, Bipolar, Depression, Normal,
    Personality Disorder, Stress, and Suicidal.
    """
)


# ==========================================
# TEXT INPUT
# ==========================================

st.write("### Enter a statement")

user_text = st.text_area(
    "Type your statement below:",
    placeholder="Example: I have been feeling worried and unable to sleep.",
    height=150
)


# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button("🔍 Analyze Statement"):

    if user_text.strip() == "":
        
        st.warning(
            "Please enter a statement before analyzing."
        )

    else:

        # Clean input
        cleaned_text = clean_text(user_text)

        # Convert text into TF-IDF
        text_tfidf = tfidf.transform(
            [cleaned_text]
        )

        # Predict category
        prediction = model.predict(
            text_tfidf
        )

        predicted_category = prediction[0]

        # Display result
        st.success(
            f"Predicted Category: {predicted_category}"
        )

        st.write("### Analysis Result")

        st.write(
            f"""
            Based on the text classification model,
            the entered statement was classified as:

            **{predicted_category}**
            """
        )


# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.warning(
    """
    ⚠️ **Important:** This application is developed
    for educational and research purposes. It performs
    text classification and is NOT a medical diagnostic
    tool. The result should not be used as a substitute
    for professional mental health assessment.
    """
)