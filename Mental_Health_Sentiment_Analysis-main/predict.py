import re
import joblib
import nltk

from nltk.corpus import stopwords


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

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove punctuation
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Remove stopwords
    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ==========================================
# USER INPUT
# ==========================================

text = input(
    "\nEnter a statement for prediction: "
)


# ==========================================
# CLEAN TEXT
# ==========================================

cleaned_text = clean_text(text)


# ==========================================
# TF-IDF TRANSFORMATION
# ==========================================

text_tfidf = tfidf.transform(
    [cleaned_text]
)


# ==========================================
# PREDICTION
# ==========================================

prediction = model.predict(
    text_tfidf
)


# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n===================================")
print("MENTAL HEALTH TEXT CLASSIFICATION")
print("===================================")

print(
    "Predicted Category:",
    prediction[0]
)

print("\nNote:")
print(
    "This system is an NLP classification "
    "project and is not a medical diagnosis."
)