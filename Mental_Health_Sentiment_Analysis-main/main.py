import pandas as pd
import re
import nltk

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("Combined Data.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

# Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"])

# Remove missing statements
df = df.dropna(subset=["statement"])

# Remove duplicate rows
df = df.drop_duplicates()

# Reset index
df = df.reset_index(drop=True)

print("Dataset shape after cleaning:", df.shape)


# ==========================================
# STEP 3: TEXT PREPROCESSING
# ==========================================

stop_words = set(stopwords.words("english"))


def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# Apply cleaning
df["cleaned_statement"] = df["statement"].apply(clean_text)


# ==========================================
# STEP 4: INPUT AND TARGET
# ==========================================

X = df["cleaned_statement"]
y = df["status"]


# ==========================================
# STEP 5: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# STEP 6: TF-IDF
# ==========================================

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)


# ==========================================
# STEP 7: LOGISTIC REGRESSION
# ==========================================

print("\n===================================")
print("LOGISTIC REGRESSION")
print("===================================")

logistic_model = LogisticRegression(
    max_iter=1000
)

logistic_model.fit(
    X_train_tfidf,
    y_train
)

logistic_pred = logistic_model.predict(
    X_test_tfidf
)

logistic_accuracy = accuracy_score(
    y_test,
    logistic_pred
)

print(
    "Logistic Regression Accuracy:",
    logistic_accuracy
)

print("\nLogistic Regression Report:")

print(
    classification_report(
        y_test,
        logistic_pred
    )
)


# ==========================================
# STEP 8: LINEAR SVM
# ==========================================

print("\n===================================")
print("LINEAR SVM")
print("===================================")

svm_model = LinearSVC()

svm_model.fit(
    X_train_tfidf,
    y_train
)

svm_pred = svm_model.predict(
    X_test_tfidf
)

svm_accuracy = accuracy_score(
    y_test,
    svm_pred
)

print(
    "Linear SVM Accuracy:",
    svm_accuracy
)

print("\nLinear SVM Report:")

print(
    classification_report(
        y_test,
        svm_pred
    )
)


# ==========================================
# STEP 9: MODEL COMPARISON
# ==========================================

print("\n===================================")
print("MODEL COMPARISON")
print("===================================")

print(
    f"Logistic Regression: {logistic_accuracy:.4f}"
)

print(
    f"Linear SVM:          {svm_accuracy:.4f}"
)


# Find best model

if svm_accuracy > logistic_accuracy:

    best_model = svm_model
    best_name = "Linear SVM"

else:

    best_model = logistic_model
    best_name = "Logistic Regression"


print("\nBest Model:", best_name)
# ==========================================
# STEP 10: BEST MODEL EVALUATION
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Get predictions from best model

if best_name == "Linear SVM":
    best_predictions = svm_pred
else:
    best_predictions = logistic_pred


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n===================================")
print("BEST MODEL CLASSIFICATION REPORT")
print("===================================")

print(
    classification_report(
        y_test,
        best_predictions
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    best_predictions
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=best_model.classes_,
    yticklabels=best_model.classes_
)

plt.title(
    "Confusion Matrix - " + best_name
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()


# ==========================================
# MODEL ACCURACY COMPARISON
# ==========================================

models = [
    "Logistic Regression",
    "Linear SVM"
]

accuracies = [
    logistic_accuracy,
    svm_accuracy
]

plt.figure(figsize=(8, 6))

plt.bar(
    models,
    accuracies
)

plt.title("Model Accuracy Comparison")

plt.xlabel("Machine Learning Model")

plt.ylabel("Accuracy")

plt.ylim(0, 1)

plt.tight_layout()

plt.savefig("model_comparison.png")

plt.show()
# ==========================================
# STEP 11: SAVE MODEL AND TF-IDF VECTORIZER
# ==========================================

import joblib

# Save the best model
joblib.dump(
    best_model,
    "mental_health_model.pkl"
)

# Save the TF-IDF vectorizer
joblib.dump(
    tfidf,
    "tfidf_vectorizer.pkl"
)

print("\n===================================")
print("MODEL SAVING")
print("===================================")

print("Best model saved as: mental_health_model.pkl")
print("TF-IDF vectorizer saved as: tfidf_vectorizer.pkl")