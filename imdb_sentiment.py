import os
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# =====================================
# Load IMDb Dataset
# =====================================

reviews = []
sentiments = []

dataset_path = "aclImdb/train"

for sentiment in ["pos", "neg"]:

    folder = os.path.join(
        dataset_path,
        sentiment
    )

    for filename in os.listdir(folder):

        filepath = os.path.join(
            folder,
            filename
        )

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as file:

            reviews.append(
                file.read()
            )

            sentiments.append(
                sentiment
            )

# =====================================
# Create DataFrame
# =====================================

data = pd.DataFrame({
    "review": reviews,
    "sentiment": sentiments
})

# Use only 5000 reviews for faster training
data = data.sample(
    5000,
    random_state=42
)

print("Total Reviews:", len(data))

# =====================================
# TF-IDF Vectorization
# =====================================

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(
    data["review"]
)

y = data["sentiment"]

# =====================================
# Train-Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# Train Logistic Regression Model
# =====================================

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)

# =====================================
# Evaluation
# =====================================

accuracy = model.score(
    X_test,
    y_test
)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

y_pred = model.predict(X_test)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# =====================================
# Save Model
# =====================================

joblib.dump(
    model,
    "sentiment_model.pkl"
)

joblib.dump(
    vectorizer,
    "vectorizer.pkl"
)

print(
    "\nModel Saved Successfully!"
)

# =====================================
# Interactive Testing
# =====================================

while True:

    review = input(
        "\nEnter Review (or exit): "
    )

    if review.lower() == "exit":
        break

    review_vector = vectorizer.transform(
        [review]
    )

    prediction = model.predict(
        review_vector
    )

    if prediction[0] == "pos":
        print("Sentiment: Positive 😊")

    else:
        print("Sentiment: Negative 😞")