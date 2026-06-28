import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page config
st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# Title
st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.markdown(
    """
This AI model analyzes movie reviews and predicts whether the sentiment is **Positive** or **Negative**.

**Model:** Logistic Regression  
**Vectorizer:** TF-IDF  
**Dataset:** IMDb Reviews (5000 samples)  
**Accuracy:** 84.5%
"""
)

review = st.text_area(
    "Enter a movie review:",
    height=150
)

if st.button("Analyze Sentiment"):

    if review.strip():

        review_vector = vectorizer.transform([review])

        prediction = model.predict(review_vector)[0]

        probabilities = model.predict_proba(
            review_vector
        )[0]

        confidence = max(probabilities) * 100

        st.divider()

        if prediction == "pos":

            st.success(
                f"😊 Positive Review"
            )

        else:

            st.error(
                f"😞 Negative Review"
            )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

# Examples
st.divider()

st.subheader("Try Examples")

st.code(
    "This movie was absolutely amazing and inspiring."
)

st.code(
    "Worst movie I have ever watched."
)