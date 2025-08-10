import streamlit as st
import pickle

# Load model and vectorizer
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Title
st.title("🧠 Product Review Sentiment Analyzer")
st.write("Type a product review and I’ll tell you the sentiment!")

# Input from user
user_input = st.text_area("✍️ Enter your review here:")

if st.button("🔍 Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review to analyze.")
    else:
        # Preprocess & Predict
        processed = user_input.lower()
        vector = vectorizer.transform([processed])
        prediction = model.predict(vector)[0]
        
        st.success(f"📢 Sentiment: **{prediction}**")


# to run this in cmd type: streamlit run sentiment_app.py

