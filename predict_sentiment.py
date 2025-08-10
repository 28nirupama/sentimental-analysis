import pickle

# Load the saved model and vectorizer
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def predict_sentiment(review_text):
    review_text = review_text.lower()
    vector = vectorizer.transform([review_text])
    prediction = model.predict(vector)[0]
    return prediction

# 🌟 Take input from the user
print("\n🔍 Product Review Sentiment Analyzer")
print("Type 'exit' to stop.\n")

while True:
    user_input = input("Enter a product review: ")
    if user_input.lower() == "exit":
        print("Goodbye! 👋")
        break
    
    sentiment = predict_sentiment(user_input)
    print(f"➡️ Sentiment: {sentiment}\n")
