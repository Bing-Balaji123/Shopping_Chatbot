from flask import Flask, request, jsonify
import json
import pickle
import random
import nltk
from flask import Flask, request, jsonify, render_template

from nltk.stem import PorterStemmer

# Initialize Flask app
app = Flask(__name__)

# 🔹 PASTE HERE (HOME ROUTE)
@app.route('/')
def home():
    return render_template('index.html')


# Load trained model and vectorizer
model = pickle.load(open('model/chatbot_model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

# Load intents
with open('data/intents.json', 'r', encoding='utf-8') as file:
    intents = json.load(file)


stemmer = PorterStemmer()

def preprocess_text(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [stemmer.stem(word) for word in tokens if word.isalnum()]
    return " ".join(tokens)

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.json.get('message')

    if not user_input:
        return jsonify({"reply": "Please enter a message."})

    processed_input = preprocess_text(user_input)
    vector_input = vectorizer.transform([processed_input])

    predicted_tag = model.predict(vector_input)[0]

    for intent in intents['intents']:
        if intent['tag'] == predicted_tag:
            reply = random.choice(intent['responses'])
            return jsonify({"reply": reply})

    return jsonify({"reply": "Sorry, I didn't understand that."})

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
