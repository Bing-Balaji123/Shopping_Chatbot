import json
import nltk
import pickle
import random
import numpy as np

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Download required NLTK data
nltk.download('punkt')

stemmer = PorterStemmer()

# Load intents file
with open('data/intents.json', 'r', encoding='utf-8') as file:
    data = json.load(file)


sentences = []
labels = []

# Extract patterns and tags
for intent in data['intents']:
    for pattern in intent['patterns']:
        sentences.append(pattern)
        labels.append(intent['tag'])

# Text preprocessing function
def preprocess_text(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [stemmer.stem(word) for word in tokens if word.isalnum()]
    return " ".join(tokens)

# Apply preprocessing
processed_sentences = [preprocess_text(sentence) for sentence in sentences]

# Convert text to numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_sentences)
y = np.array(labels)

# Train ML model
model = MultinomialNB()
model.fit(X, y)

# Save model and vectorizer
pickle.dump(model, open('model/chatbot_model.pkl', 'wb'))
pickle.dump(vectorizer, open('model/vectorizer.pkl', 'wb'))

print("✅ Training completed and model saved successfully!")
