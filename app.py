from flask import Flask, request, jsonify
import pickle
import re

# Flask app banao
app = Flask(__name__)

# Model load karo
with open('model/model.pkl', 'rb') as f:
    vectorizer, model = pickle.load(f)

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Step 1 - Home page
@app.route('/')
def home():
    return "spam classifier was running ✅"

# Step 2 - Predict route
@app.route('/predict', methods=['POST'])
def predict():
    # Message lo
    data = request.get_json()
    message = data.get('message', '')

    if not message:
        return jsonify({'error': 'Message do!'})

    # Clean karo
    cleaned = clean_text(message)

    # Model se predict karo
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    confidence = model.predict_proba(vec)[0].max()

    # Result bhejo
    return jsonify({
        'message': message,
        'result': 'SPAM ❌' if prediction == 1 else 'NORMAL ✅',
        'confidence': f"{confidence * 100:.1f}%"
    })

if __name__ == '__main__':
    app.run(debug=True)