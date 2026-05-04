import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Step 1 - Clean data load karo
df = pd.read_csv('data/clean_spam.csv')
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna(subset=['clean_message'])

# Step 2 - Data baanto
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_message'],
    df['label'],
    test_size=0.2,
    random_state=42
)

# Step 3 - TF-IDF lagao
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 4 - Model banao aur train karo
print("Model training...")
model = LogisticRegression()
model.fit(X_train_vec, y_train)
print("Model trained ✅")

# Step 5 - Model test karo
y_pred = model.predict(X_test_vec)

# Step 6 - Accuracy dekho
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Step 7 - Apna khud ka message test karo
print("\n--- Test Your Message ---")
test_messages = [
    "Free entry win cash prize call now",
    "Hey how are you doing today",
    "Congratulations you won 1000 pounds call now",
    "Can we meet for lunch tomorrow?"
]

for msg in test_messages:
    msg_vec = vectorizer.transform([msg])
    prediction = model.predict(msg_vec)[0]
    confidence = model.predict_proba(msg_vec)[0].max()
    result = "SPAM ❌" if prediction == 1 else "NORMAL ✅"
    print(f"\nMessage: {msg}")
    print(f"Result: {result} (Confidence: {confidence*100:.1f}%)")

# Step 8 - Model save karo
import os
os.makedirs('model', exist_ok=True)
with open('model/model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model), f)
print("\n\nModel saved! 🎉")