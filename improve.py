import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Step 1 - Data load karo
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

# Step 3 - TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 4 - Model 1: Logistic Regression
print("=" * 40)
print("MODEL 1: Logistic Regression")
print("=" * 40)
lr_model = LogisticRegression()
lr_model.fit(X_train_vec, y_train)
lr_pred = lr_model.predict(X_test_vec)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"Accuracy: {lr_accuracy * 100:.2f}%")
print(classification_report(y_test, lr_pred, target_names=['Ham', 'Spam']))

# Step 5 - Model 2: Naive Bayes
print("=" * 40)
print("MODEL 2: Naive Bayes")
print("=" * 40)
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_pred = nb_model.predict(X_test_vec)
nb_accuracy = accuracy_score(y_test, nb_pred)
print(f"Accuracy: {nb_accuracy * 100:.2f}%")
print(classification_report(y_test, nb_pred, target_names=['Ham', 'Spam']))

# Step 6 - Kaun better hai?
print("=" * 40)
print("COMPARISON:")
print("=" * 40)
print(f"Logistic Regression: {lr_accuracy * 100:.2f}%")
print(f"Naive Bayes:         {nb_accuracy * 100:.2f}%")

if nb_accuracy > lr_accuracy:
    print("\nWinner: Naive Bayes! 🏆")
    best_model = nb_model
else:
    print("\nWinner: Logistic Regression! 🏆")
    best_model = lr_model

# Step 7 - Best model save karo
import os
os.makedirs('model', exist_ok=True)
with open('model/model.pkl', 'wb') as f:
    pickle.dump((vectorizer, best_model), f)
print("\nBest model saved ✅")