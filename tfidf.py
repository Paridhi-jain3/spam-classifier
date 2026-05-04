import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Step 1 - Clean data load karo
df = pd.read_csv('data/clean_spam.csv')

# Step 2 - Label ko number mein badlo
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print("Labels:")
print(df['label'].value_counts())

# Step 2.5 - Empty messages hatao
df = df.dropna(subset=['clean_message'])

# Step 3 - Data ko 2 hisson mein baanto
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_message'],
    df['label'],
    test_size=0.2,
    random_state=42
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))

# Step 4 - TF-IDF lagao
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nTF-IDF ke baad shape:")
print("Training data:", X_train_vec.shape)
print("Testing data:", X_test_vec.shape)

# Step 5 - Kuch words dekho
print("\n some important words:")
print(vectorizer.get_feature_names_out()[:20])