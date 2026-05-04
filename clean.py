import pandas as pd
import re

# Step 1 - Dataset load karo
df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Step 2 - Ek message dekho pehle cleaning se
print("BEFORE CLEANING:")
print(df['message'][2])

# Step 3 - Cleaning function banao
def clean_text(text):
    # Sab lowercase karo
    text = text.lower()
    # Numbers hatao
    text = re.sub(r'\d+', '', text)
    # Special characters hatao
    text = re.sub(r'[^\w\s]', '', text)
    # Extra spaces hatao
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Step 4 - Saare messages clean karo
df['clean_message'] = df['message'].apply(clean_text)

# Step 5 - Ek message dekho cleaning ke baad
print("\nAFTER CLEANING:")
print(df['clean_message'][2])

# Step 6 - Pehli 5 rows dekho
print("\nfirst 5 cleaned messages:")
print(df[['label', 'clean_message']].head())

# Step 7 - Save karo
df.to_csv('data/clean_spam.csv', index=False)
print("\nsaved cleaned data to 'data/clean_spam.csv'")