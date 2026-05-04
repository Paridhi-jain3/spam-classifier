import pandas as pd

df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("Total messages:", df.shape[0])
print("\nfirst 5 rows:")
print(df.head())

print("\n how many SPAM aur NORMAL messages hain?")
print(df['label'].value_counts())