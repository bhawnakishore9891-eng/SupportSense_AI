import pandas as pd   #Text ko numerical features mein convert
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_support_tickets.csv")

# Select cleaned messages
messages = df["clean_message"].fillna("")

# Apply TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(messages)

# Display results
print("Original Dataset Shape:", df.shape)
print("TF-IDF Matrix Shape:", X.shape)

print("\nFirst 20 Features:")
print(tfidf.get_feature_names_out()[:20])

print("\nFirst Message Vector:")
print(X[0].toarray())