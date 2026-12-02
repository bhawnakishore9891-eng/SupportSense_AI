import pandas as pd   #Training/testing data split
from pathlib import Path 
from sklearn.model_selection import train_test_split

# Project folder path
BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(
    BASE_DIR / "dataset" / "cleaned_support_tickets.csv"
)

# Input data
X = df["clean_message"]

# Target labels
y_category = df["category"]
y_urgency = df["urgency"]

# Split data for category prediction
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X,
    y_category,
    test_size=0.20,
    random_state=42,
    stratify=y_category
)

# Split data for urgency prediction
X_train_urg, X_test_urg, y_train_urg, y_test_urg = train_test_split(
    X,
    y_urgency,
    test_size=0.20,
    random_state=42,
    stratify=y_urgency
)

# Display results
print("CATEGORY CLASSIFICATION")
print("Training samples:", len(X_train_cat))
print("Testing samples:", len(X_test_cat))

print("\nURGENCY CLASSIFICATION")
print("Training samples:", len(X_train_urg))
print("Testing samples:", len(X_test_urg))

print("\nTrain-Test Split Completed Successfully!")