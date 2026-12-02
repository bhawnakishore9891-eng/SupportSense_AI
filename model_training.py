
import pandas as pd  #Dono models train

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load cleaned dataset
df = pd.read_csv("dataset/final_support_tickets.csv")

# 2. Input and target columns
X = df["clean_message"]

y_category = df["category"]
y_urgency = df["urgency"]

# 3. Split data for category classification
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X, y_category,
    test_size=0.20,
    random_state=42,
    stratify=y_category
)

# 4. Split data for urgency classification
X_train_urg, X_test_urg, y_train_urg, y_test_urg = train_test_split(
    X, y_urgency,
    test_size=0.20,
    random_state=42,
    stratify=y_urgency
)

# 5. Create Category Classification Pipeline
category_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train Category Model
category_model.fit(X_train_cat, y_train_cat)

# 7. Create Urgency Classification Pipeline
urgency_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000)),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced" #automatically class weights calculate karta hai, taaki model kisi ek class ko zyada importance na de.
    ))
])

# 8. Train Urgency Model
urgency_model.fit(X_train_urg, y_train_urg)

print("Category Model Training Completed!")
print("Urgency Model Training Completed!")

print("\nCategory Model Classes:")
print(category_model.classes_)

print("\nUrgency Model Classes:")
print(urgency_model.classes_)


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Category Model Evaluation
y_pred_cat = category_model.predict(X_test_cat)

print("\n========== CATEGORY MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_test_cat, y_pred_cat))

print("Macro F1:", f1_score(
    y_test_cat, y_pred_cat, average="macro"
))

print("Weighted F1:", f1_score(
    y_test_cat, y_pred_cat, average="weighted"
))

print("\nClassification Report:")
print(classification_report(y_test_cat, y_pred_cat))

print("Confusion Matrix:")
print(confusion_matrix(y_test_cat, y_pred_cat))


# Urgency Model Evaluation
y_pred_urg = urgency_model.predict(X_test_urg)

print("\n========== URGENCY MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_test_urg, y_pred_urg))

print("Macro F1:", f1_score(
    y_test_urg, y_pred_urg, average="macro"
))

print("Weighted F1:", f1_score(
    y_test_urg, y_pred_urg, average="weighted"
))

print("\nClassification Report:")
print(classification_report(y_test_urg, y_pred_urg))

print("Confusion Matrix:")
print(confusion_matrix(y_test_urg, y_pred_urg))


import joblib

# Save Category Model
joblib.dump(
    category_model,
    "models/category_model.pkl"
)

# Save Urgency Model
joblib.dump(
    urgency_model,
    "models/urgency_model.pkl"
)

print("\nBoth Models Saved Successfully!")
