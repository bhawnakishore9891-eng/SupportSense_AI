
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/support_tickets.csv")

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)


# ==========================================
# 2. DATA QUALITY CHECK
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Messages:")
print(df["message"].duplicated().sum())

print("\nDataset Information:")
print(df.info())


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove unnecessary punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_message"] = df["message"].apply(clean_text)


# ==========================================
# 4. CHECK CLEANED DATA
# ==========================================

print("\nOriginal Message:")
print(df["message"].iloc[0])

print("\nCleaned Message:")
print(df["clean_message"].iloc[0])

print("\nCleaned Dataset Shape:")
print(df.shape)


# ==========================================
# 5. CATEGORY DISTRIBUTION
# ==========================================

Path("outputs").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="category",
    hue="category",
    order=df["category"].value_counts().index,
    legend=False
)

plt.title("Customer Support Category Distribution")
plt.xlabel("Issue Category")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/category_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 6. URGENCY DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="urgency",
    hue="urgency",
    legend=False
)

plt.title("Customer Support Urgency Distribution")
plt.xlabel("Urgency Level")
plt.ylabel("Number of Tickets")

plt.tight_layout()

plt.savefig(
    "outputs/urgency_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 7. CATEGORY VS URGENCY
# ==========================================

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="category",
    hue="urgency"
)

plt.title("Category vs Urgency Distribution")
plt.xlabel("Issue Category")
plt.ylabel("Number of Tickets")

plt.tight_layout()

plt.savefig(
    "outputs/category_urgency_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 8. SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    "dataset/cleaned_support_tickets.csv",
    index=False
)

print("\nAnalysis Completed Successfully!")

print("\nCleaned Dataset Saved:")
print("dataset/cleaned_support_tickets.csv")

print("\nVisualizations Saved:")
print("outputs/category_distribution.png")
print("outputs/urgency_distribution.png")
print("outputs/category_urgency_distribution.png")
