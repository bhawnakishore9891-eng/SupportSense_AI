import pandas as pd   #dataset combine karne ke liya

# Load original dataset
original_df = pd.read_csv("dataset/cleaned_support_tickets.csv")

# Load additional realistic dataset
new_df = pd.read_csv("dataset/additional_realistic_tickets.csv")

# Combine both datasets
combined_df = pd.concat(
    [original_df, new_df],
    ignore_index=True
)

# Save combined dataset
combined_df.to_csv(
    "dataset/final_support_tickets.csv",
    index=False
)

print("Datasets Combined Successfully!")

print("\nFinal Dataset Shape:")
print(combined_df.shape)

print("\nCategory Distribution:")
print(combined_df["category"].value_counts())

print("\nUrgency Distribution:")
print(combined_df["urgency"].value_counts())