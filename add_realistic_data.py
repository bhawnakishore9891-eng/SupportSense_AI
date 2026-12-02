import pandas as pd    #extra examples add

# Load existing dataset
df = pd.read_csv("dataset/cleaned_support_tickets.csv")

# New realistic customer support messages
new_data = [

    # BILLING
    ["I paid my electricity bill twice by mistake.", "Billing", "High"],
    ["My refund is still pending after two weeks.", "Billing", "Normal"],
    ["There is an unknown transaction on my statement.", "Billing", "High"],
    ["I want to download last month's invoice.", "Billing", "Normal"],
    ["The subscription renewal amount is different from what I expected.", "Billing", "Normal"],
    ["My card was charged but the payment confirmation failed.", "Billing", "High"],

    # ACCOUNT / LOGIN
    ["I cannot sign in even though my password is correct.", "Account/Login", "High"],
    ["Please help me change the phone number on my profile.", "Account/Login", "Normal"],
    ["My account has been locked and I cannot access my work files.", "Account/Login", "High"],
    ["I would like to update my registered email address.", "Account/Login", "Normal"],
    ["The verification code is not arriving on my phone.", "Account/Login", "Normal"],
    ["Someone may have accessed my account without permission.", "Account/Login", "High"],

    # ORDER / DELIVERY
    ["My parcel has not arrived even though the delivery date passed.", "Order/Delivery", "Normal"],
    ["I received a completely different product from what I ordered.", "Order/Delivery", "Normal"],
    ["The delivery person marked my package delivered but I never received it.", "Order/Delivery", "High"],
    ["Can you tell me when my order will be shipped?", "Order/Delivery", "Normal"],
    ["My package contains a damaged item.", "Order/Delivery", "Normal"],
    ["I need to cancel an order that was placed accidentally.", "Order/Delivery", "Normal"],

    # TECHNICAL
    ["The mobile application crashes every time I open the payment screen.", "Technical", "High"],
    ["The website takes a few extra seconds to load.", "Technical", "Normal"],
    ["I cannot upload documents because the page keeps freezing.", "Technical", "High"],
    ["The profile picture upload feature is not working.", "Technical", "Normal"],
    ["The entire service is unavailable and our team cannot work.", "Technical", "High"],
    ["The dashboard layout looks different after the recent update.", "Technical", "Normal"]
]

# Convert new records into DataFrame
new_df = pd.DataFrame(
    new_data,
    columns=["message", "category", "urgency"]
)

# Add ticket IDs
start_id = 3000 #Har new record ko unique ticket ID milti hai.
#IDs NEW03000 se NEW03023 tak hongi.
new_df.insert(    #ka matlab ID ko first column mein add karn
    0,
    "ticket_id",
    [f"NEW{i:05d}" for i in range(start_id, start_id + len(new_df))]
)

# Clean new messages using same basic cleaning style
new_df["clean_message"] = (
    new_df["message"]
    .str.lower()
    .str.replace(r"[^a-z0-9\s]", "", regex=True) #Special characters remove karta hai
    .str.replace(r"\s+", " ", regex=True) #multiple spaces ko single space mein convert karta ha 
    .str.strip()#Starting/ending spaces remove karta hai
)

# Save additional dataset separately
new_df.to_csv(
    "dataset/additional_realistic_tickets.csv",
    index=False
)

print("New realistic dataset created!")
print("New records:", len(new_df))
print("\nCategory distribution:")
print(new_df["category"].value_counts())

print("\nUrgency distribution:")
print(new_df["urgency"].value_counts())