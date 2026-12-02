
import joblib  #Predictions test

# Load saved models
category_model = joblib.load("models/category_model.pkl")  #– category aur urgency ke trained models load karta hai.
urgency_model = joblib.load("models/urgency_model.pkl")

# New customer messages for independent testing
test_messages = [
    "I am unable to access my profile even after resetting my password.",
    "My refund has not arrived in my bank account after 10 days.",
    "The payment page freezes whenever I try to complete a purchase.",
    "I received someone else's package instead of my order.",
    "My account was locked and I cannot access important information.",
    "The application keeps showing an unexpected error.",
    "I was charged for a subscription that I never purchased.",
    "My delivery status has not changed for the last five days.",
    "I need help updating the email address linked to my account.",
    "The website is not loading and I cannot complete my work.",
    "I have been charged twice and need this issue investigated urgently.",
    "My order arrived with missing items."
]

print("\n========== INDEPENDENT MODEL TESTING ==========\n")

for message in test_messages:

    category = category_model.predict([message])[0] #customer ki problem ki category predict karta hai.
    urgency = urgency_model.predict([message])[0] #customer ki problem ki urgency  hidh ya normal predict karta hai.

    print("Customer Message:", message)
    print("Predicted Category:", category)
    print("Predicted Urgency:", urgency)
    print("-" * 60)
#This file performs independent testing using 12 new customer
#  messages that are separate from the training examples. 
# It checks whether our trained models can predict the correct
#  support category and urgency for unseen messages."