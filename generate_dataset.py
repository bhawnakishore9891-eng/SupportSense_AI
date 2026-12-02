
import pandas as pd  #Dataset generate
import random
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

random.seed(42)

OUTPUT_DIR = Path("dataset")
OUTPUT_DIR.mkdir(exist_ok=True)

TICKETS_PER_COMBINATION = 300

# ==========================================
# 2. CUSTOMER SUPPORT DATA
# ==========================================

data = {
    "Billing": {
        "issues": [
            "payment was deducted twice",
            "refund has not been credited",
            "UPI transaction is still pending",
            "incorrect amount was charged",
            "card payment was declined",
            "invoice contains an incorrect amount",
            "subscription payment was processed again",
            "wallet balance was deducted incorrectly",
            "transaction status is showing failed",
            "I was charged for a cancelled order"
        ],
        "contexts": [
            "during an online purchase",
            "while paying through UPI",
            "after using my debit card",
            "on my latest transaction",
            "while renewing my subscription",
            "after cancelling my order",
            "in my payment history",
            "when checking my account balance"
        ]
    },

    "Account/Login": {
        "issues": [
            "I cannot log in to my account",
            "the OTP is not arriving",
            "my password reset is not working",
            "my account has been locked",
            "the login page keeps rejecting my credentials",
            "I cannot verify my registered email",
            "my account session keeps expiring",
            "I am unable to change my password",
            "two factor authentication is failing",
            "my account access has suddenly stopped"
        ],
        "contexts": [
            "when accessing the mobile application",
            "while using the website",
            "after updating my password",
            "when trying to verify my identity",
            "after several login attempts",
            "on my registered account",
            "while accessing my profile",
            "after receiving a security notification"
        ]
    },

    "Order/Delivery": {
        "issues": [
            "my order has not been delivered",
            "the package arrived damaged",
            "I received the wrong product",
            "my order tracking is not updating",
            "the delivery agent has not contacted me",
            "my package is marked delivered but is missing",
            "the order was cancelled unexpectedly",
            "one item is missing from my package",
            "the delivery date keeps changing",
            "my replacement order has not arrived"
        ],
        "contexts": [
            "for my recent online purchase",
            "according to the tracking page",
            "after waiting for several days",
            "at my registered delivery address",
            "for an order placed last week",
            "after receiving the delivery notification",
            "while checking my order status",
            "for my latest shopping order"
        ]
    },

    "Technical": {
        "issues": [
            "the application keeps crashing",
            "the website is showing an error",
            "the screen freezes during use",
            "the application is loading very slowly",
            "the search feature is not working",
            "I cannot upload my documents",
            "the dashboard is displaying incorrect information",
            "the application closes unexpectedly",
            "the page is not responding",
            "I am unable to complete a software update"
        ],
        "contexts": [
            "when opening the mobile application",
            "while using the website dashboard",
            "after installing the latest update",
            "during normal application usage",
            "when accessing my account",
            "while submitting a request",
            "on my mobile device",
            "after the latest software update"
        ]
    }
}

# ==========================================
# 3. URGENCY DESCRIPTIONS
# ==========================================

urgency_phrases = {
    "High": [
        "This is affecting an important service and needs immediate attention.",
        "I need this issue resolved as soon as possible.",
        "This problem is preventing me from completing an important task.",
        "The issue is causing significant inconvenience and requires urgent support.",
        "Please escalate this issue to the concerned support team.",
        "I am unable to continue using the service because of this problem.",
        "This situation needs prompt investigation and resolution.",
        "I have already tried several solutions but the issue remains unresolved."
    ],

    "Normal": [
        "Please check this issue whenever possible.",
        "I would appreciate some assistance with this request.",
        "Please let me know how this can be resolved.",
        "I would like some guidance from the support team.",
        "There is no immediate deadline for resolving this issue.",
        "Please review this concern and share an update.",
        "I am contacting support to understand the issue.",
        "Kindly help me with this request when convenient."
    ]
}

# ==========================================
# 4. MESSAGE FORMATS
# ==========================================

templates = [
    "Hello, {issue} {context}. {urgency}",
    "I am contacting customer support because {issue} {context}. {urgency}",
    "Dear support team, {issue} {context}. {urgency}",
    "I am facing an issue where {issue} {context}. {urgency}",
    "Please help me. {issue} {context}. {urgency}"
]

# ==========================================
# 5. GENERATE LABELLED DATASET
# ==========================================

records = []
ticket_number = 1

for category, details in data.items():

    for urgency in ["High", "Normal"]:

        messages = set()

        while len(messages) < TICKETS_PER_COMBINATION:

            issue = random.choice(details["issues"])
            context = random.choice(details["contexts"])
            urgency_text = random.choice(
                urgency_phrases[urgency]
            )
            template = random.choice(templates)

            message = template.format(
                issue=issue,
                context=context,
                urgency=urgency_text
            )

            messages.add(message)

        for message in messages:

            records.append({
                "ticket_id": f"TKT{ticket_number:05d}",
                "message": message,
                "category": category,
                "urgency": urgency
            })

            ticket_number += 1

# ==========================================
# 6. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(records)

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ==========================================
# 7. SAVE DATASET
# ==========================================

output_path = OUTPUT_DIR / "support_tickets.csv"

df.to_csv(output_path, index=False)

# ==========================================
# 8. DATASET INFORMATION
# ==========================================

print("\n========== SUPPORTSENSE AI ==========")

print("\nDataset successfully created!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head().to_string(index=False))

print("\nCategory Distribution:")
print(df["category"].value_counts())

print("\nUrgency Distribution:")
print(df["urgency"].value_counts())

print("\nCategory vs Urgency:")
print(pd.crosstab(df["category"], df["urgency"]))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Messages:")
print(df["message"].duplicated().sum())

print("\nSaved Location:")
print(output_path.resolve())

print("\n=====================================")
