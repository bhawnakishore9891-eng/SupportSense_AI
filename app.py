import pandas as pd
from pathlib import Path
import streamlit as st
import joblib
import re
import uuid
import html
from datetime import datetime
from textwrap import dedent

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
CATEGORY_MODEL_PATH = BASE_DIR / "models" / "category_model.pkl"
URGENCY_MODEL_PATH = BASE_DIR / "models" / "urgency_model.pkl"
CSS_PATH = Path(__file__).resolve().parent / "style.css"
TICKETS_FILE = BASE_DIR / "dataset" / "tickets.csv"

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SupportSense AI",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 3. LOAD CUSTOM CSS
# ==========================================

if CSS_PATH.exists():
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

st.markdown(
    """
    <style>
    #MainMenu, footer { visibility: hidden; }

    .aurora-tag {
        display: inline-block;
        padding: 7px 15px;
        border-radius: 30px;
        background: rgba(34,211,238,0.10);
        border: 1px solid rgba(34,211,238,0.35);
        color: #22D3EE;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 15px;
    }

    .hero-title {
        font-size: clamp(34px, 5vw, 52px);
        font-weight: 800;
        line-height: 1.2;
        background: linear-gradient(90deg, #FFFFFF, #A78BFA, #22D3EE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-description {
        color: #A5B4CF;
        font-size: 16px;
        line-height: 1.7;
        max-width: 760px;
    }

    .aurora-card { min-height: 190px; }

    .category-icon {
        font-size: 36px;
        margin-bottom: 12px;
    }

    .ticket-banner {
        background: linear-gradient(120deg, rgba(124,58,237,0.20), rgba(8,145,178,0.15));
        border: 1px solid rgba(139,92,246,0.35);
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 25px;
    }

    .success-box {
        background: rgba(34,197,94,0.10);
        border: 1px solid rgba(34,197,94,0.35);
        padding: 20px;
        border-radius: 15px;
    }

    section[data-testid="stSidebar"] .stButton button {
        text-align: left;
        width: 100%;
    }

    /* NOVI floating robot assistant */
    .st-key-novi_widget {
        position: fixed !important;
        right: 24px !important;
        bottom: 20px !important;
        z-index: 999999 !important;
        width: 90px;
        padding: 0;
        border: 0;
        border-radius: 20px;
        background: transparent;
        box-shadow: none;
    }
    .st-key-novi_widget:has(.novi-greeting) {
        width: 285px;
        padding: 10px;
        border: 1px solid rgba(34, 211, 238, 0.42);
        background: rgba(7, 19, 43, 0.94);
        box-shadow: 0 0 25px rgba(0, 210, 255, 0.24);
        backdrop-filter: blur(14px);
    }
    .st-key-novi_widget [data-testid="stVerticalBlock"] { gap: 8px; }
    .st-key-novi_widget:not(:has(.novi-greeting)) [data-testid="stVerticalBlock"] { gap: 0; }
    .st-key-novi_widget .novi-greeting {
        color: #e7faff;
        background: linear-gradient(135deg, rgba(18, 55, 91, .98), rgba(42, 29, 83, .98));
        border: 1px solid rgba(34, 211, 238, .35);
        border-radius: 15px;
        padding: 12px;
        font-size: 13px;
        line-height: 1.5;
        margin-bottom: 5px;
    }
    .st-key-novi_widget button {
        border: 1px solid rgba(34, 211, 238, .55) !important;
        background: linear-gradient(135deg, #0b3155, #29205a) !important;
        color: #e8fbff !important;
        border-radius: 14px !important;
        min-height: 42px;
    }
    .st-key-novi_widget button:hover {
        border-color: #67efff !important;
        box-shadow: 0 0 14px rgba(34, 211, 238, .35) !important;
        color: white !important;
    }
    /* NOVI: CSS-drawn holographic robot (no emoji bubble) */
    .st-key-novi_toggle {
        width: 104px !important;
        height: 112px !important;
        margin-left: auto !important;
        overflow: visible !important;
    }
    .st-key-novi_toggle button {
        position: relative !important;
        width: 104px !important;
        height: 112px !important;
        min-height: 112px !important;
        padding: 0 !important;
        margin: 0 !important;
        border: 0 !important;
        border-radius: 18px !important;
        background: transparent !important;
        box-shadow: none !important;
        color: transparent !important;
        font-size: 0 !important;
        overflow: visible !important;
        transition: transform .22s ease, filter .22s ease;
    }
    .st-key-novi_toggle button::before {
        content: "";
        position: absolute;
        z-index: 2;
        width: 60px;
        height: 51px;
        left: 22px;
        top: 8px;
        border: 2px solid #a8f3ff;
        border-radius: 43% 43% 38% 38%;
        background:
            radial-gradient(circle at 29% 48%, #00f6ff 0 4px, #0876a8 5px, transparent 7px),
            radial-gradient(circle at 71% 48%, #00f6ff 0 4px, #0876a8 5px, transparent 7px),
            linear-gradient(180deg, #f7ffff 0%, #b9eaff 28%, #4c91c9 72%, #174b83 100%);
        box-shadow:
            0 0 13px rgba(34, 211, 238, .95),
            inset 0 -7px 10px rgba(8, 43, 91, .45),
            0 0 28px rgba(0, 210, 255, .35);
    }
    .st-key-novi_toggle button::after {
        content: "";
        position: absolute;
        z-index: 1;
        width: 46px;
        height: 37px;
        left: 29px;
        bottom: 8px;
        border: 2px solid #8deaff;
        border-radius: 13px 13px 17px 17px;
        background:
            radial-gradient(circle at 50% 42%, #00f6ff 0 5px, rgba(0, 246, 255, .22) 6px, transparent 11px),
            linear-gradient(145deg, #eaffff 0%, #78bce5 38%, #24558c 100%);
        box-shadow:
            -19px 3px 0 -7px #5b9bc9,
            19px 3px 0 -7px #5b9bc9,
            0 0 16px rgba(34, 211, 238, .55),
            inset 0 -6px 8px rgba(8, 43, 91, .4);
    }
    .st-key-novi_toggle button:hover {
        transform: translateY(-5px) scale(1.05);
        filter: drop-shadow(0 0 12px rgba(0, 220, 255, .8));
        background: transparent !important;
    }
    .st-key-novi_toggle button:focus {
        outline: 2px solid #67efff !important;
        outline-offset: 4px !important;
    }
    @media (max-width: 600px) {
        .st-key-novi_widget { right: 10px !important; bottom: 10px !important; width: 250px; }
        .st-key-novi_toggle { width: 88px !important; height: 100px !important; }
        .st-key-novi_toggle button { width: 88px !important; height: 100px !important; min-height: 100px !important; }
        .st-key-novi_toggle button::before { left: 14px; }
        .st-key-novi_toggle button::after { left: 21px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 4. LOAD MACHINE LEARNING MODELS
# ==========================================

@st.cache_resource
def load_models():
    if not CATEGORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Category model not found: {CATEGORY_MODEL_PATH}"
        )
    if not URGENCY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Urgency model not found: {URGENCY_MODEL_PATH}"
        )

    category_model = joblib.load(CATEGORY_MODEL_PATH)
    urgency_model = joblib.load(URGENCY_MODEL_PATH)
    return category_model, urgency_model


# ==========================================
# 5. PERMANENT TICKET STORAGE
# ==========================================

def save_ticket(ticket):
    """Append one submitted ticket to the permanent CSV file."""
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)

    ticket_df = pd.DataFrame([ticket])

    if TICKETS_FILE.exists() and TICKETS_FILE.stat().st_size > 0:
        ticket_df.to_csv(
            TICKETS_FILE,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8"
        )
    else:
        ticket_df.to_csv(
            TICKETS_FILE,
            mode="w",
            header=True,
            index=False,
            encoding="utf-8"
        )


# ==========================================
# 6. TEXT PREPROCESSING
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# 7. SUPPORT CATEGORIES
# ==========================================

categories = {
    "Account & Login": {
        "icon": "🔐",
        "description": "Login problems, passwords and account access.",
        "issues": [
            "Unable to Login", "Forgot Password", "Account Locked",
            "Update Profile", "Change Email or Phone", "Other Account Issue"
        ]
    },
    "Billing & Payments": {
        "icon": "💳",
        "description": "Payments, refunds, invoices and billing issues.",
        "issues": [
            "Payment Failed", "Refund Not Received", "Double Payment",
            "Incorrect Charges", "Subscription Issue", "Other Billing Issue"
        ]
    },
    "Order & Delivery": {
        "icon": "📦",
        "description": "Track orders, delivery delays and missing items.",
        "issues": [
            "Track My Order", "Order Delayed", "Order Cancelled",
            "Missing Items", "Wrong Product Received", "Other Order Issue"
        ]
    },
    "Technical Support": {
        "icon": "⚙️",
        "description": "App errors, website issues and technical problems.",
        "issues": [
            "App Not Working", "Website Not Loading", "Application Error",
            "Page Loading Slowly", "Other Technical Issue"
        ]
    }
}

# ==========================================
# 8. SESSION STATE + LOAD SAVED TICKETS
# ==========================================

if "tickets" not in st.session_state:
    if TICKETS_FILE.exists() and TICKETS_FILE.stat().st_size > 0:
        try:
            st.session_state.tickets = (
                pd.read_csv(TICKETS_FILE)
                .fillna("")
                .to_dict("records")
            )
        except Exception as error:
            st.session_state.tickets = []
            st.error(f"Could not load saved tickets: {error}")
    else:
        st.session_state.tickets = []

if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"

if "selected_category" not in st.session_state:
    st.session_state.selected_category = "Account & Login"

if "last_ticket" not in st.session_state:
    st.session_state.last_ticket = None

# ==========================================
# 9. NAVIGATION FUNCTIONS
# ==========================================

def navigate(page):
    st.session_state.current_page = page


def select_category(category):
    st.session_state.selected_category = category
    st.session_state.support_category = category
    st.session_state.current_page = "Raise a Ticket"

# ==========================================
# 10. SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown(
        dedent("""
        <div style="padding: 10px 0 20px 0;">
            <div style="font-size:35px;">🎧</div>
            <h2 style="margin:0;">SupportSense</h2>
            <p style="color:#22D3EE; font-size:12px;">AI CUSTOMER SUPPORT</p>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.divider()
    st.caption("MAIN MENU")

    if st.button("🏠  Home", use_container_width=True):
        navigate("Home")
        st.rerun()

    if st.button("🎫  Raise a Ticket", use_container_width=True):
        navigate("Raise a Ticket")
        st.rerun()

    if st.button("📋  My Tickets", use_container_width=True):
        navigate("My Tickets")
        st.rerun()

    st.divider()

    st.markdown(
        dedent("""
        <div style="
            background:rgba(139,92,246,0.12);
            border:1px solid rgba(139,92,246,0.25);
            padding:15px;
            border-radius:14px;
        ">
            <p style="font-size:13px; color:#22D3EE;">✨ POWERED BY AI</p>
            <p style="font-size:12px; color:#A5B4CF;">
                Intelligent ticket classification and urgency detection.
            </p>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.write("")
    st.caption("SupportSense AI | Version 1.0")

# ==========================================
# 11. HOME PAGE
# ==========================================

if st.session_state.current_page == "Home":
    st.markdown(
        '<div class="aurora-tag">✦ INTELLIGENT SUPPORT PLATFORM</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        dedent("""
        <div class="hero-section aurora-glow">
            <div class="hero-title">Support, Simplified.</div>
            <p class="hero-description">
                Welcome to SupportSense AI — your intelligent
                customer support assistant. Tell us what you
                need help with and let AI guide your support journey.
            </p>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.markdown("## How can we help you?")
    st.markdown("Select a support category to get started.")
    st.write("")

    category_list = list(categories.items())

    for row in range(2):
        cols = st.columns(2)

        for col_index in range(2):
            index = row * 2 + col_index
            category, details = category_list[index]

            with cols[col_index]:
                safe_category = html.escape(category)
                safe_description = html.escape(details["description"])

                st.markdown(
                    dedent(f"""
                    <div class="aurora-card">
                        <div class="category-icon">{details['icon']}</div>
                        <h3>{safe_category}</h3>
                        <p>{safe_description}</p>
                    </div>
                    """),
                    unsafe_allow_html=True
                )

                if st.button(
                    f"Explore {category} →",
                    key=f"category_{index}",
                    use_container_width=True
                ):
                    select_category(category)
                    st.rerun()

                st.write("")

    total_tickets = len(st.session_state.tickets)
    high_tickets = sum(
        1 for ticket in st.session_state.tickets
        if ticket["AI Predicted Urgency"] == "High"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Support Categories", "04")
    with col2:
        st.metric("Tickets Submitted", total_tickets)
    with col3:
        st.metric("High Urgency Tickets", high_tickets)

    st.markdown(
        dedent("""
        <div class="footer">
            Smart Support. Faster Solutions. Better Experience.
        </div>
        """),
        unsafe_allow_html=True
    )

# ==========================================
# ==========================================
# 12. RAISE A TICKET PAGE
# ==========================================

elif st.session_state.current_page == "Raise a Ticket":

    st.markdown(
        '<div class="aurora-tag">✦ CUSTOMER SUPPORT</div>',
        unsafe_allow_html=True
    )

    st.title("Raise a Support Ticket")
    st.markdown(
        "Submit your issue and our AI system will analyse your message."
    )

    # Default category
    default_category = st.session_state.selected_category

    if default_category not in categories:
        default_category = "Account & Login"

    # Category dropdown OUTSIDE the form
    selected_category = st.selectbox(
        "Support Category",
        list(categories.keys()),
        index=list(categories.keys()).index(default_category),
        key="support_category"
    )

    # Update category details dynamically
    details = categories[selected_category]

    st.markdown(
        dedent(f"""
        <div class="ticket-banner">
            <h3>{details['icon']} {html.escape(selected_category)}</h3>
            <p>{html.escape(details['description'])}</p>
        </div>
        """),
        unsafe_allow_html=True
    )

    # Ticket form
    with st.form("ticket_form"):

        st.markdown("### Customer Information")

        col1, col2 = st.columns(2)

        with col1:
            customer_name = st.text_input(
                "Full Name",
                placeholder="Enter your name"
            )

        with col2:
            customer_email = st.text_input(
                "Email Address",
                placeholder="Enter your email"
            )

        st.markdown("### Issue Details")

        # Problem dropdown INSIDE the form
        selected_issue = st.selectbox(
            "Select Your Problem",
            categories[selected_category]["issues"]
        )

        message = st.text_area(
            "Describe Your Problem",
            placeholder="Please explain your issue in detail...",
            height=150
        )

        st.write("")

        submit = st.form_submit_button(
            "🚀 Submit Support Ticket",
            use_container_width=True
        )

        if submit:

            if not customer_name.strip():
                st.error("Please enter your name.")

            elif (
                not customer_email.strip()
                or not re.fullmatch(
                    r"[^@\s]+@[^@\s]+\.[^@\s]+",
                    customer_email.strip()
                )
            ):
                st.error("Please enter a valid email address.")

            elif not message.strip():
                st.error("Please describe your problem.")

            else:
                try:
                    category_model, urgency_model = load_models()

                    cleaned_message = clean_text(message)

                    predicted_category = category_model.predict(
                        [cleaned_message]
                    )[0]

                    predicted_urgency = urgency_model.predict(
                        [cleaned_message]
                    )[0]

                    ticket_id = "TKT" + uuid.uuid4().hex[:8].upper()

                    ticket = {
                        "Ticket ID": ticket_id,
                        "Name": customer_name.strip(),
                        "Email": customer_email.strip(),
                        "Selected Category": selected_category,
                        "Problem": selected_issue,
                        "Message": message.strip(),
                        "AI Predicted Category": str(predicted_category),
                        "AI Predicted Urgency": str(predicted_urgency),
                        "Status": "Submitted",
                        "Date": datetime.now().strftime("%d-%m-%Y %H:%M")
                    }

                    # Save ticket permanently
                    save_ticket(ticket)

                    st.session_state.tickets.append(ticket)
                    st.session_state.last_ticket = ticket

                    st.success(
                        "Your support ticket has been submitted successfully!"
                    )

                except Exception as error:
                    st.error(f"Something went wrong: {error}")

    # Ticket Confirmation
    if st.session_state.last_ticket is not None:

        ticket = st.session_state.last_ticket

        st.write("")
        st.markdown("### ✅ Ticket Confirmation")

        st.markdown(
            dedent(f"""
            <div class="success-box">
                <h3>Ticket Submitted Successfully!</h3>
                <p><b>Ticket ID:</b> {html.escape(str(ticket['Ticket ID']))}</p>
                <p><b>AI Category:</b> {html.escape(str(ticket['AI Predicted Category']))}</p>
                <p><b>AI Urgency:</b> {html.escape(str(ticket['AI Predicted Urgency']))}</p>
                <p><b>Status:</b> {html.escape(str(ticket['Status']))}</p>
            </div>
            """),
            unsafe_allow_html=True
        )

        st.info("Please save your Ticket ID for future reference.")

# ==========================================
# 13. MY TICKETS PAGE
# ==========================================

elif st.session_state.current_page == "My Tickets":

    st.markdown(
        '<div class="aurora-tag">✦ TICKET MANAGEMENT</div>',
        unsafe_allow_html=True
    )
    st.title("My Support Tickets")
    st.markdown("View all your submitted support tickets.")

    tickets = st.session_state.tickets

    if not tickets:
        st.info("You have not submitted any support tickets yet.")

        if st.button("Raise Your First Ticket →"):
            navigate("Raise a Ticket")
            st.rerun()

    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Tickets", len(tickets))
        with col2:
            st.metric(
                "High Urgency",
                sum(
                    1 for ticket in tickets
                    if ticket["AI Predicted Urgency"] == "High"
                )
            )
        with col3:
            st.metric(
                "Normal Urgency",
                sum(
                    1 for ticket in tickets
                    if ticket["AI Predicted Urgency"] == "Normal"
                )
            )

        st.divider()

        for ticket in reversed(tickets):
            with st.expander(
                f"🎫 {ticket['Ticket ID']}  |  {ticket['Problem']}"
            ):
                st.write("**Customer:**", ticket["Name"])
                st.write("**Email:**", ticket["Email"])
                st.write("**Selected Category:**", ticket["Selected Category"])
                st.write("**AI Predicted Category:**", ticket["AI Predicted Category"])
                st.write("**AI Predicted Urgency:**", ticket["AI Predicted Urgency"])
                st.write("**Status:**", ticket["Status"])
                st.write("**Date:**", ticket["Date"])
                st.write("**Message:**", ticket["Message"])

# ==========================================
# 14. FOOTER
# ==========================================

st.divider()
st.markdown(
    dedent("""
    <div class="footer">
        <b>SupportSense AI</b><br>
        Intelligent Customer Support Management System<br>
        Powered by Machine Learning
    </div>
    """),
    unsafe_allow_html=True
)


# ==========================================
# 15. NOVI - FLOATING AI SUPPORT ASSISTANT
# ==========================================

if "novi_open" not in st.session_state:
    st.session_state.novi_open = False

with st.container(key="novi_widget"):
    if st.session_state.novi_open:
        st.markdown(
            """
            <div class="novi-greeting">
                <b>Hey! I'm NOVI 🤖</b><br>
                Your AI support assistant.<br>
                Tell me what's troubling you!
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button("🎫  Raise a Ticket", key="novi_raise"):
            st.session_state.current_page = "Raise a Ticket"
            st.session_state.novi_open = False
            st.rerun()

        if st.button("🔍  Track My Tickets", key="novi_track"):
            st.session_state.current_page = "My Tickets"
            st.session_state.novi_open = False
            st.rerun()

        if st.button("💬  Get Support", key="novi_support"):
            st.session_state.current_page = "Raise a Ticket"
            st.session_state.novi_open = False
            st.rerun()

    if st.button(" ", key="novi_toggle", help="Click NOVI, your AI support robot, to chat"):
        st.session_state.novi_open = not st.session_state.novi_open
        st.rerun()

