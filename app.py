import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# --- Load and prepare data ---
df = pd.read_csv(r'D:\ML Project\train.csv')

X = df[['ram', 'battery_power', 'int_memory', 'pc', 'clock_speed']]
y = df['price_range']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))

dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt_model.predict(X_test))

# --- Page title ---
st.title("📱 Smartphone Price Category Predictor")
st.write("Enter your phone specs below and we will tell you which price category it belongs to!")

st.divider()

# --- Input fields ---
st.subheader("Enter Phone Specifications")

ram = st.number_input("RAM (in MB) — example: 8000 for 8GB", min_value=256, max_value=16000, value=4000)
battery = st.number_input("Battery Power (mAh) — example: 5000", min_value=500, max_value=10000, value=3000)
storage = st.number_input("Internal Storage (GB) — example: 128", min_value=2, max_value=512, value=64)
camera = st.number_input("Camera (MP) — example: 48", min_value=1, max_value=108, value=12)
processor = st.number_input("Processor Speed (GHz) — example: 2.5", min_value=0.5, max_value=4.0, value=1.5)

st.divider()

# --- Predict button ---
if st.button("🔮 Predict Price Category"):

    user_input = scaler.transform([[ram, battery, storage, camera, processor]])

    lr_result = lr_model.predict(user_input)[0]
    dt_result = dt_model.predict(user_input)[0]

    categories = {
        0: ("Budget",    "$50 - $150",   "PKR 15,000 - PKR 40,000"),
        1: ("Mid-range", "$150 - $400",  "PKR 40,000 - PKR 110,000"),
        2: ("Premium",   "$400 - $800",  "PKR 110,000 - PKR 220,000"),
        3: ("Premium",   "$400 - $800",  "PKR 110,000 - PKR 220,000"),
    }

    category, usd, pkr = categories[lr_result]

    st.success(f"✅ Your phone belongs to the **{category}** category!")

    st.subheader("💰 Estimated Price Range")
    col1, col2 = st.columns(2)
    col1.metric("US Dollars", usd)
    col2.metric("Pakistani Rupees", pkr)

    st.divider()

    st.subheader("🤖 Model Results")
    col3, col4 = st.columns(2)
    col3.metric("Logistic Regression says", categories[lr_result][0])
    col4.metric("Decision Tree says", categories[dt_result][0])

    st.divider()

    st.subheader("📊 Model Accuracy")
    col5, col6 = st.columns(2)
    col5.metric("Logistic Regression Accuracy", f"{round(lr_acc * 100, 2)}%")
    col6.metric("Decision Tree Accuracy", f"{round(dt_acc * 100, 2)}%")