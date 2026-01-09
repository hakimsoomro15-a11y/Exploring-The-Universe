# ==========================================================
# 🌌 EXPLORING THE COSMOS
# Stable & Cloud-Safe Streamlit App
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Exploring the Cosmos",
    page_icon="🌌",
    layout="wide"
)

# ==========================================================
# COSMIC UI STYLE
# ==========================================================
st.markdown("""
<style>
.main {
    background-color: #020617;
    color: white;
}
h1, h2, h3 {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================
st.title("🌌 Exploring the Cosmos")
st.write(
    "A Data Science project applying Machine Learning to "
    "Asteroid Hazard Analysis, Exoplanet Detection, and Galaxy Classification."
)

# ==========================================================
# SIDEBAR
# ==========================================================
module = st.sidebar.selectbox(
    "🚀 Select Module",
    ["Asteroid Hazard Analysis", "Exoplanet Prediction", "Galaxy Classification"]
)

# ==========================================================
# ASTEROID HAZARD ANALYSIS
# ==========================================================
if module == "Asteroid Hazard Analysis":
    st.header("🪨 Asteroid Hazard Analysis")

    df = pd.read_csv("data/neo.csv")

    features = [
        "absolute_magnitude",
        "estimated_diameter_min",
        "estimated_diameter_max",
        "relative_velocity",
        "miss_distance"
    ]

    X = df[features]
    y = df["is_hazardous"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Hazard Distribution")
    st.bar_chart(y.value_counts())

# ==========================================================
# EXOPLANET PREDICTION
# ==========================================================
elif module == "Exoplanet Prediction":
    st.header("🪐 Exoplanet Detection")

    df = pd.read_csv("data/kepler.csv")
    df = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]

    df["koi_disposition"] = df["koi_disposition"].map({
        "CONFIRMED": 1,
        "FALSE POSITIVE": 0
    })

    features = [
        "koi_period",
        "koi_duration",
        "koi_depth",
        "koi_prad",
        "koi_teq"
    ]

    X = df[features]
    y = df["koi_disposition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Planet Radius Distribution")
    st.line_chart(df["koi_prad"])

# ==========================================================
# GALAXY CLASSIFICATION
# ==========================================================
else:
    st.header("🌌 Galaxy Classification")

    df = pd.read_csv("data/sdss.csv")

    features = ["u", "g", "r", "i", "z"]
    X = df[features]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Galaxy Class Distribution")
    st.bar_chart(y.value_counts())

# ==========================================================
# FOOTER
# ==========================================================
st.markdown("""
---
🛰 **Exploring the Cosmos**  
Machine Learning • Data Science • Astronomy
""")
