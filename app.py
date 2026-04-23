"""
app.py — Streamlit UI for Student Performance Evaluator
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os

# ── Page config ─────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered"
)

# ── Load model & scaler ──────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("⚠️ model.joblib / scaler.joblib not found. Run train_ann.py first.")
    st.stop()

# ── Evaluation function ──────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    X_new      = np.array([[attendance, assignment, quiz, mid, study_hours]])
    X_scaled   = scaler.transform(X_new)
    prediction = model.predict(X_scaled)[0]
    proba      = model.predict_proba(X_scaled)[0]
    confidence = round(proba[prediction] * 100, 1)
    label      = "Pass" if prediction == 1 else "Fail"
    return {"result": int(prediction), "label": label,
            "confidence": confidence, "proba": proba}

# ── UI ───────────────────────────────────────
st.title("🎓 ANN Student Performance Evaluator")
st.markdown("Enter student details below to predict **Pass / Fail** using a trained Artificial Neural Network.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("📅 Attendance (%)",        0, 100, 75)
    assignment  = st.slider("📝 Assignment Marks",       0, 100, 70)
    quiz        = st.slider("❓ Quiz Marks",             0, 100, 65)

with col2:
    mid         = st.slider("📖 Mid-Term Marks",         0, 100, 60)
    study_hours = st.slider("⏱️ Daily Study Hours",      0,  20,  5)

st.divider()

if st.button("🔍 Predict Result", use_container_width=True, type="primary"):
    res = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    if res['label'] == "Pass":
        st.success(f"✅  **PASS** — Confidence: {res['confidence']}%")
        st.balloons()
    else:
        st.error(f"❌  **FAIL** — Confidence: {res['confidence']}%")

    # Probability bar
    st.markdown("#### Prediction Probability")
    prob_col1, prob_col2 = st.columns(2)
    prob_col1.metric("Fail Probability", f"{res['proba'][0]*100:.1f}%")
    prob_col2.metric("Pass Probability", f"{res['proba'][1]*100:.1f}%")

    st.progress(int(res['proba'][1] * 100))

    # Performance level (Bonus)
    total_score = (assignment + quiz + mid) / 3
    if total_score >= 75 and study_hours >= 6:
        level = "🟢 High Performance"
    elif total_score >= 50 and study_hours >= 3:
        level = "🟡 Medium Performance"
    else:
        level = "🔴 Low Performance"

    st.info(f"**Performance Level:** {level}")

    # Input summary
    with st.expander("📋 Input Summary"):
        st.json({
            "attendance":   attendance,
            "assignment":   assignment,
            "quiz":         quiz,
            "mid":          mid,
            "study_hours":  study_hours,
            "prediction":   res['label'],
            "confidence":   f"{res['confidence']}%"
        })

st.divider()
st.caption("Model: MLPClassifier (ANN) · scikit-learn · Trained on 480 student records")
