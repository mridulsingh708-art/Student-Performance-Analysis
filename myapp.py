import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

# Page Configuration
st.set_page_config(page_title="SSPMAS - Viva Demo", layout="centered")

st.title("🎓 Student Performance Analysis System")
st.caption("Live Intelligence & Early-Warning Predictor Demo")

# 1. Synthetic Training Pipeline (Simulating Database Engine)
@st.cache_data
def train_models():
    np.random.seed(42)
    n = 200
    attendance = np.random.uniform(50, 100, n)
    mid_sem = np.random.uniform(30, 100, n)
    assignments = np.random.uniform(40, 100, n)
    
    # Target Logic
    score = 0.45 * attendance + 0.35 * mid_sem + 0.20 * assignments
    at_risk = (score < 65) | (attendance < 75)  # 75% Attendance Eligibility Rule
    
    X = pd.DataFrame({
        'Attendance (%)': attendance,
        'Mid_Sem_Marks': mid_sem,
        'Assignment_Completion (%)': assignments
    })
    y_risk = at_risk.astype(int)
    
    rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_model.fit(X, y_risk)
    
    reg_model = LinearRegression()
    reg_model.fit(X, score)
    
    return rf_model, reg_model

rf_model, reg_model = train_models()

# 2. Interactive Input Panel
st.subheader("📋 Enter Student Formative Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    att = st.slider("Attendance (%)", 0, 100, 78)
with col2:
    mid = st.slider("Mid-Sem Test (100)", 0, 100, 62)
with col3:
    ass = st.slider("Assignments (%)", 0, 100, 85)

# 3. Live Inference
input_data = pd.DataFrame([[att, mid, ass]], columns=['Attendance (%)', 'Mid_Sem_Marks', 'Assignment_Completion (%)'])

predicted_score = reg_model.predict(input_data)[0]
is_at_risk = rf_model.predict(input_data)[0]

st.divider()

# 4. Display Results
st.subheader("🎯 Predictive Output")
col_a, col_b = st.columns(2)

with col_a:
    st.metric(label="Predicted Final Score", value=f"{predicted_score:.1f} / 100")

with col_b:
    if att < 75:
        st.error("🚨 AT-RISK: Attendance Debarment Rule (< 75%)")
    elif is_at_risk == 1:
        st.warning("⚠️ AT-RISK: Academic Remediation Needed")
    else:
        st.success("✅ SATISFACTORY: On Track")

# 5. Feature Importance Visual
st.subheader("📊 Feature Weight Distribution")
feature_imp = pd.Series(rf_model.feature_importances_, index=input_data.columns)
st.bar_chart(feature_imp)