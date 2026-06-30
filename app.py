import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
from datetime import datetime

# -----------------------------------------
# Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="Employee Well-being Analytics",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------
# UI Styling & Color Theory (No Side Outlines, Professional)
# -----------------------------------------
# We apply a cohesive professional palette:
# Primary: Navy Blue (#1A365D)
# Secondary: Slate Gray (#4A5568)
# Accent: Teal (#319795)
# Background: Off-white (#F7FAFC)

st.markdown("""
    <style>
    /* Global background and font */
    .stApp {
        background-color: #F7FAFC;
        color: #2D3748;
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide the sidebar to strictly comply with 'no side outline' */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* Headings */
    h1, h2, h3 {
        color: #1A365D;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    /* Custom divider */
    hr {
        border-top: 1px solid #E2E8F0;
        margin-top: 2rem;
        margin-bottom: 2rem;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #319795;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background-color 0.3s;
    }
    .stButton>button:hover {
        background-color: #285E61;
        color: white;
    }
    
    /* Cards for metrics */
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-title {
        color: #718096;
        font-size: 0.875rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        color: #2B6CB0;
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.5rem;
    }
    
    /* Hide top header line */
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------
# Application Header
# -----------------------------------------
st.markdown("<h1>Employee Well-being Analytics</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #4A5568; font-size: 1.1rem;'>Proactive Insights for Workforce Management & Burnout Prevention</p>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# -----------------------------------------
# Main Input Section (Using Columns instead of Sidebar)
# -----------------------------------------
st.markdown("<h3>Employee Assessment Profile</h3>", unsafe_allow_html=True)
st.write("Enter the organizational and well-being metrics below to generate a risk profile.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    company_type = st.selectbox("Company Type", ["Service", "Product"])
    wfh_setup = st.selectbox("WFH Setup Available", ["Yes", "No"])
    designation = st.slider("Designation Level (1 = Junior, 5 = Senior)", 1, 5, 2)

with col2:
    doj = st.date_input("Date of Joining", datetime(2020, 1, 1))
    resource_alloc = st.slider("Resource Allocation (Hours per day)", 1.0, 10.0, 5.0, 0.5)
    mental_fatigue = st.slider("Mental Fatigue Score (0.0 = Low, 10.0 = High)", 0.0, 10.0, 4.5, 0.1)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------
# Prediction Logic
# -----------------------------------------
@st.cache_resource
def load_models():
    try:
        preprocessor = joblib.load("neuro_preprocessor_pipeline.pkl")
        model = joblib.load("best_model_gradient_boosting.pkl")
        return preprocessor, model
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure the setup script has been run.")
        return None, None

preprocessor, model = load_models()

def predict_burnout():
    if not preprocessor or not model:
        return 0.0
        
    # Calculate tenure
    ref_date = pd.Timestamp.today()
    doj_dt = pd.to_datetime(doj)
    tenure_years = (ref_date - doj_dt).days / 365.25
    
    # Create input dataframe
    input_data = pd.DataFrame({
        'Gender': [gender],
        'Company Type': [company_type],
        'WFH Setup Available': [wfh_setup],
        'Designation': [float(designation)],
        'Resource Allocation': [float(resource_alloc)],
        'Mental Fatigue Score': [float(mental_fatigue)],
        'tenure_years': [tenure_years],
        'Resource Allocation_missing': [False],
        'Mental Fatigue Score_missing': [False],
        'doj_missing': [False]
    })
    
    # Preprocess and predict
    X_processed = preprocessor.transform(input_data)
    
    categorical_cols = ['Gender', 'Company Type', 'WFH Setup Available']
    numeric_cols = [
        'Designation', 'Resource Allocation', 'Mental Fatigue Score', 'tenure_years',
        'Resource Allocation_missing', 'Mental Fatigue Score_missing', 'doj_missing'
    ]
    encoded_cat_cols = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols).tolist()
    final_feature_names = numeric_cols + encoded_cat_cols
    
    X_processed_df = pd.DataFrame(X_processed, columns=final_feature_names)
    
    score = model.predict(X_processed_df)[0]
    return max(0.0, min(1.0, score))

if st.button("Generate Risk Analysis"):
    with st.spinner("Analyzing profile..."):
        time.sleep(1) # Simulate processing time
        burnout_rate = predict_burnout()
        
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<h3>Analysis Results</h3>", unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            risk_level = "High" if burnout_rate > 0.6 else "Medium" if burnout_rate > 0.35 else "Low"
            risk_color = "#E53E3E" if risk_level == "High" else "#D69E2E" if risk_level == "Medium" else "#38A169"
            
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Burnout Rate</div>
                <div class="metric-value">{burnout_rate:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with res_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Risk Assessment</div>
                <div class="metric-value" style="color: {risk_color};">{risk_level} Risk</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("<h4>Recommended Actions</h4>", unsafe_allow_html=True)
        if risk_level == "High":
            st.error("Immediate intervention recommended. Consider mandatory time off, workload redistribution, and scheduling a well-being check-in.")
        elif risk_level == "Medium":
            st.warning("Monitor closely. Evaluate resource allocation and consider offering flexible working hours to prevent escalation.")
        else:
            st.success("Healthy profile. Continue current management practices and maintain open communication.")
