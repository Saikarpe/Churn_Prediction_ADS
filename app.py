import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="E-Commerce ML Portal", page_icon="🛍️", layout="wide")

st.title("🛍️ E-Commerce ML Intelligence Portal")
st.markdown("Predict Customer Churn & Detect Anomalous Buying Patterns.")

# Check if PCA models exist
models_exist = all([os.path.exists('churn_pipeline_pca.pkl'), 
                    os.path.exists('anomaly_model.pkl'), 
                    os.path.exists('feature_columns.pkl')])

if not models_exist:
    st.error("⚠️ **Models not found.** Please run the Jupyter Notebook completely (or `train_models.py`) to generate the exported model `.pkl` files first.")
    st.stop()

# Load models and artifacts
@st.cache_resource
def load_models():
    churn_pipeline = joblib.load('churn_pipeline_pca.pkl')
    anomaly_model = joblib.load('anomaly_model.pkl')
    features = joblib.load('feature_columns.pkl')
    return churn_pipeline, anomaly_model, features

churn_pipeline, anomaly_model, feature_columns = load_models()

tab1, tab2 = st.tabs(["📊 Prediction Dashboard", "📈 Dataset Insights"])

with tab1:
    st.header("Assess a Customer")
    st.markdown("Fill out the 6 key attributes to generate intelligence for a single customer.")
    
    with st.form("customer_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            tenure = st.number_input("Tenure (Months)", min_value=0, value=12)
            cashback = st.number_input("Average Cashback Amount Received ($)", min_value=0.0, value=150.0)
            order_count = st.number_input("Lifetime Total Order Count", min_value=1, value=2)
            
        with col2:
            satisfaction = st.slider("Satisfaction Score (1-5)", 1, 5, 3)
            complain_input = st.selectbox("Raised Complain Recently?", ["Yes", "No"])
            complain = 1 if complain_input == "Yes" else 0
            day_since_order = st.number_input("Days Since Last Order", min_value=0, value=5)
            
        submitted = st.form_submit_button("Run Analysis pipeline")
        
    if submitted:
        # Construct raw dataframe for prediction matched exactly to Pipeline input
        input_data = pd.DataFrame([{
            'Tenure': tenure,
            'CashbackAmount': cashback,
            'OrderCount': order_count,
            'SatisfactionScore': satisfaction,
            'Complain': complain,
            'DaySinceLastOrder': day_since_order
        }])
        
        # Ensure column order matches exactly what the model was trained on
        model_input = input_data[feature_columns]
        
        # Anomaly Detection check
        anomaly_score = anomaly_model.predict(model_input)[0]
        
        # Churn check prediction (The loaded Pipeline applies StandardScaler -> PCA -> Random Forest automatically!)
        churn_pred = churn_pipeline.predict(model_input)[0]
        churn_prob = churn_pipeline.predict_proba(model_input)[0][1]
        
        st.divider()
        st.subheader("Intelligence Results")
        
        c1, c2 = st.columns(2)
        with c1:
            if anomaly_score == -1:
                st.warning("⚠️ **ANOMALOUS BUYER DETECTED**")
                st.markdown("This customer's buying metrics deviate significantly from the norm. Investigate for potential fraud or erratic behaviour.")
            else:
                st.success("✅ **Normal Buyer Profile**")
                st.markdown("Metrics appear standard.")
        
        with c2:
            if churn_pred == 1:
                st.error(f"🚨 **HIGH CHURN RISK** ({churn_prob*100:.1f}%)")
                st.markdown("This user is highly likely to churn. Recommend applying retention strategies such as exclusive discounts.")
            else:
                st.success(f"🟢 **LOW CHURN RISK** ({(1-churn_prob)*100:.1f}% confidence)")
                st.markdown("This user is forecasted to remain loyal to the platform.")

with tab2:
    st.header("Global Platform Highlights")
    try:
        raw_df = pd.read_csv('E_Commerce_Dataset.csv')
        st.write("Current Dataset shape: ", raw_df.shape)
        
        st.markdown("### User Retention via Satisfaction Score")
        fig, ax = plt.subplots(figsize=(8,3))
        sns.countplot(data=raw_df, x='SatisfactionScore', hue='Churn', palette='coolwarm', ax=ax)
        st.pyplot(fig)
        
        st.markdown("### User Churn vs Tenure")
        fig2, ax2 = plt.subplots(figsize=(8,3))
        sns.boxplot(data=raw_df, y='Tenure', x='Churn', palette='Set2', ax=ax2)
        st.pyplot(fig2)
        
    except Exception as e:
        st.info("Ensure `E_Commerce_Dataset.csv` is correctly placed in the directory to see insights.")
