import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope

# Suppress runtime optimization and feature convergence warnings for clean logging
warnings.filterwarnings('ignore')

# Establish global layout configurations for the Streamlit application view
st.set_page_config(
    page_title="Enterprise Anomaly Detection Engine", 
    page_icon="🔍", 
    layout="wide"
)

# Render main interface titles and architectural subtitle markers
st.title("Enterprise Multi-Algorithm Anomaly Detection Dashboard")
st.markdown("### Automated unsupervised learning pipeline for risk assessment and financial fraud isolation.")
st.markdown("---")

# =====================================================================
# SIDEBAR HYPERPARAMETER CONFIGURATION
# =====================================================================
st.sidebar.header("Model Parameters")

# Global contamination threshold defining expected outlier ratios in the population
contamination_rate = st.sidebar.slider(
    "Contamination Rate (Expected Fraud %)", 
    min_value=0.01, 
    max_value=0.10, 
    value=0.03, 
    step=0.01
)

st.sidebar.markdown("---")

# =====================================================================
# BLOCK 1: DATA INGESTION AND PREPROCESSING PIPELINE
# =====================================================================
# Load target transaction history records
raw_data = pd.read_csv("CC GENERAL.csv")

# Isolate numeric behavioral metrics by removing unique primary key strings
df_numeric = raw_data.drop('CUST_ID', axis=1)

# Impute missing feature values using feature-wise median statistics to preserve row distribution
df_numeric['MINIMUM_PAYMENTS'] = df_numeric['MINIMUM_PAYMENTS'].fillna(df_numeric['MINIMUM_PAYMENTS'].median())
df_numeric['CREDIT_LIMIT'] = df_numeric['CREDIT_LIMIT'].fillna(df_numeric['CREDIT_LIMIT'].median())

# Fit data to a standard scaler to prevent high-magnitude features from skewing distance math
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_numeric)

# =====================================================================
# BLOCK 2: UNSUPERVISED RISK ENGINE EXECUTION
# =====================================================================

# 1. Isolation Forest: Tree-based isolation of localized extreme value coordinates
iso_model = IsolationForest(contamination=contamination_rate, random_state=42)
raw_data['Isolation_Forest_Flag'] = iso_model.fit_predict(X_scaled)

# 2. One-Class SVM: Curvilinear hyperplane optimization to bound nominal dense clusters
svm_model = OneClassSVM(kernel='rbf', nu=contamination_rate)
raw_data['One_Class_SVM_Flag'] = svm_model.fit_predict(X_scaled)

# 3. Local Outlier Factor: K-nearest neighbor local density variance analysis
lof_model = LocalOutlierFactor(n_neighbors=20, contamination=contamination_rate)
raw_data['Local_Outlier_Factor_Flag'] = lof_model.fit_predict(X_scaled)

# 4. Elliptic Envelope: Robust covariance estimation assuming an underlying Gaussian distribution
env_model = EllipticEnvelope(contamination=contamination_rate, random_state=42)
raw_data['Elliptic_Envelope_Flag'] = env_model.fit_predict(X_scaled)

# =====================================================================
# BLOCK 3: CONSENSUS VOTING LOGIC (ENSEMBLE ENFORCEMENT)
# =====================================================================
# Flag records as true only if all four discrete statistical systems return an anomaly label (-1)
raw_data['Consensus_Fraud'] = (
    (raw_data['Isolation_Forest_Flag'] == -1) &
    (raw_data['One_Class_SVM_Flag'] == -1) &
    (raw_data['Local_Outlier_Factor_Flag'] == -1) &
    (raw_data['Elliptic_Envelope_Flag'] == -1)
)

# Compile raw consensus frequencies for statistical layout KPIs
total_fraud_cases = raw_data['Consensus_Fraud'].sum()

# =====================================================================
# BLOCK 4: STREAMLIT USER INTERFACE & COMPILATION RENDERING
# =====================================================================
# Allocate interface grid system for metric summary blocks
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="Total Population Scanned", value=f"{len(raw_data):,}")
with col2:
    st.metric(label="Consensus Fraud Isolated", value=f"{total_fraud_cases} Accounts")
with col3:
    st.metric(label="Configured Anomaly Bound", value=f"{contamination_rate * 100:.1f}%")
    
st.markdown("---")

# Split the dashboard content columns into an asymmetrical visualization layout
plot_col, data_col = st.columns([3, 2])

with plot_col:
    st.subheader("Statistical Outlier Distribution Plot")
    
    # Initialize matplotlib plotting canvas using object-oriented container bounds
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Render scatter matrix positions for typical customer groups
    sns.scatterplot(
        data=raw_data[raw_data['Consensus_Fraud'] == False], 
        x='BALANCE', y='PURCHASES', 
        color='royalblue', alpha=0.3, label='Normal Distribution Range', ax=ax
    )
    
    # Overlay strategic markers tracking extreme multidimensional outliers
    sns.scatterplot(
        data=raw_data[raw_data['Consensus_Fraud'] == True], 
        x='BALANCE', y='PURCHASES', 
        color='crimson', s=130, edgecolor='black', marker='X', label='Validated Anomalies', ax=ax
    )
    
    # Enforce standard formatting styles across plot axes
    ax.set_xlabel("Account Balance ($)", fontsize=10)
    ax.set_ylabel("Total Purchases ($)", fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right')
    
    st.pyplot(fig)

with data_col:
    st.subheader("High-Risk High-Priority Accounts Table")
    st.write("Targeted customer index records matching critical risk vectors across all systems:")
    
    # Extract structural risk features for audited rows matching consensus rules
    fraud_profiles = raw_data[raw_data['Consensus_Fraud'] == True][['BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT']]
    st.dataframe(fraud_profiles, use_container_width=True)
    
    # Format and pack report data matrices into an executable CSV export stream
    csv_report = fraud_profiles.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Strategic Risk Report (CSV)",
        data=csv_report,
        file_name="Consensus_Risk_Profiles.csv",
        mime="text/csv",
    )