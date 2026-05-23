# Enterprise Financial Fraud & Anomaly Detection Pipeline

An enterprise-grade risk assessment platform that deploys an unsupervised learning ensemble model to isolate critical financial anomalies and fraudulent patterns within credit card populations.

## Key Features
- **Multi-Algorithm Core:** Implements 4 distinct statistical models to eliminate single-point model bias.
- **Consensus Voting Architecture:** Flags accounts only when all 4 independent engines validate the anomaly.
- **Interactive Controls:** Built entirely with Streamlit, featuring real-time dynamic contamination rate sliders.

## Algorithmic Architecture
1. **Isolation Forest:** Tree-based partitioning optimized for isolating multidimensional extreme coordinates.
2. **One-Class SVM:** Curvilinear hyperplane boundary optimization to enclose nominal high-density clusters.
3. **Local Outlier Factor (LOF):** K-Nearest Neighbor density variance tracking for localized context detection.
4. **Elliptic Envelope:** Robust covariance distance estimation optimized for Gaussian distributions.

## Local Deployment
To run this application locally, execute the following commands in your environment terminal:

```bash
pip install -r requirements.txt
streamlit run fraud_detection_app.py
