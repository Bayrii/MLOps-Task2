import time
from io import BytesIO
import pandas as pd
import requests
import streamlit as st

# ---------------- Page setup ----------------
st.set_page_config(
    page_title="ML Predictor",
    layout="wide",
    page_icon="🤔",
)

# ---------------- Helper functions ----------------
def detect_mime(filename: str) -> str:
    fname = (filename or "").lower()
    if fname.endswith(".csv"):
        return "text/csv"
    if fname.endswith((".xlsx", ".xls")):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return "application/octet-stream"

def load_df_from_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame | None:
    try:
        bio = BytesIO(file_bytes)
        if filename.lower().endswith(".csv"):
            return pd.read_csv(bio)
        else:
            return pd.read_excel(bio)
    except Exception as e:
        st.error(f"Failed to load file: {e}")
        return None

def send_to_api(file_bytes: bytes, filename: str, api_url: str, target_col: str) -> dict | None:
    try:
        files = {"file": (filename, file_bytes, detect_mime(filename))}
        data = {"target_column": target_col}
        resp = requests.post(api_url, files=files, data=data, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API Error {resp.status_code}: {resp.text[:500]}")
            return None
    except Exception as e:
        st.error(f"Network or unexpected error: {e}")
        return None

# ---------------- Sidebar ----------------
st.sidebar.header(" 👇 DOWN HERE")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
api_url = st.sidebar.text_input("Backend API URL", "http://localhost:8000/predict")

# ---------------- Main ----------------
st.header("👋🏻 Welcome to the Predictor")
st.subheader("Upload dataset and I will predict it a column 🤔")
st.subheader("👈 LOOK LEFT")
if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    df = load_df_from_bytes(file_bytes, uploaded_file.name)
    
    if df is not None:
        st.success(f"Loaded `{uploaded_file.name}` with {len(df)} rows and {len(df.columns)} columns.")
        st.dataframe(df.head(5), use_container_width=True)
        
        # Ask user for target column
        target_col = st.selectbox("Select the target column to predict", options=df.columns)
        
        if st.button("🚀 Generate Predictions"):
            with st.spinner("Sending data to backend..."):
                start = time.time()
                response = send_to_api(file_bytes, uploaded_file.name, api_url, target_col)
                elapsed = round(time.time() - start, 3)
                
                if response and response.get("status") == "success":
                    preds = response["data"]["predictions"]
                    n = min(len(preds), len(df))
                    df_results = df.head(n).copy()
                    df_results["Prediction"] = preds
                    
                    st.subheader("🎯 Prediction Results")
                    st.dataframe(df_results, use_container_width=True, height=400)
                    st.markdown(f"**Processing time:** {elapsed}s")
                    st.markdown(f"**Number of predictions:** {len(preds)}")
                    
                    # Download button
                    st.download_button(
                        "📥 Download Predictions (CSV)",
                        df_results.to_csv(index=False),
                        file_name=f"predictions_{int(time.time())}.csv",
                        mime="text/csv",
                    )

