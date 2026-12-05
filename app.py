
from pathlib import Path
from io import BytesIO
import json
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer


# =====================================================
# 1. CUSTOM TRANSFORMATION
# =====================================================

def amount_log_transform(X):
    X = np.asarray(X, dtype=float).copy()
    X[:, -1] = np.log1p(np.maximum(X[:, -1], 0))
    return X


# Register function for joblib
sys.modules["__main__"].amount_log_transform = amount_log_transform


# =====================================================
# 2. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "extra_trees.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


st.set_page_config(
    page_title="Fraud Guard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 3. SIMPLEIMPUTER COMPATIBILITY FIX
# =====================================================

def fix_imputer_compatibility(model):

    visited = set()

    def repair(obj):

        if id(obj) in visited:
            return

        visited.add(id(obj))

        if isinstance(obj, SimpleImputer):

            if not hasattr(obj, "_fill_dtype"):

                if hasattr(obj, "statistics_"):
                    obj._fill_dtype = obj.statistics_.dtype

        if isinstance(obj, dict):

            for value in obj.values():
                repair(value)

        elif isinstance(obj, (list, tuple)):

            for value in obj:
                repair(value)

        elif hasattr(obj, "__dict__"):

            for value in vars(obj).values():
                repair(value)

    repair(model)

    return model


# =====================================================
# 4. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    # Repair old SimpleImputer objects
    model = fix_imputer_compatibility(model)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    threshold = float(metadata["threshold"])

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The loaded model does not support predict_proba."
        )

    if 1 not in list(model.classes_):
        raise ValueError(
            "Fraud class 1 was not found in the model."
        )

    return model, threshold


# =====================================================
# 5. WHITE PROFESSIONAL DESIGN
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #f4f7f9 !important;
    color: #202532 !important;
}

.main .block-container {
    max-width: 1200px;
    padding-top: 35px;
    padding-bottom: 40px;
}

/* Top header */
header[data-testid="stHeader"] {
    background: #f4f7f9 !important;
}

/* Header card */
.header-card {
    background: #ffffff;
    border: 1px solid #e3e7ec;
    border-radius: 13px;
    padding: 23px 27px;
    margin-bottom: 30px;
}

.brand {
    color: #242532 !important;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -0.7px;
}

.subtitle {
    color: #687080 !important;
    font-size: 14px;
    margin-top: 7px;
}

/* Main headings */
.section-heading {
    color: #242532 !important;
    font-size: 23px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 10px;
}

.section-description {
    color: #596477 !important;
    font-size: 14px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 1px solid #dce1e8 !important;
    border-radius: 12px !important;
    padding: 20px !important;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: #ffffff !important;
}

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #aab4c2 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #242532 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #242532 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 7px !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: #ffffff !important;
}

[data-testid="stFileUploader"] small {
    color: #596477 !important;
}

/* Uploaded file name */
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
    color: #242532 !important;
}

/* Buttons */
.stButton > button {
    background: #242532 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 48px;
    font-size: 15px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #3b3d4c !important;
    color: #ffffff !important;
}

.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
}

/* Download button */
.stDownloadButton > button {
    background: #ed806e !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 46px;
    font-weight: 700;
}

.stDownloadButton > button * {
    color: #ffffff !important;
}

/* File selected message */
.file-message {
    background: #e8f5ee;
    border: 1px solid #b8dfc8;
    color: #176b43 !important;
    border-radius: 9px;
    padding: 14px 17px;
    font-weight: 600;
    margin: 15px 0;
}

/* Result cards */
.metric-card {
    background: #ffffff;
    border: 1px solid #e3e7ec;
    border-radius: 12px;
    padding: 20px;
    min-height: 112px;
}

.metric-title {
    color: #596477 !important;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
}

.metric-value {
    color: #242532 !important;
    font-size: 30px;
    font-weight: 800;
    margin-top: 9px;
}

.fraud-value {
    color: #d94e46 !important;
}

.legitimate-value {
    color: #23865c !important;
}

/* Result message */
.result-message {
    background: #ffffff;
    border: 1px solid #e3e7ec;
    border-radius: 10px;
    padding: 15px 18px;
    color: #242532 !important;
    font-weight: 600;
    margin: 15px 0;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: #ffffff;
    border: 1px solid #e3e7ec;
    border-radius: 10px;
}

/* Error visibility */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #202532 !important;
}

/* Footer */
.footer {
    color: #687080 !important;
    text-align: center;
    font-size: 12px;
    padding: 20px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. HEADER
# =====================================================

st.markdown("""
<div class="header-card">
    <div class="brand">🛡️ FRAUD GUARD</div>
    <div class="subtitle">
        Credit Card Fraud Detection System
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 7. LOAD TRAINED MODEL
# =====================================================

try:

    model, threshold = load_model()

except Exception as error:

    st.error("Could not load the trained model.")
    st.code(str(error))
    st.stop()


# =====================================================
# 8. TRANSACTION FILE UPLOAD
# =====================================================

st.markdown(
    '<div class="section-heading">Transaction Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload your transaction CSV file to detect potentially fraudulent activity.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"],
    accept_multiple_files=False,
    key="transaction_upload"
)


# =====================================================
# 9. CLEAR OLD RESULTS WHEN FILE CHANGES
# =====================================================

if uploaded_file is not None:

    current_file = uploaded_file.name

    if st.session_state.get("current_file") != current_file:

        st.session_state.pop("results", None)
        st.session_state.pop("prediction_done", None)

        st.session_state["current_file"] = current_file


# =====================================================
# 10. PREDICTION
# =====================================================

if uploaded_file is not None:

    st.markdown(
        f'<div class="file-message">'
        f'✓ File selected: {uploaded_file.name}'
        f'</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🔍  PREDICT FRAUD",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing transactions..."):

                # Read uploaded CSV
                df = pd.read_csv(
                    BytesIO(uploaded_file.getvalue())
                )

                if df.empty:
                    st.error("The uploaded CSV file is empty.")
                    st.stop()

                # Remove original target column
                X = df.drop(
                    columns=["Class"],
                    errors="ignore"
                )

                # Check required columns
                missing_columns = [
                    feature
                    for feature in FEATURES
                    if feature not in X.columns
                ]

                if missing_columns:

                    st.error(
                        "Your CSV does not contain all required columns."
                    )

                    st.info(
                        "Required columns: V1, V2, ... V28, Amount"
                    )

                    st.stop()

                # Arrange columns correctly
                X = X[FEATURES].copy()

                # Convert to numeric
                for column in FEATURES:

                    X[column] = pd.to_numeric(
                        X[column],
                        errors="coerce"
                    )

                # Check missing values
                if X.isnull().any().any():

                    st.error(
                        "Missing or invalid values found in the CSV."
                    )

                    st.stop()

                # Check infinite values
                if not np.isfinite(
                    X.to_numpy(dtype=float)
                ).all():

                    st.error(
                        "Invalid numeric values found in the CSV."
                    )

                    st.stop()

                # Predict fraud probability
                probabilities = model.predict_proba(X)

                fraud_index = list(model.classes_).index(1)

                fraud_probabilities = probabilities[:, fraud_index]

                # Apply selected threshold
                predictions = (
                    fraud_probabilities >= threshold
                ).astype(int)

                # Prepare output dataframe
                results = df.copy()

                results["Prediction"] = np.where(
                    predictions == 1,
                    "Fraud",
                    "Legitimate"
                )

                results["Fraud_Probability"] = np.round(
                    fraud_probabilities * 100,
                    2
                )

                # Save output
                st.session_state["results"] = results

                st.session_state["total"] = len(results)

                st.session_state["fraud"] = int(
                    (predictions == 1).sum()
                )

                st.session_state["legitimate"] = int(
                    (predictions == 0).sum()
                )

                st.session_state["prediction_done"] = True

        except Exception as error:

            st.error("Prediction could not be completed.")
            st.code(str(error))


# =====================================================
# 11. DISPLAY PREDICTION RESULTS
# =====================================================

if st.session_state.get("prediction_done", False):

    results = st.session_state["results"]

    total = st.session_state["total"]
    fraud = st.session_state["fraud"]
    legitimate = st.session_state["legitimate"]

    st.divider()

    st.markdown(
        '<div class="section-heading">Prediction Results</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Transactions</div>
            <div class="metric-value">{total:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fraud Detected</div>
            <div class="metric-value fraud-value">{fraud:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Legitimate</div>
            <div class="metric-value legitimate-value">{legitimate:,}</div>
        </div>
        """, unsafe_allow_html=True)

    if fraud > 0:

        st.markdown(
            f'<div class="result-message">'
            f'⚠️ {fraud:,} potentially fraudulent transactions detected.'
            f'</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="result-message">'
            '✓ No potentially fraudulent transactions detected.'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-heading">Transaction Results</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    # Download prediction results
    csv_data = results.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️  DOWNLOAD RESULTS CSV",
        data=csv_data,
        file_name="fraud_detection_results.csv",
        mime="text/csv",
        use_container_width=True
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    FRAUD GUARD · Credit Card Fraud Detection System
</div>
""", unsafe_allow_html=True)
