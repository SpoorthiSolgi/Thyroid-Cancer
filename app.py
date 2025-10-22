import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# Streamlit Page Config & Custom Styling
# ------------------------------
st.set_page_config(
    page_title="Thyroid Cancer Recurrence Prediction", 
    page_icon="🔬", 
    layout="wide",
    initial_sidebar_state="auto" # Changed to 'auto' to allow access to sidebar
)

# Custom CSS for enhanced aesthetics
st.markdown(
    """
    <style>
    /* Global font and background adjustment for a sleek look */
    .main {
        background-color: #0d1117; /* Dark background */
        color: #e6edf3; /* Light text */
    }
    h1 {
        color: #4CAF50; /* Green highlight for main title */
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-shadow: 2px 2px 4px #000000;
        padding-top: 10px; /* Add some padding to the top */
    }
    h2, h3 {
        color: #64B5F6; /* Light blue for section headers */
        border-bottom: 2px solid #21262d;
        padding-bottom: 5px;
        margin-top: 25px; /* Increased margin */
    }
    /* Style for Streamlit containers and cards */
    .stSpinner > div {
        border-top-color: #4CAF50;
    }
    .stDataFrame {
        border-radius: 10px;
    }
    .stMetric label {
        color: #e6edf3 !important;
        font-size: 1.1rem;
    }
    .stMetric div[data-testid="stMetricValue"] {
        color: #FFC107; /* Amber/Yellow for metrics */
        font-size: 2.5rem;
    }
    /* Card-like effect for visual elements */
    .stPlot, .stMarkdown, .stText {
        padding: 15px;
        border-radius: 12px;
        background-color: #161b22; /* Slightly lighter card background */
        box-shadow: 0 4px 8px 0 rgba(0, 0, 0, 0.3), 0 6px 20px 0 rgba(0, 0, 0, 0.29);
        margin-bottom: 15px;
        color: #FFFFFF; /* HIGHLIGHT: Ensure text inside cards is white for visibility */
    }
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #161b22;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# Sidebar Content
# ------------------------------
with st.sidebar:
    # FIX: Replaced deprecated use_column_width with use_container_width
    st.image("https://placehold.co/150x80/21262d/e6edf3?text=THYROID+AI", use_container_width=True) 
    st.header("Project Details 🩺")
    st.info("This application demonstrates a complete Machine Learning pipeline for predicting thyroid cancer recurrence using the Random Forest algorithm.")
    
    st.subheader("Model Configuration")
    st.write(f"**Algorithm:** Random Forest Classifier")
    st.write(f"**Data Split:** 80% Train, 20% Test")
    st.write(f"**Random State:** 42")
    st.write(f"**Preprocessor:** Scaling (Num) & One-Hot Encoding (Cat)")

# ------------------------------
# Header / Title
# ------------------------------
st.title("🧬 Thyroid Cancer Recurrence Prediction Dashboard")
st.markdown("""
<div class="stMarkdown">
Welcome to the **Thyroid Cancer Recurrence Prediction Dashboard**!
This application leverages a Random Forest model to provide critical insights into 
potential recurrence based on clinical and pathological features from the dataset.
</div>
""", unsafe_allow_html=True)
st.divider() # Modern divider

# ------------------------------
# Load Dataset
# ------------------------------
DATA_FILE = "dataset.csv"
TARGET = "Recurred"

st.header("📂 Data Loading & Overview")
try:
    df = pd.read_csv(DATA_FILE) 
    st.success(f"✅ Dataset loaded successfully! Shape: **{df.shape[0]} rows**, **{df.shape[1]} columns**.")
    
    # Show data snippet in an expander for cleaner look
    with st.expander("Explore Raw Data Snippet"):
        st.dataframe(df.head())
    
except FileNotFoundError:
    st.error(f"❌ Dataset not found! Please place **'{DATA_FILE}'** in the project folder.")
    st.stop()

# Drop rows with missing values (simple handling for demonstration)
df = df.dropna()

# ------------------------------
# Feature Engineering & Cleaning
# ------------------------------
st.header("⚙️ Data Cleaning and Preparation")
# Simple cleaning: Convert Stage to string to avoid treatment as number
if 'Stage' in df.columns:
    df['Stage'] = df['Stage'].astype(str)
st.success("✅ Missing values handled (rows dropped) and features prepared for encoding.")
st.divider() # Modern divider

# ------------------------------
# Prepare Features, Target, and Split Dataset
# ------------------------------
X = df.drop(columns=[TARGET])
y = df[TARGET] # Target is 'Recurred' (Yes/No)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# ------------------------------
# Model Pipeline Setup & Training
# ------------------------------
# Identify column types for the pipeline
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
categorical_cols = X.select_dtypes(include='object').columns.tolist()

# Define Preprocessing: Scaling for numeric, OneHotEncoding for categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ],
    remainder="passthrough"
)

# Using class_weight='balanced' to help with potential class imbalance in medical data
clf = RandomForestClassifier(
    n_estimators=100, 
    max_depth=10, 
    random_state=42, 
    n_jobs=-1,
    class_weight='balanced'
)
pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf)])

st.header("🚀 Model Training (Random Forest)")
with st.spinner("Training Random Forest Classifier on preprocessed data..."):
    pipeline.fit(X_train, y_train)
st.success("✅ Model trained successfully!")
st.info("The pipeline includes **Scaling** for numerical features and **One-Hot Encoding** for categorical features.")
st.divider() # Modern divider

# ------------------------------
# Evaluation & Visualizations
# ------------------------------
st.header("📈 Model Evaluation & Diagnostics")
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.metric(label="Overall Test Set Accuracy", value=f"{acc*100:.2f}%") 

# Use columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

with col2:
    # Confusion Matrix Plot
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots(figsize=(7,5))
    # Use 'rocket' or 'magma' palette for clinical data heatmaps
    sns.heatmap(
        confusion_matrix(y_test, y_pred), 
        annot=True, 
        cmap="rocket_r", # Reverse for better contrast on dark theme
        fmt="d", 
        ax=ax_cm, 
        xticklabels=sorted(y.unique()), 
        yticklabels=sorted(y.unique())
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

# Class Distribution Plot (Full Width)
st.subheader("Dataset Class Distribution")
fig_dist, ax_dist = plt.subplots(figsize=(10,5))
sns.countplot(x=y, palette="viridis", ax=ax_dist)
ax_dist.set_xlabel("Recurrence Status (Target)")
ax_dist.set_ylabel("Count")
ax_dist.set_title("Distribution of Recurred vs. Not Recurred Cases")
st.pyplot(fig_dist)

# ------------------------------
# Save Model
# ------------------------------
JOB_FILE = "thyroid_model.joblib"
joblib.dump(pipeline, JOB_FILE)
st.success(f"💾 Model saved successfully as **'{JOB_FILE}'** for future use.")
st.divider()
st.markdown("<p style='text-align: center; color: #a0a0a0;'>Dashboard created by Spoorti Solgi | Powered by Streamlit & Scikit-learn</p>", unsafe_allow_html=True)
