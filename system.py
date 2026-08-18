import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.datasets import load_wine

# Set up page configurations
st.set_page_config(
    page_title="Machine Learning Studio",
    page_icon="🤖",
    layout="wide"
)

# Render Application Logo at the top of the Sidebar
st.sidebar.image("https://placehold.co/300x80/2e7d32/ffffff?text=ML+Classification+Studio", use_container_width=True)
st.sidebar.markdown("---")

st.title("🤖 Interactive Machine Learning Studio")
st.markdown("""
This application serves as an interactive sandbox for building, tuning, and evaluating classical 
machine learning classification models. Upload your own data or use the built-in system dataset to explore model behaviors.
""")

st.sidebar.header("🔧 System Configuration")

# File Upload Section
uploaded_file = st.sidebar.file_uploader("Upload your Classification CSV", type=["csv"])

@st.cache_data
def load_sample_dataset():
    """Loads the classical Wine classification dataset from scikit-learn for instant app execution."""
    wine = load_wine()
    df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    # Map numerical targets to string labels for clearer display
    target_names = {i: name for i, name in enumerate(wine.target_names)}
    df['target'] = df['target'].map(target_names)
    return df

# Handle Data Ingestion
if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        st.sidebar.success("Dataset loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error reading CSV file: {e}")
        st.stop()
else:
    st.sidebar.info("Using default Wine Classification dataset. Upload a custom CSV to build custom models.")
    data = load_sample_dataset()

# Dataset Preview Section
st.subheader("📊 Data Exploration & Target Profiling")
col_data1, col_data2 = st.columns([1, 2])

with col_data1:
    st.markdown("**Dataset Sample View**")
    st.dataframe(data.head(6))
    
    all_columns = data.columns.tolist()
    target_col = st.selectbox("Select Target Variable (Y)", all_columns, index=len(all_columns)-1)
    
    # Isolate feature options by excluding the selected target variable
    feature_options = [col for col in all_columns if col != target_col]
    selected_features = st.multiselect("Select Feature Columns (X)", feature_options, default=feature_options[:5])

if not selected_features:
    st.warning("Please select at least one feature column to train the machine learning system.")
    st.stop()

# Filter and clean training structures
X = data[selected_features].copy()
y = data[target_col].copy()

# Handle simple missing data imputations
for col in X.columns:
    if X[col].dtype in [np.float64, np.int64]:
        X[col] = X[col].fillna(X[col].mean())
    else:
        # Encode categorical features if present using simple factorizing
        X[col] = pd.factorize(X[col])[0]

y = y.fillna(y.mode()[0])

with col_data2:
    st.markdown("**Target Class Distribution**")
    fig_dist, ax_dist = plt.subplots(figsize=(8, 3.5))
    class_counts = y.value_counts()
    ax_dist.bar(class_counts.index.astype(str), class_counts.values, color='#2e7d32', edgecolor='black', alpha=0.7)
    ax_dist.set_ylabel("Data Point Counts")
    ax_dist.set_xlabel("Class Identity")
    ax_dist.grid(axis='y', linestyle='--', alpha=0.5)
    st.pyplot(fig_dist)

# Train-Test Split Configuration
st.sidebar.markdown("---")
st.sidebar.subheader("📐 Validation Split")
test_size_ratio = st.sidebar.slider("Test Holdout Partition Ratio", min_value=0.1, max_value=0.5, value=0.3, step=0.05)
random_state_seed = st.sidebar.number_input("Random Seed Integrity Lock", min_value=0, max_value=9999, value=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size_ratio, random_state=random_state_seed, stratify=y if y.nunique() > 1 else None
)

# Model Pipeline Selection Matrix
st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Model Selection Matrix")
model_type = st.sidebar.selectbox(
    "Choose Classifier Architecture",
    ["Random Forest Classifier", "Support Vector Machine (SVC)", "Logistic Regression"]
)

# Instantiating Architecture Parameters Based on Selections
if model_type == "Random Forest Classifier":
    st.sidebar.markdown("**Hyperparameter Framework:**")
    n_estimators = st.sidebar.slider("Number of Decision Trees", min_value=10, max_value=200, value=100, step=10)
    max_depth = st.sidebar.slider("Maximum Tree Depth Bounds", min_value=2, max_value=20, value=10)
    criterion = st.sidebar.selectbox("Split Quality Evaluation Metric", ["gini", "entropy", "log_loss"])
    
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, criterion=criterion, random_state=42)

elif model_type == "Support Vector Machine (SVC)":
    st.sidebar.markdown("**Hyperparameter Framework:**")
    c_regularization = st.sidebar.slider("Regularization Parameter (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.05)
    kernel_function = st.sidebar.selectbox("Kernel Structural Mapping Function", ["rbf", "linear", "poly", "sigmoid"])
    
    clf = SVC(C=c_regularization, kernel=kernel_function, random_state=42)

elif model_type == "Logistic Regression":
    st.sidebar.markdown("**Hyperparameter Framework:**")
    c_inverse = st.sidebar.slider("Inverse Regularization Strength (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.05)
    max_iter_steps = st.sidebar.slider("Maximum Solver Iteration Limit", min_value=50, max_value=500, value=100, step=25)
    
    clf = LogisticRegression(C=c_inverse, max_iter=max_iter_steps, random_state=42)

# Execution Pipeline Block
st.markdown("---")
st.subheader("⚙️ System Training & Performance Evaluation")

if st.button("🚀 Execute Pipeline Training Loop"):
    with st.spinner(f"Configuring weights and fitting {model_type} optimization matrices..."):
        try:
            # Fit Model Setup
            clf.fit(X_train, y_train)
            
            # Predict targets across split boundaries
            y_pred = clf.predict(X_test)
            
            # Metric Computations
            accuracy = accuracy_score(y_test, y_pred)
            
            # Handle multi-class evaluation configurations safely via macro averaging
            precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
            recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
            
            # Display Score KPI Metrics Boxes
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric(label="🎯 Model Target Accuracy", value=f"{accuracy * 100:.2f}%")
            col_m2.metric(label="🔍 Macro Precision Score", value=f"{precision:.4f}")
            col_m3.metric(label="📈 Macro Recall Matrix", value=f"{recall:.4f}")
            col_m4.metric(label="⚖️ Balanced F1 Score", value=f"{f1:.4f}")
            
            # Core Performance Diagnostic Visuals
            col_vis1, col_vis2 = st.columns(2)
            
            with col_vis1:
                st.markdown("**Confusion Matrix Matrix Boundaries**")
                fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
                cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
                disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
                disp.plot(ax=ax_cm, cmap='Greens', values_format='d')
                plt.xticks(rotation=45, ha='right')
                st.pyplot(fig_cm)
                
            with col_vis2:
                st.markdown("**Feature Structural Importance Ranking**")
                if hasattr(clf, "feature_importances_"):
                    importances = clf.feature_importances_
                    indices = np.argsort(importances)
                    
                    fig_fi, ax_fi = plt.subplots(figsize=(6, 5))
                    ax_fi.barh(range(len(indices)), importances[indices], color='#4caf50', align='center')
                    ax_fi.set_yticks(range(len(indices)))
                    ax_fi.set_yticklabels([selected_features[i] for i in indices])
                    ax_fi.set_xlabel("Relative Importance Weight")
                    st.pyplot(fig_fi)
                elif hasattr(clf, "coef_"):
                    # For linear models like Logistic Regression, expose weight coefficients
                    st.info("Feature importance charts are primarily computed for tree-based architectures. Displaying raw model coefficients table below:")
                    coef_df = pd.DataFrame(
                        clf.coef_, 
                        columns=selected_features, 
                        index=[f"Class: {c}" for c in clf.classes_] if len(clf.classes_) > 2 else ["Coefficient Weights"]
                    )
                    st.dataframe(coef_df.transpose())
                else:
                    st.info("The selected mathematical model architecture does not expose direct non-linear feature ranking criteria natively.")
                    
        except Exception as e:
            st.error(f"Execution processing loop encountered an optimization failure: {e}")

# Add "Who Am I" / Personal branding section at the bottom of the sidebar
st.sidebar.markdown("---")
with st.sidebar.expander("👤 Who Am I / Developer Info"):
    st.markdown("""
    **Developer:** [Your Name / Team Name]  
    **Role:** Machine Learning Systems Engineer  
    
    *Bio:* Building interactive tools to streamline data modeling pipelines, feature selection, and evaluation loops.
    
    **Professional Links:**
    - 🌐 Portfolio: `yourportfolio.com`
    - 💻 GitHub: `github.com/yourusername`
    """)
