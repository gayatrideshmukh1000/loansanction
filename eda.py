import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Loan Sanction Prediction System",
    layout="wide",
    page_icon="💰"
)

st.title("📊 Loan Sanction Prediction System")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.title("🔍 Navigation")
options = st.sidebar.radio(
    "Select Page",
    [
        "📋 Data Overview",
        "🧹 Data Preprocessing",
        "📈 Visualization",
        "🤖 Model Training",
        "🔮 Prediction"
    ]
)

# --------------------------------------------------
# Load Data
# --------------------------------------------------
@st.cache_data
def load_data():
    train = pd.read_csv("loan_sanction_train.csv")
    test = pd.read_csv("loan_sanction_test.csv")
    return train, test

train_original, test_original = load_data()
train = train_original.copy()
test = test_original.copy()

# --------------------------------------------------
# DATA OVERVIEW
# --------------------------------------------------
if options == "📋 Data Overview":
    st.header("📋 Data Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Training Data")
        st.write(f"Shape: {train.shape}")
        st.dataframe(train.head())
    with col2:
        st.subheader("Test Data")
        st.write(f"Shape: {test.shape}")
        st.dataframe(test.head())

    st.subheader("📊 Statistical Summary")
    st.dataframe(train.describe())

    st.subheader("🕵️ Missing Values")
    col1, col2 = st.columns(2)

    with col1:
        missing_train = train.isnull().sum()
        fig = px.bar(
            x=missing_train.index,
            y=missing_train.values,
            title="Training Data Missing Values",
            labels={"x": "Features", "y": "Missing Count"},
            color=missing_train.values
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        missing_test = test.isnull().sum()
        fig = px.bar(
            x=missing_test.index,
            y=missing_test.values,
            title="Test Data Missing Values",
            labels={"x": "Features", "y": "Missing Count"},
            color=missing_test.values
        )
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------
elif options == "🧹 Data Preprocessing":
    st.header("🧹 Data Preprocessing")

    if st.button("✨ Handle Missing Values"):
        for df in [train, test]:
            df["Gender"].fillna(df["Gender"].mode()[0], inplace=True)
            df["Married"].fillna(df["Married"].mode()[0], inplace=True)
            df["Dependents"].fillna(df["Dependents"].mode()[0], inplace=True)
            df["Self_Employed"].fillna(df["Self_Employed"].mode()[0], inplace=True)
            df["Credit_History"].fillna(df["Credit_History"].mode()[0], inplace=True)
            df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0], inplace=True)
            df["LoanAmount"].fillna(df["LoanAmount"].median(), inplace=True)

        st.success("✅ Missing values handled successfully")

    if st.button("✨ Feature Engineering"):
        for df in [train, test]:
            df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

        st.success("✅ Total_Income feature created")
        st.dataframe(train[["ApplicantIncome", "CoapplicantIncome", "Total_Income"]].head())

# --------------------------------------------------
# VISUALIZATION (EDA)
# --------------------------------------------------
elif options == "📈 Visualization":
    st.header("📈 Exploratory Data Analysis (EDA)")

    st.subheader("📉 Numeric Feature Distributions")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            train,
            x="ApplicantIncome",
            nbins=40,
            title="Applicant Income Distribution",
            marginal="box"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            train,
            x="LoanAmount",
            nbins=30,
            title="Loan Amount Distribution",
            marginal="box"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Categorical Feature Distribution")
    cat_cols = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "Credit_History",
        "Property_Area"
    ]
    selected_cat = st.selectbox("Select Categorical Feature", cat_cols)

    fig = px.histogram(
        train,
        x=selected_cat,
        color=selected_cat,
        title=f"Distribution of {selected_cat}"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📈 Correlation Matrix")
    numeric_cols = train.select_dtypes(include=np.number)
    corr = numeric_cols.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1
        )
    )
    fig.update_layout(title="Correlation Heatmap")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🎯 Target Variable Analysis")
    fig = px.pie(
        train,
        names="Loan_Status",
        title="Loan Status Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------
elif options == "🤖 Model Training":
    st.header("🤖 Model Training & Evaluation")

    train["Total_Income"] = train["ApplicantIncome"] + train["CoapplicantIncome"]

    train_enc = pd.get_dummies(train, drop_first=True)

    X = train_enc.drop("Loan_Status_Y", axis=1)
    y = train_enc["Loan_Status_Y"]

    st.session_state["model_columns"] = X.columns

    x_train, x_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model_choice = st.selectbox(
        "Select Model",
        ["Decision Tree", "Random Forest"]
    )

    if st.button("🚀 Train Model"):
        if model_choice == "Decision Tree":
            model = DecisionTreeClassifier(random_state=42)
        else:
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                random_state=42
            )

        model.fit(x_train, y_train)
        y_pred = model.predict(x_val)

        st.text(classification_report(y_val, y_pred))

        roc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        st.metric("ROC AUC Score", f"{roc:.3f}")

        st.session_state["model"] = model
        st.session_state["trained"] = True

        st.success("🎉 Model trained successfully")

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
elif options == "🔮 Prediction":
    st.header("🔮 Loan Approval Prediction")

    if not st.session_state.get("trained", False):
        st.warning("⚠️ Please train the model first.")
        st.stop()

    model = st.session_state["model"]
    model_columns = st.session_state["model_columns"]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])

        with col2:
            self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            applicant_income = st.number_input("Applicant Income", min_value=0)
            coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
            loan_amount = st.number_input("Loan Amount", min_value=0)

        credit_history = st.selectbox("Credit History", [1.0, 0.0])
        loan_term = st.number_input("Loan Amount Term", min_value=0)
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        submit = st.form_submit_button("🔮 Predict")

    if submit:
        input_df = pd.DataFrame({
            "Gender": [gender],
            "Married": [married],
            "Dependents": [dependents],
            "Education": [education],
            "Self_Employed": [self_employed],
            "ApplicantIncome": [applicant_income],
            "CoapplicantIncome": [coapplicant_income],
            "LoanAmount": [loan_amount],
            "Loan_Amount_Term": [loan_term],
            "Credit_History": [credit_history],
            "Property_Area": [property_area]
        })

        input_df["Total_Income"] = (
            input_df["ApplicantIncome"] + input_df["CoapplicantIncome"]
        )

        input_df = pd.get_dummies(input_df)

        for col in model_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[model_columns]

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        if pred == 1:
            st.success(f"✅ Loan Approved (Probability: {prob:.2%})")
        else:
            st.error(f"❌ Loan Not Approved (Probability: {prob:.2%})")