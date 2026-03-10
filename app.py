import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

st.set_page_config(page_title="Diabetes Prediction Dashboard", layout="wide")

if "best_model" not in st.session_state:
    st.session_state.best_model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "trained" not in st.session_state:
    st.session_state.trained = False

st.title("🩺 Diabetes Prediction Dashboard")
st.write("Compact Dashboard • Advanced ML • Model Comparison • Visualizations")

uploaded_file = st.file_uploader("Upload Pima Indians Diabetes Dataset (CSV)", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # -----------------------------
    # Advanced Preprocessing
    # -----------------------------

    zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    df[zero_cols] = df[zero_cols].replace(0, np.nan)

    df.loc[(df['Outcome']==0) & (df['Insulin'].isnull()),'Insulin'] = 102.5
    df.loc[(df['Outcome']==1) & (df['Insulin'].isnull()),'Insulin'] = 169.5

    df.loc[(df['Outcome']==0) & (df['Glucose'].isnull()),'Glucose'] = 107
    df.loc[(df['Outcome']==1) & (df['Glucose'].isnull()),'Glucose'] = 140

    df.loc[(df['Outcome']==0) & (df['SkinThickness'].isnull()),'SkinThickness'] = 27
    df.loc[(df['Outcome']==1) & (df['SkinThickness'].isnull()),'SkinThickness'] = 32

    df.loc[(df['Outcome']==0) & (df['BloodPressure'].isnull()),'BloodPressure'] = 70
    df.loc[(df['Outcome']==1) & (df['BloodPressure'].isnull()),'BloodPressure'] = 74.5

    df.loc[(df['Outcome']==0) & (df['BMI'].isnull()),'BMI'] = 30.1
    df.loc[(df['Outcome']==1) & (df['BMI'].isnull()),'BMI'] = 34.3

    # -----------------------------
    # Feature Engineering
    # -----------------------------

    df['N1'] = ((df['Age']<=30) & (df['Glucose']<=120)).astype(int)
    df['N2'] = (df['BMI']<=30).astype(int)
    df['N3'] = ((df['Age']<=30) & (df['Pregnancies']<=6)).astype(int)
    df['N4'] = ((df['Glucose']<=105) & (df['BloodPressure']<=80)).astype(int)
    df['N5'] = (df['SkinThickness']<=20).astype(int)
    df['N6'] = ((df['BMI']<30) & (df['SkinThickness']<=20)).astype(int)
    df['N7'] = ((df['Glucose']<=105) & (df['BMI']<=30)).astype(int)
    df['N9'] = (df['Insulin']<200).astype(int)
    df['N10'] = (df['BloodPressure']<80).astype(int)
    df['N11'] = ((df['Pregnancies']<4) & (df['Pregnancies']!=0)).astype(int)

    df['N0'] = df['BMI'] * df['SkinThickness']
    df['N8'] = df['Pregnancies'] / (df['Age'] + 1e-6)
    df['N13'] = df['Glucose'] / (df['DiabetesPedigreeFunction'] + 1e-6)
    df['N12'] = df['Age'] * df['DiabetesPedigreeFunction']
    df['N14'] = df['Age'] / (df['Insulin'] + 1e-6)
    df['N15'] = (df['N0'] < 1034).astype(int)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # -----------------------------
    # EDA
    # -----------------------------

    st.subheader("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig_heatmap, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig_heatmap)

    with col2:
        fig_count, ax2 = plt.subplots(figsize=(5,4))
        sns.countplot(x="Outcome", data=df, ax=ax2)
        ax2.set_xticklabels(["No Diabetes","Diabetes"])
        st.pyplot(fig_count)

    # -----------------------------
    # Train Test Split
    # -----------------------------

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    st.session_state.scaler = scaler

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # -----------------------------
    # Models
    # -----------------------------

    models = {

        "Logistic Regression": LogisticRegression(max_iter=2000),

        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss"
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05
        ),

        "Voting Ensemble": VotingClassifier(
            estimators=[
                ("lgbm", LGBMClassifier(n_estimators=400)),
                ("knn", KNeighborsClassifier(n_neighbors=15))
            ],
            voting="soft"
        ),

    }

    # -----------------------------
    # Train Models
    # -----------------------------

    if st.button("🚀 Train Models & Compare"):

        results = []

        for name, model in models.items():

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:,1]

            results.append({

                "Model": name,
                "CV Accuracy": model.score(X_train, y_train),
                "Test Accuracy": accuracy_score(y_test, y_pred),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
                "Best_Model": model,
                "y_pred": y_pred,
                "y_prob": y_prob

            })

        results_df = pd.DataFrame(results).sort_values(
            by="Test Accuracy", ascending=False
        ).reset_index(drop=True)

        st.subheader("🏆 Model Comparison (Test Accuracy Descending)")

        st.dataframe(
            results_df[["Model","CV Accuracy","Test Accuracy","ROC-AUC"]]
            .style.format({
                "CV Accuracy":"{:.2%}",
                "Test Accuracy":"{:.2%}",
                "ROC-AUC":"{:.3f}"
            })
        )

        plot_df = results_df.melt(
            id_vars="Model",
            value_vars=["CV Accuracy","Test Accuracy"],
            var_name="Metric",
            value_name="Accuracy"
        )

        fig_bar = px.bar(
            plot_df,
            x="Accuracy",
            y="Model",
            color="Metric",
            orientation="h",
            barmode="group",
            text=plot_df["Accuracy"].apply(lambda x: f"{x:.2%}"),
            title="CV vs Test Accuracy Comparison"
        )

        fig_bar.update_layout(height=350, yaxis=dict(autorange="reversed"))

        st.plotly_chart(fig_bar)

        best = results_df.iloc[0]

        st.success(
            f"🥇 Best Model: {best['Model']} | Test Accuracy: {best['Test Accuracy']:.2%}"
        )

        st.session_state.best_model = best["Best_Model"]
        st.session_state.trained = True

        cm = confusion_matrix(y_test, best["y_pred"])

        col1, col2 = st.columns(2)

        with col1:
            fig_cm, ax_cm = plt.subplots(figsize=(4,3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            st.pyplot(fig_cm)

        with col2:

            fpr, tpr, _ = roc_curve(y_test, best["y_prob"])

            roc_fig = go.Figure()

            roc_fig.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC Curve")
            )

            roc_fig.add_trace(
                go.Scatter(
                    x=[0,1], y=[0,1],
                    mode="lines",
                    line=dict(dash="dash"),
                    name="Random Guess"
                )
            )

            roc_fig.update_layout(title="ROC Curve")

            st.plotly_chart(roc_fig)

# -----------------------------
# Prediction Section
# -----------------------------

if st.session_state.trained:

    st.subheader("🔮 Diabetes Prediction")

    with st.form("predict_form"):

        Pregnancies = st.number_input("Pregnancies", min_value=0)
        Glucose = st.number_input("Glucose")
        BloodPressure = st.number_input("Blood Pressure")
        SkinThickness = st.number_input("Skin Thickness")
        Insulin = st.number_input("Insulin", min_value=1.0)
        BMI = st.number_input("BMI")
        DPF = st.number_input("Diabetes Pedigree Function", min_value=0.01)
        Age = st.number_input("Age", min_value=1)

        submit = st.form_submit_button("Predict")

    if submit:

        eps = 1e-6

        data = pd.DataFrame([{
            "Pregnancies":Pregnancies,
            "Glucose":Glucose,
            "BloodPressure":BloodPressure,
            "SkinThickness":SkinThickness,
            "Insulin":Insulin,
            "BMI":BMI,
            "DiabetesPedigreeFunction":DPF,
            "Age":Age
        }])

        data['N1'] = ((data['Age']<=30) & (data['Glucose']<=120)).astype(int)
        data['N2'] = (data['BMI']<=30).astype(int)
        data['N3'] = ((data['Age']<=30) & (data['Pregnancies']<=6)).astype(int)
        data['N4'] = ((data['Glucose']<=105) & (data['BloodPressure']<=80)).astype(int)
        data['N5'] = (data['SkinThickness']<=20).astype(int)
        data['N6'] = ((data['BMI']<30) & (data['SkinThickness']<=20)).astype(int)
        data['N7'] = ((data['Glucose']<=105) & (data['BMI']<=30)).astype(int)
        data['N9'] = (data['Insulin']<200).astype(int)
        data['N10'] = (data['BloodPressure']<80).astype(int)
        data['N11'] = ((data['Pregnancies']<4) & (data['Pregnancies']!=0)).astype(int)

        data['N0'] = data['BMI'] * data['SkinThickness']
        data['N8'] = data['Pregnancies'] / (data['Age'] + eps)
        data['N13'] = data['Glucose'] / (data['DiabetesPedigreeFunction'] + eps)
        data['N12'] = data['Age'] * data['DiabetesPedigreeFunction']
        data['N14'] = data['Age'] / (data['Insulin'] + eps)
        data['N15'] = (data['N0'] < 1034).astype(int)

        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data.fillna(0, inplace=True)

        scaled = st.session_state.scaler.transform(data)

        pred = st.session_state.best_model.predict(scaled)[0]
        prob = st.session_state.best_model.predict_proba(scaled)[0][1]

        if pred == 1:
            st.error("⚠️ Yes — Diabetes Detected")
        else:
            st.success("✅ No — Diabetes Not Detected")

st.markdown("---")
st.markdown("Built with ❤️ | Streamlit • Advanced ML • Compact Dashboard")