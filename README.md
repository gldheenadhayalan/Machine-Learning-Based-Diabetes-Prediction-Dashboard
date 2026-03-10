# 🩺 Diabetes Prediction Dashboard

### 🚀 Chronic Disease Prediction using Machine Learning

---

# 📌 Project Overview

The **Diabetes Prediction Dashboard** is an **interactive machine learning web application** built using **Streamlit** that predicts the likelihood of diabetes based on patient medical attributes.

This project demonstrates a **complete machine learning pipeline** including:

* Data preprocessing
* Feature engineering
* Model training
* Model comparison
* Evaluation metrics
* Real-time predictions
* Interactive dashboard visualizations

It is designed for **healthcare analytics, ML learning, and portfolio demonstration**.

---

# ✨ Key Features

### 📂 Dataset Upload

Upload the **Pima Indians Diabetes Dataset** directly to the dashboard.

---

### 📊 Exploratory Data Analysis

Interactive visualizations include:

🔥 Correlation Heatmap
📊 Outcome Distribution
📉 Model Accuracy Comparison

---

### ⚙️ Data Preprocessing

Handles dataset issues automatically:

* Missing value imputation
* Invalid value replacement
* Feature scaling
* Outlier-safe transformations

---

### 🧠 Advanced Feature Engineering

The model creates **new engineered features** to improve predictive performance.

Examples:

```

N0 = BMI * SkinThickness
N8 = Pregnancies / Age
N12 = Age * DiabetesPedigreeFunction
N13 = Glucose / DiabetesPedigreeFunction
N14 = Age / Insulin

```

These features capture **hidden nonlinear relationships** in patient data.

---

# 🤖 Machine Learning Models

The system trains and compares multiple models:

| Model                  | Type                        |
| ---------------------- | --------------------------- |
| 📈 Logistic Regression | Linear Classifier           |
| 🌲 Random Forest       | Ensemble Learning           |
| ⚡ XGBoost             | Gradient Boosting           |
| 💡 LightGBM            | Histogram Gradient Boosting |
| 🗳 Voting Ensemble     | Hybrid Model                |

The **best model is automatically selected** based on **Test Accuracy**.

---

# 📊 Model Evaluation

Each model is evaluated using:

| Metric           | Purpose                        |
| ---------------- | ------------------------------ |
| Accuracy         | Overall prediction performance |
| ROC-AUC          | Class separation quality       |
| Confusion Matrix | Error analysis                 |
| ROC Curve        | Threshold evaluation           |

---

# 🔮 Real-Time Diabetes Prediction

Users can enter patient medical information:

* Pregnancies
* Glucose Level
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

The model outputs:

✅ **Prediction: Diabetes / No Diabetes**
📊 **Probability Score**

---

# 📂 Dataset Information

The project uses the **Pima Indians Diabetes Dataset**.

| Feature                  | Description                  |
| ------------------------ | ---------------------------- |
| Pregnancies              | Number of pregnancies        |
| Glucose                  | Plasma glucose concentration |
| BloodPressure            | Diastolic blood pressure     |
| SkinThickness            | Triceps skin fold thickness  |
| Insulin                  | 2-Hour serum insulin         |
| BMI                      | Body Mass Index              |
| DiabetesPedigreeFunction | Diabetes hereditary risk     |
| Age                      | Patient age                  |
| Outcome                  | Target variable              |

Dataset size:

```
Rows: 768
Features: 8 + engineered features
Target: Outcome (1 = Diabetes, 0 = No Diabetes)

```

---

# 📊 Dashboard Visualizations

### 🔥 Correlation Heatmap

Shows relationships between features.

### 📊 Outcome Distribution

Displays class balance in dataset.

### 📉 Model Comparison Chart

Compares performance of all models.

### 🧩 Confusion Matrix

Shows classification results.

### 📈 ROC Curve

Evaluates classifier performance.

---

# 🏗 Project Architecture

```
User Input
     │
     ▼
Data Preprocessing
     │
     ▼
Feature Engineering
     │
     ▼
Model Training
(LogReg | RF | XGBoost | LightGBM | Ensemble)
     │
     ▼
Model Evaluation
     │
     ▼
Best Model Selection
     │
     ▼
Real-Time Prediction Dashboard

```

---

# 📁 Project Structure

```
Chronic-Disease-Prediction
│
├── app.py
│   Streamlit application
│
├── requirements.txt
│   Project dependencies
│
├── README.md
│   Project documentation
│
├── assets
│   Dashboard screenshots / GIF
│
└── dataset
    diabetes.csv
```

---

# ⚙️ Installation & Setup

## 1️⃣ Clone Repository

```
bash
git clone https://github.com/gldheenadhayalan/Machine-Learning-Based-Diabetes-Prediction-Dashboard.git
cd Chronic-Disease-Prediction

```

---

## 2️⃣ Install Dependencies

```
pip install -r requirements.txt

```

---

## 3️⃣ Run Streamlit App

```
streamlit run app.py

```

---

## 4️⃣ Open Browser

```
http://localhost:8501

```

---

# 🧪 How to Use

1️⃣ Upload **Pima Indians Diabetes Dataset**
2️⃣ Explore **EDA visualizations**
3️⃣ Click **Train Models & Compare**
4️⃣ View **model leaderboard**
5️⃣ Enter patient information
6️⃣ Click **Predict**

---

# 🚀 Future Improvements

Possible enhancements:

* 🧠 SHAP explainability for predictions
* 📊 Precision, Recall, F1-Score metrics
* 📁 Export predictions to PDF/CSV
* ☁️ Cloud deployment
* 📱 Mobile responsive UI
* 📈 Feature importance visualization

---

# ☁️ Deployment Options

This project can be deployed using:

* Streamlit Cloud
* Render
* AWS
* Docker
* Heroku

---

# 🤝 Contributing

Contributions are welcome.

Steps:

1️⃣ Fork the repository
2️⃣ Create a feature branch
3️⃣ Commit changes
4️⃣ Submit a pull request

---

# 👨‍💻 Author

**Dheenadhayalan G L**

GitHub
[https://github.com/gldheenadhayalan](https://github.com/gldheenadhayalan)

---

⭐ If you like this project, consider **starring the repository**.

---
