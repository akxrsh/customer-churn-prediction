# 📊 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

Predict whether a telecom customer is likely to churn using machine learning. Built on the IBM Telco Customer Churn dataset with full EDA, feature engineering, model comparison, and a Streamlit web app.

---

## 🎯 Project Highlights

| Metric | Logistic Regression | Random Forest |
|--------|-------------------|---------------|
| Accuracy | ~80% | ~87% |
| AUC-ROC | ~0.84 | ~0.91 |

- **87% accuracy** with Random Forest after hyperparameter tuning (GridSearchCV)
- **0.91 AUC-ROC** — strong discriminatory power between churners and non-churners
- Identified **top 5 churn drivers**: tenure, contract type, monthly charges, total charges, internet service

---

## 🗂️ Project Structure

```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # IBM Telco dataset
├── notebook/
│   └── churn_analysis.ipynb                    # Full EDA + model training
├── model/
│   ├── churn_model.pkl                         # Saved Random Forest model
│   ├── scaler.pkl                              # StandardScaler
│   ├── label_encoders.pkl                      # Label encoders
│   ├── feature_names.pkl                       # Feature order
│   └── *.png                                   # EDA visualizations
├── app.py                                      # Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `notebook/churn_analysis.ipynb` in Jupyter and run all cells.  
This trains the model and saves it to the `model/` folder.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

---

## 📊 Key Findings from EDA

- **26.5% churn rate** — significant class imbalance handled with `class_weight='balanced'`
- Customers on **month-to-month contracts** churn at ~43% vs ~3% on two-year contracts
- **Fiber optic internet** users churn more than DSL users (~42% vs ~19%)
- **Low tenure + high monthly charges** is the strongest churn signal
- `TotalCharges` was stored as string — converted to numeric with 11 missing values filled as 0 (new customers)

---

## 🛠️ Tech Stack

- **Python** — Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning** — Scikit-learn (Logistic Regression, Random Forest, GridSearchCV)
- **Model Persistence** — Joblib
- **Web App** — Streamlit

---

## 📦 Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 21 features including demographics, services subscribed, billing info, and churn label.

---

## 👤 Author

**Kumar Akarsh**  
B.Tech CSE (Data Science & Analytics) — DIT University  
[LinkedIn](https://www.linkedin.com/in/kumar-akarsh20) | akarsh209@gmail.com
