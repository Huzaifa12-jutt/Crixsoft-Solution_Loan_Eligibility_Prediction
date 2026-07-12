# 🏦 Loan Eligibility Prediction
**Crixsoft Solution — Data Science Internship Project**

Predicts whether a loan application will be **Approved** or **Not Approved**,
using a Scikit-learn `Pipeline` + `ColumnTransformer` and a Streamlit UI.

## 📁 Folder Structure
```
Loan_Eligibility_Prediction/
├── data/
│   └── loan_data.csv          # dataset (replace with your real dataset — same column names)
├── model/
│   └── loan_model.pkl         # saved trained pipeline (created by the notebook)
├── Loan_Eligibility_Prediction.ipynb   # main notebook: EDA + training
├── app.py                     # Streamlit web app
├── requirements.txt
└── README.md
```

## ⚙️ Setup
```bash
pip install -r requirements.txt
```

## 🚀 Steps to Run

### 1. Replace the dataset (optional)
Put your real dataset at `data/loan_data.csv`, keeping the same column names:
`Loan_ID, Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome,
CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area, Loan_Status`

### 2. Run the notebook
Open `Loan_Eligibility_Prediction.ipynb` in Jupyter and run all cells.
This performs EDA, trains the model, and saves it to `model/loan_model.pkl`.

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```
Fill in the applicant details in the browser to get a live loan-approval prediction.

## 🧠 What's inside the notebook
1. Import libraries
2. Load dataset
3. Exploratory Data Analysis (missing values, distributions, correlations)
4. Preprocessing with `ColumnTransformer` (imputation + scaling + one-hot encoding)
5. Model training (Logistic Regression vs Random Forest) inside a `Pipeline`
6. Evaluation (accuracy, classification report, confusion matrix)
7. Saving the final pipeline for the Streamlit app

## 📤 Submission checklist (per internship instructions)
- [ ] Push this whole folder to a GitHub repo named `Crixsoft Solution_Loan_Eligibility_Prediction`
- [ ] Share intern status on LinkedIn, tagging @Crixsoft Solution
- [ ] Post a short video explaining the project + GitHub link on LinkedIn
- [ ] Submit the GitHub repo link via the official submission form
